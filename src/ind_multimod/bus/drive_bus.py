"""Google Drive backed file bus simulating MQTT metadata + S3 selective media upload."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from ..edge.triage import TriageOutcome
from ..schemas import InspectionEvent, VLMReviewResult


@dataclass
class BandwidthSummary:
    total_units: int
    ok_count: int
    ng_confident_count: int
    uncertain_count: int
    total_raw_image_bytes: int
    total_transmitted_bytes: int
    bandwidth_saved_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TransportBus(ABC):
    """Abstract cloud-edge transport bus (DriveFileBus in Phase 1; MQTT+S3 in Phase 3)."""

    @abstractmethod
    def publish_unit(
        self,
        event: InspectionEvent,
        raw_image: Image.Image,
        outcome: TriageOutcome,
    ) -> InspectionEvent:
        """Persist event metadata and selectively upload ROI or uncertain raw package."""


def _encode_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _encode_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


class DriveFileBus(TransportBus):
    """Persists triaged inspection events & selective image payloads onto Google Drive."""

    def __init__(self, bus_root: str | Path) -> None:
        self.root = Path(bus_root)
        self.roi_dir = self.root / "roi_crops"
        self.uncertain_dir = self.root / "uncertain_packages"
        self.events_parquet = self.root / "inspection_events.parquet"
        self.events_jsonl = self.root / "inspection_events.jsonl"
        self.roi_dir.mkdir(parents=True, exist_ok=True)
        self.uncertain_dir.mkdir(parents=True, exist_ok=True)
        self._buffer: list[InspectionEvent] = []

    def reset(self) -> None:
        """Clear previous run records in memory and remove existing event table files."""
        self._buffer.clear()
        for p in (self.events_parquet, self.events_jsonl):
            if p.exists():
                p.unlink()

    def publish_unit(
        self,
        event: InspectionEvent,
        raw_image: Image.Image,
        outcome: TriageOutcome,
    ) -> InspectionEvent:
        raw_png = _encode_png_bytes(raw_image)
        event.raw_image_bytes = len(raw_png)
        transmitted_img_bytes = 0

        if outcome.triage_level == "OK":
            # Zero image upload! Only lightweight telemetry counters.
            event.roi_crop_paths = []
            event.uncertain_raw_path = None
            event.uncertain_overlay_path = None

        elif outcome.triage_level == "NG_CONFIDENT":
            crop_paths: list[str] = []
            for idx, crop in enumerate(outcome.roi_crops):
                jpg = _encode_jpeg_bytes(crop, quality=88)
                out_path = self.roi_dir / f"{event.unit_id}_roi_{idx}.jpg"
                out_path.write_bytes(jpg)
                crop_paths.append(str(out_path))
                transmitted_img_bytes += len(jpg)
            event.roi_crop_paths = crop_paths

        elif outcome.triage_level == "UNCERTAIN":
            raw_path = self.uncertain_dir / f"{event.unit_id}_raw.png"
            raw_path.write_bytes(raw_png)
            event.uncertain_raw_path = str(raw_path)
            transmitted_img_bytes += len(raw_png)

            if outcome.overlay_image is not None:
                ov_bytes = _encode_jpeg_bytes(outcome.overlay_image, quality=90)
                ov_path = self.uncertain_dir / f"{event.unit_id}_overlay.jpg"
                ov_path.write_bytes(ov_bytes)
                event.uncertain_overlay_path = str(ov_path)
                # Note: overlay can also be rendered cloud-side from bbox metadata, so we
                # do not double-charge raw+overlay in wire-protocol payload calculation.

        event.transmitted_image_bytes = transmitted_img_bytes
        meta_json = json.dumps(event.to_flat_record(), ensure_ascii=False).encode("utf-8")
        event.metadata_bytes = len(meta_json)

        self._buffer.append(event)
        with self.events_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_flat_record(), ensure_ascii=False) + "\n")
        return event

    def flush_parquet(self) -> Path:
        """Materialize buffered inspection events to Parquet for DuckDB OLAP queries."""
        rows = [ev.to_flat_record() for ev in self._buffer]
        for row in rows:
            row["detections_json"] = json.dumps(row.pop("detections"), ensure_ascii=False)
            row["roi_crop_paths_json"] = json.dumps(
                row.pop("roi_crop_paths"), ensure_ascii=False
            )
        df = pd.DataFrame(rows)
        df.to_parquet(self.events_parquet, index=False)
        return self.events_parquet

    def load_events_df(self) -> pd.DataFrame:
        if not self.events_parquet.exists():
            raise FileNotFoundError(f"Events Parquet not found: {self.events_parquet}")
        return pd.read_parquet(self.events_parquet)

    def apply_vlm_reviews(self, reviews: dict[str, VLMReviewResult]) -> pd.DataFrame:
        """Backfill Cloud VLM review verdicts onto UNCERTAIN records and re-save Parquet."""
        df = self.load_events_df()
        for idx, row in df.iterrows():
            uid = str(row["unit_id"])
            if uid in reviews:
                rev = reviews[uid]
                df.at[idx, "vlm_reviewed"] = True
                df.at[idx, "final_verdict"] = rev.final_verdict
                df.at[idx, "final_defect_class"] = (
                    rev.refined_defect_class if rev.is_real_defect else "good"
                )
                df.at[idx, "vlm_false_alarm_type"] = rev.false_alarm_type
                df.at[idx, "vlm_suspected_cause"] = rev.suspected_process_cause
        df.to_parquet(self.events_parquet, index=False)
        return df

    def summarize_bandwidth(self) -> BandwidthSummary:
        df = self.load_events_df()
        total = len(df)
        raw_total = int(df["raw_image_bytes"].sum())
        tx_total = int((df["transmitted_image_bytes"] + df["metadata_bytes"]).sum())
        saved = 1.0 - (tx_total / max(raw_total, 1))
        counts = df["triage_level"].value_counts().to_dict()
        return BandwidthSummary(
            total_units=total,
            ok_count=int(counts.get("OK", 0)),
            ng_confident_count=int(counts.get("NG_CONFIDENT", 0)),
            uncertain_count=int(counts.get("UNCERTAIN", 0)),
            total_raw_image_bytes=raw_total,
            total_transmitted_bytes=tx_total,
            bandwidth_saved_ratio=round(float(saved), 4),
        )

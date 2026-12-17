#!/usr/bin/env python3
"""Step 03: Cloud VLM Zero-shot semantic review on UNCERTAIN edge packages."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from ind_multimod.bus import DriveFileBus
from ind_multimod.schemas import VLMReviewResult
from ind_multimod.vlm import WireBondVLMReviewer, create_vlm_provider_from_env


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def run_step03(workspace: Path) -> None:
    bus = DriveFileBus(workspace / "triage_bus")
    events_df = bus.load_events_df()
    telemetry_df = pd.read_parquet(workspace / "datasets" / "telemetry_stage1a.parquet")
    merged = events_df.merge(telemetry_df, on="unit_id", suffixes=("", "_telem"))

    uncertain_df = merged[merged["triage_level"] == "UNCERTAIN"]
    provider = create_vlm_provider_from_env(workspace=workspace)
    reviewer = WireBondVLMReviewer(
        provider=provider,
        cache_path=workspace / "vlm_cache" / "reviews.jsonl",
    )

    print(
        f"[Step 03] VLM Provider: {provider.provider_name} | "
        f"Reviewing {len(uncertain_df)} UNCERTAIN packages..."
    )

    reviews: dict[str, VLMReviewResult] = {}
    for _, row in uncertain_df.iterrows():
        uid = str(row["unit_id"])
        # Prefer raw lossless image for accurate intensity inspection (or overlay if raw missing)
        img_path = row["uncertain_raw_path"] or row["uncertain_overlay_path"]
        if not img_path or not Path(img_path).exists():
            continue

        context = {
            "unit_id": uid,
            "station_type": row["station_type"],
            "bonder_id": row["bonder_id"],
            "triage_reason": row["triage_reason"],
            "top_defect_class": row["top_defect_class"],
            "top_defect_score": float(row["top_defect_score"]),
            "anomaly_score": float(row["anomaly_score"]),
            "anomaly_threshold": float(row["anomaly_threshold"]),
            "capillary_touch_count": int(row["capillary_touch_count"]),
            "usg_power_mw": float(row["usg_power_mw"]),
            "bond_force_gf": float(row["bond_force_gf"]),
            "stage_temp_c": float(row["stage_temp_c"]),
        }
        res = reviewer.review_uncertain_unit(uid, img_path, context)
        reviews[uid] = res
        print(
            f"  -> {uid}: Edge={row['edge_verdict']} ({row['top_defect_class']}) "
            f"=> VLM={res.final_verdict} ({res.refined_defect_class}) | "
            f"false_alarm={res.false_alarm_type} | cached={res.cached}"
        )

    bus.apply_vlm_reviews(reviews)
    print(f"[Step 03] Backfilled {len(reviews)} VLM reviews into {bus.events_parquet}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cloud VLM review on uncertain units.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    args = parser.parse_args()
    run_step03(workspace=args.workspace)


if __name__ == "__main__":
    main()

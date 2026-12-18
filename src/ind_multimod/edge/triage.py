"""Three-tier Smart Triage router and visual diagnostic overlay generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from ..schemas import DetectionBox, TriageLevel

if TYPE_CHECKING:
    from .anomaly import AnomalyCheckOutput


def to_rgb8(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGB" else img.convert("RGB")


@dataclass
class SmartTriageConfig:
    """Confidence ratio boundaries relative to each defect class's calibrated threshold τ_c.

    - ratio < low_ratio_alpha: ignored as noise
    - low_ratio_alpha <= ratio < high_ratio_beta: UNCERTAIN (routed to Cloud VLM)
    - ratio >= high_ratio_beta: NG_CONFIDENT (edge intercepts locally, uploads only tight ROI)
    - If no NG_CONFIDENT box exists and PatchCore anomaly is flagged: UNCERTAIN (unknown anomaly)
    """

    low_ratio_alpha: float = 0.65
    high_ratio_beta: float = 1.15
    roi_pad_px: int = 24
    max_rois_per_unit: int = 3


@dataclass
class TriageOutcome:
    edge_verdict: str  # "OK" | "NG"
    triage_level: TriageLevel
    triage_reason: str
    active_detections: list[DetectionBox]
    top_defect_class: str
    top_defect_score: float
    top_quadrant: str
    roi_crops: list[Image.Image]
    overlay_image: Image.Image | None


class SmartTriageRouter:
    """Combines primary detector boxes + PatchCore anomaly score into a 3-tier upload decision."""

    def __init__(self, config: SmartTriageConfig | None = None) -> None:
        self.config = config or SmartTriageConfig()

    def route(
        self,
        img: Image.Image,
        candidates: list[DetectionBox],
        anomaly: AnomalyCheckOutput | None = None,
    ) -> TriageOutcome:
        cfg = self.config
        rgb = to_rgb8(img)
        active = [d for d in candidates if d.threshold_ratio >= cfg.low_ratio_alpha]
        confident = [d for d in active if d.threshold_ratio >= cfg.high_ratio_beta]
        ambiguous = [
            d
            for d in active
            if cfg.low_ratio_alpha <= d.threshold_ratio < cfg.high_ratio_beta
        ]

        # Edge local deterministic verdict uses standard calibrated threshold (ratio >= 1.0)
        std_positives = [d for d in active if d.threshold_ratio >= 1.0]
        edge_verdict = "NG" if std_positives else "OK"

        if confident:
            top = confident[0]
            rois = [
                self._crop_roi(rgb, det.box, cfg.roi_pad_px)
                for det in confident[: cfg.max_rois_per_unit]
            ]
            return TriageOutcome(
                edge_verdict="NG",
                triage_level="NG_CONFIDENT",
                triage_reason=f"high_conf_{top.cls}_ratio_{top.threshold_ratio:.2f}",
                active_detections=active,
                top_defect_class=top.cls,
                top_defect_score=top.score,
                top_quadrant=top.quadrant,
                roi_crops=rois,
                overlay_image=None,
            )

        if ambiguous:
            top = ambiguous[0]
            overlay = self._render_diagnostic_overlay(rgb, active, anomaly)
            return TriageOutcome(
                edge_verdict=edge_verdict,
                triage_level="UNCERTAIN",
                triage_reason=f"ambiguous_{top.cls}_ratio_{top.threshold_ratio:.2f}",
                active_detections=active,
                top_defect_class=top.cls,
                top_defect_score=top.score,
                top_quadrant=top.quadrant,
                roi_crops=[],
                overlay_image=overlay,
            )

        if anomaly is not None and anomaly.flagged:
            overlay = self._render_diagnostic_overlay(rgb, active, anomaly)
            return TriageOutcome(
                edge_verdict="OK",  # closed-set detector missed it; PatchCore caught it!
                triage_level="UNCERTAIN",
                triage_reason=f"unknown_patchcore_anomaly_{anomaly.score:.2f}_ge_{anomaly.threshold:.2f}",
                active_detections=active,
                top_defect_class="unknown_anomaly",
                top_defect_score=anomaly.score,
                top_quadrant=anomaly.peak_quadrant,
                roi_crops=[],
                overlay_image=overlay,
            )

        return TriageOutcome(
            edge_verdict="OK",
            triage_level="OK",
            triage_reason="clean_pass",
            active_detections=[],
            top_defect_class="good",
            top_defect_score=0.0,
            top_quadrant="CENTER",
            roi_crops=[],
            overlay_image=None,
        )

    @staticmethod
    def _crop_roi(
        rgb: Image.Image, box: tuple[float, float, float, float], pad: int
    ) -> Image.Image:
        w, h = rgb.size
        x0 = max(0, int(round(box[0])) - pad)
        y0 = max(0, int(round(box[1])) - pad)
        x1 = min(w, int(round(box[2])) + pad)
        y1 = min(h, int(round(box[3])) + pad)
        return rgb.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)))

    @staticmethod
    def _render_diagnostic_overlay(
        rgb: Image.Image,
        detections: list[DetectionBox],
        anomaly: AnomalyCheckOutput | None,
    ) -> Image.Image:
        """Render candidate boxes and PatchCore anomaly peak marker for Cloud VLM visual prompting."""
        canvas = rgb.copy()
        draw = ImageDraw.Draw(canvas)
        w, h = canvas.size

        for det in detections:
            x0, y0, x1, y1 = det.box
            color = (255, 165, 0) if det.threshold_ratio < 1.15 else (255, 45, 45)
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            label = f"{det.cls} {det.score:.2f} (thr {det.threshold:.2f})"
            draw.text((max(2, x0), max(2, y0 - 14)), label, fill=color)

        if anomaly is not None and anomaly.flagged:
            px = int(anomaly.peak_norm_xy[0] * w)
            py = int(anomaly.peak_norm_xy[1] * h)
            r = max(18, int(min(w, h) * 0.08))
            draw.ellipse(
                [px - r, py - r, px + r, py + r], outline=(0, 230, 255), width=3
            )
            draw.text(
                (max(2, px - r), max(2, py + r + 4)),
                f"PatchCore peak {anomaly.score:.2f}",
                fill=(0, 230, 255),
            )
        return canvas

"""Shared data schemas across Edge inference, Drive/Cloud bus, VLM review, and SPC analytics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

StationType = Literal["AOI_OPTICAL", "AXI_XRAY"]
TriageLevel = Literal["OK", "NG_CONFIDENT", "UNCERTAIN"]
PadQuadrant = Literal["NW", "NE", "SW", "SE", "CENTER"]


def infer_pad_quadrant(norm_cx: float, norm_cy: float) -> PadQuadrant:
    """Map normalized image center (0..1, 0..1) to die/leadframe pad quadrant."""
    if 0.35 <= norm_cx <= 0.65 and 0.35 <= norm_cy <= 0.65:
        return "CENTER"
    east = norm_cx >= 0.5
    south = norm_cy >= 0.5
    if not south and not east:
        return "NW"
    if not south and east:
        return "NE"
    if south and not east:
        return "SW"
    return "SE"


@dataclass
class DetectionBox:
    """Single defect candidate predicted by an edge detector."""

    cls: str
    score: float
    threshold: float
    box: tuple[float, float, float, float]  # (x0, y0, x1, y1) in original pixels
    area_px: float
    quadrant: PadQuadrant
    threshold_ratio: float  # score / calibrated class threshold

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["box"] = list(self.box)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectionBox:
        copy = dict(data)
        copy["box"] = tuple(float(v) for v in copy["box"])  # type: ignore[assignment]
        return cls(**copy)


@dataclass
class WireBonderTelemetry:
    """Equipment process parameters aligned per inspected chip/unit.

    Includes Wire Bonder parameters for Phase 1A (Pre-Molding Optical AOI)
    and optional Transfer Molding parameters reserved for Phase 1B (Post-Molding X-Ray AXI).
    """

    unit_id: str
    strip_id: str
    timestamp: str
    station_type: StationType
    lot_id: str
    bonder_id: str
    capillary_touch_count: int
    usg_power_mw: float
    bond_force_gf: float
    stage_temp_c: float
    efo_current_ma: float
    # Phase 1B post-molding X-Ray reserved process fields:
    molder_id: str | None = None
    mold_injection_speed_mms: float | None = None
    cavity_pressure_mpa: float | None = None
    compound_temp_c: float | None = None
    injected_regime: str = "nominal"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VLMReviewResult:
    """Cloud VLM semantic review output for UNCERTAIN edge packages."""

    unit_id: str
    is_real_defect: bool
    final_verdict: Literal["OK", "NG"]
    refined_defect_class: str
    severity: Literal["NONE", "MINOR", "MAJOR", "CRITICAL"]
    false_alarm_type: str
    visual_evidence: str
    suspected_process_cause: str
    recommended_action: str
    provider_name: str
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VLMReviewResult:
        return cls(**data)


@dataclass
class InspectionEvent:
    """End-to-end cloud-edge inspection record persisted on the transport bus."""

    unit_id: str
    strip_id: str
    timestamp: str
    station_type: StationType
    source_image_name: str
    image_width: int
    image_height: int
    raw_image_bytes: int
    transmitted_image_bytes: int
    metadata_bytes: int
    edge_latency_ms: float
    edge_verdict: Literal["OK", "NG"]
    triage_level: TriageLevel
    triage_reason: str
    top_defect_class: str
    top_defect_score: float
    top_quadrant: str
    detection_count: int
    detections: list[DetectionBox] = field(default_factory=list)
    anomaly_score: float = 0.0
    anomaly_threshold: float = 0.0
    anomaly_flagged: bool = False
    anomaly_peak_quadrant: str = "CENTER"
    roi_crop_paths: list[str] = field(default_factory=list)
    uncertain_raw_path: str | None = None
    uncertain_overlay_path: str | None = None
    # Ground-truth benchmark metadata (optional, used during Colab evaluation):
    ground_truth_verdict: str | None = None
    ground_truth_class: str | None = None
    perturbation_tag: str = "clean"
    # Backfilled after Cloud VLM review (for UNCERTAIN samples):
    vlm_reviewed: bool = False
    final_verdict: str | None = None
    final_defect_class: str | None = None
    vlm_false_alarm_type: str | None = None
    vlm_suspected_cause: str | None = None

    def to_flat_record(self) -> dict[str, Any]:
        """Flatten for Parquet / DuckDB OLAP queries while preserving JSON-serializable boxes."""
        d = asdict(self)
        d["detections"] = [det.to_dict() for det in self.detections]
        if d["final_verdict"] is None:
            d["final_verdict"] = self.edge_verdict
        if d["final_defect_class"] is None:
            d["final_defect_class"] = self.top_defect_class
        return d


def compute_tile_boxes(
    orig_w: int,
    orig_h: int,
    tile_w: int = 1280,
    tile_h: int = 900,
    stride_x: int = 768,
    stride_y: int = 465,
) -> list[tuple[int, int, int, int]]:
    """Compute `(x0, y0, x1, y1)` rectangular tile boxes covering `(orig_w, orig_h)`."""

    def _axis(length: int, span: int, stride: int) -> list[int]:
        if length <= span:
            return [0]
        xs = list(range(0, max(1, length - span + 1), max(1, stride)))
        if xs[-1] + span < length:
            xs.append(length - span)
        return xs

    return [
        (x, y, min(orig_w, x + tile_w), min(orig_h, y + tile_h))
        for y in _axis(orig_h, tile_h, stride_y)
        for x in _axis(orig_w, tile_w, stride_x)
    ]

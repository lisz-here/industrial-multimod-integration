"""Dataset loaders (Optical AOI wire-bond samples & Roboflow AOI/X-Ray) and telemetry synthesizer."""

from .aoi_loader import (
    ROBOFLOW_WIREBOND_DATASETS,
    build_stage1a_validation_strip,
    download_roboflow_wirebond_dataset,
    ensure_optical_aoi_samples,
)
from .telemetry_synth import synthesize_stage1a_telemetry

__all__ = [
    "ROBOFLOW_WIREBOND_DATASETS",
    "build_stage1a_validation_strip",
    "download_roboflow_wirebond_dataset",
    "ensure_optical_aoi_samples",
    "synthesize_stage1a_telemetry",
]

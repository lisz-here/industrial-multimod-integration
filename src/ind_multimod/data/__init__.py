"""Dataset loaders (Optical AOI wire-bond samples & Roboflow AOI/X-Ray) and telemetry synthesizer."""

from .aoi_loader import (
    BUNDLE_FILENAME,
    ROBOFLOW_WIREBOND_DATASETS,
    build_stage1a_validation_strip,
    download_roboflow_wirebond_dataset,
    ensure_optical_aoi_samples,
    load_cached_support_samples,
    resolve_manifest_image_path,
    unpack_clean_roboflow_bundle_if_needed,
    unpack_drive_dataset_bundle_if_needed,
)
from .telemetry_synth import synthesize_stage1a_telemetry

__all__ = [
    "BUNDLE_FILENAME",
    "ROBOFLOW_WIREBOND_DATASETS",
    "build_stage1a_validation_strip",
    "download_roboflow_wirebond_dataset",
    "ensure_optical_aoi_samples",
    "load_cached_support_samples",
    "resolve_manifest_image_path",
    "synthesize_stage1a_telemetry",
    "unpack_drive_dataset_bundle_if_needed",
]

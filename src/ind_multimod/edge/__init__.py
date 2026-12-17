"""Pure-PyTorch edge inference and smart triage components (zero ONNX dependency)."""

from .anomaly import AnomalyCheckOutput, TorchvisionPatchCoreChecker
from .detector import (
    EdgeDetector,
    PyTorchFewShotPrototypeDetector,
    PyTorchMultiLabelCamDetector,
    PyTorchYoloDetector,
    PyTorchYoloWorldDetector,
    ensure_all_pretrained_weights_on_drive,
)
from .triage import SmartTriageConfig, SmartTriageRouter, TriageOutcome
from .visualizer import (
    DebugVisualStore,
    render_annotated_mask_overlay,
    render_anomaly_heatmap_overlay,
    render_three_panel_inspection_card,
)

__all__ = [
    "AnomalyCheckOutput",
    "DebugVisualStore",
    "EdgeDetector",
    "PyTorchFewShotPrototypeDetector",
    "PyTorchYoloDetector",
    "PyTorchYoloWorldDetector",
    "SmartTriageConfig",
    "SmartTriageRouter",
    "TorchvisionPatchCoreChecker",
    "TriageOutcome",
    "ensure_all_pretrained_weights_on_drive",
    "render_annotated_mask_overlay",
    "render_anomaly_heatmap_overlay",
    "render_three_panel_inspection_card",
]

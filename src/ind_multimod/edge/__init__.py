"""Pure-PyTorch edge inference and smart triage components (zero ONNX dependency)."""

from .anomaly import AnomalyCheckOutput, TorchvisionPatchCoreChecker
from .detector import (
    EdgeDetector,
    PyTorchFewShotPrototypeDetector,
    PyTorchYoloDetector,
    PyTorchYoloWorldDetector,
    ensure_all_pretrained_weights_on_drive,
)
from .triage import SmartTriageConfig, SmartTriageRouter, TriageOutcome

__all__ = [
    "AnomalyCheckOutput",
    "EdgeDetector",
    "PyTorchFewShotPrototypeDetector",
    "PyTorchYoloDetector",
    "PyTorchYoloWorldDetector",
    "SmartTriageConfig",
    "SmartTriageRouter",
    "TorchvisionPatchCoreChecker",
    "TriageOutcome",
]

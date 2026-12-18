"""Edge inference and smart triage components (supports zero-PyTorch ONNX mode on Raspberry Pi)."""

from .triage import SmartTriageConfig, SmartTriageRouter, TriageOutcome

__all__ = [
    "SmartTriageConfig",
    "SmartTriageRouter",
    "TriageOutcome",
]

try:
    from .onnx_edge import OnnxMultiLabelCamDetector, OnnxYoloEdgeDetector

    __all__.extend(["OnnxMultiLabelCamDetector", "OnnxYoloEdgeDetector"])
except ImportError:
    pass

try:
    from .ncnn_edge import NcnnMultiLabelCamDetector, NcnnYoloEdgeDetector

    __all__.extend(["NcnnMultiLabelCamDetector", "NcnnYoloEdgeDetector"])
except ImportError:
    pass

try:
    from .anomaly import AnomalyCheckOutput, TorchvisionPatchCoreChecker
    from .detector import (
        EdgeDetector,
        PyTorchFewShotPrototypeDetector,
        PyTorchMultiLabelCamDetector,
        PyTorchYoloDetector,
        PyTorchYoloWorldDetector,
        ensure_all_pretrained_weights_on_drive,
    )
    from .visualizer import (
        DebugVisualStore,
        render_annotated_mask_overlay,
        render_anomaly_heatmap_overlay,
        render_three_panel_inspection_card,
    )

    __all__.extend(
        [
            "AnomalyCheckOutput",
            "DebugVisualStore",
            "EdgeDetector",
            "PyTorchFewShotPrototypeDetector",
            "PyTorchMultiLabelCamDetector",
            "PyTorchYoloDetector",
            "PyTorchYoloWorldDetector",
            "TorchvisionPatchCoreChecker",
            "ensure_all_pretrained_weights_on_drive",
            "render_annotated_mask_overlay",
            "render_anomaly_heatmap_overlay",
            "render_three_panel_inspection_card",
        ]
    )
except ImportError:
    # Zero-PyTorch lightweight runtime (e.g. Raspberry Pi with only onnxruntime + numpy + Pillow)
    pass

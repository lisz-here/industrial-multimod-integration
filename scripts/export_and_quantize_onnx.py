#!/usr/bin/env python3
"""Export PyTorch (.pt) AOI & X-Ray models to FP32 ONNX and calibrated INT8 Static QDQ ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image
import torch
import torch.nn as nn

from ind_multimod.edge.detector import PyTorchMultiLabelCamDetector


class _ImageCalibrationReader(CalibrationDataReader):
    """Feeds real AOI / X-Ray calibration tensors for INT8 static quantization."""

    def __init__(
        self,
        input_name: str,
        image_paths: list[Path],
        img_size: int,
        imagenet_norm: bool,
    ) -> None:
        self.input_name = input_name
        self.samples: list[dict[str, np.ndarray]] = []
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        for p in image_paths:
            rgb = Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            if imagenet_norm:
                arr = (arr - mean) / std
            tensor = arr.transpose(2, 0, 1)[None].astype(np.float32)
            self.samples.append({self.input_name: tensor})
        self._iter = iter(self.samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


class _CamExportWrapper(nn.Module):
    """Exports `(logits, layer4_fmap)` in one ONNX forward pass for Raspberry Pi CAM."""

    def __init__(self, det: PyTorchMultiLabelCamDetector) -> None:
        super().__init__()
        assert det.backbone is not None and det.head is not None
        self.backbone = det.backbone
        self.head = det.head
        self._fmap: torch.Tensor | None = None
        self.backbone.layer4.register_forward_hook(self._hook)  # type: ignore[union-attr]

    def _hook(self, _m, _inp, out: torch.Tensor) -> None:
        self._fmap = out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.backbone(x)
        logits = self.head(pooled)
        assert self._fmap is not None
        return logits, self._fmap


def _benchmark_onnx_parity(fp32_onnx: Path, int8_onnx: Path, img_size: int) -> None:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s32 = ort.InferenceSession(str(fp32_onnx), so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8_onnx), so, providers=["CPUExecutionProvider"])
    inp_name = s32.get_inputs()[0].name
    dummy = np.random.default_rng(0).random((1, 3, img_size, img_size), dtype=np.float32)

    t0 = time.perf_counter()
    y32 = s32.run(None, {inp_name: dummy})[0].reshape(-1)
    ms32 = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y8 = s8.run(None, {inp_name: dummy})[0].reshape(-1)
    ms8 = (time.perf_counter() - t1) * 1000.0

    cos = float(np.dot(y32, y8) / max(np.linalg.norm(y32) * np.linalg.norm(y8), 1e-9))
    print(
        f"  [Parity] {fp32_onnx.name} ({fp32_onnx.stat().st_size/1e6:.2f} MB, {ms32:.1f}ms) -> "
        f"{int8_onnx.name} ({int8_onnx.stat().st_size/1e6:.2f} MB, {ms8:.1f}ms) | cos_sim={cos:.4f}"
    )


def _quantize_model(
    fp32_onnx: Path,
    int8_onnx: Path,
    calib_imgs: list[Path],
    img_size: int,
    imagenet_norm: bool,
) -> Path:
    sess = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    if calib_imgs:
        reader = _ImageCalibrationReader(inp_name, calib_imgs[:32], img_size, imagenet_norm)
        try:
            quantize_static(
                model_input=str(fp32_onnx),
                model_output=str(int8_onnx),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
            )
            _benchmark_onnx_parity(fp32_onnx, int8_onnx, img_size)
            return int8_onnx
        except Exception as exc:
            print(f"  [Warn] Static QDQ failed ({exc}); falling back to dynamic INT8 quantization.")

    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )
    _benchmark_onnx_parity(fp32_onnx, int8_onnx, img_size)
    return int8_onnx


def export_aoi_yolo(
    pt_path: Path,
    out_dir: Path,
    calib_imgs: list[Path],
    thresholds_json: Path | None = None,
) -> tuple[Path, Path]:
    from ultralytics import YOLO

    model = YOLO(str(pt_path))
    names_map = model.names
    classes = [names_map[i] for i in sorted(names_map)]
    img_size = 640
    if thresholds_json and thresholds_json.exists():
        class_thresholds = json.loads(thresholds_json.read_text(encoding="utf-8"))
    else:
        class_thresholds = {"broken_wire": 0.25, "missing_wire": 0.25, "sagged_wire": 0.25}

    exported = Path(model.export(format="onnx", imgsz=img_size, simplify=True, opset=17))
    fp32_onnx = out_dir / f"{pt_path.stem}_fp32.onnx"
    int8_onnx = out_dir / f"{pt_path.stem}_int8.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    exported.replace(fp32_onnx)

    meta = {
        "classes": classes,
        "img_size": img_size,
        "class_thresholds": class_thresholds,
    }
    fp32_onnx.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # YOLO Detect head mixes [0..640] box coordinates with [0..1] sigmoid probabilities in one tensor;
    # static activation quantization crushes [0..1] scores, so use weight-only dynamic INT8 for YOLO.
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )
    _benchmark_onnx_parity(fp32_onnx, int8_onnx, img_size)
    int8_onnx.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return fp32_onnx, int8_onnx


def export_xray_cam(
    pt_path: Path,
    out_dir: Path,
    calib_imgs: list[Path],
) -> tuple[Path, Path]:
    det = PyTorchMultiLabelCamDetector(checkpoint_pt=pt_path, device="cpu")
    assert det.head is not None
    wrapper = _CamExportWrapper(det).eval()
    img_size = det.size
    dummy = torch.randn(1, 3, img_size, img_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = out_dir / f"{pt_path.stem}_fp32.onnx"
    int8_onnx = out_dir / f"{pt_path.stem}_int8.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_onnx),
        input_names=["pixel_values"],
        output_names=["logits", "layer4_fmap"],
        opset_version=17,
        do_constant_folding=True,
    )

    meta = {
        "classes": list(det.classes),
        "img_size": img_size,
        "class_thresholds": det.class_thresholds,
        "head_weights": det.head.weight.detach().cpu().numpy().tolist(),
    }
    fp32_onnx.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    _quantize_model(fp32_onnx, int8_onnx, calib_imgs, img_size, imagenet_norm=True)
    int8_onnx.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return fp32_onnx, int8_onnx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export & INT8-quantize trained AOI/X-Ray .pt models to ONNX for Raspberry Pi."
    )
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.models_dir / "onnx")
    clean_root = args.datasets_dir / "roboflow_clean"

    # Find latest AOI checkpoint (prefer v3 -> v2 -> 512)
    for cand in (
        "clean_ntust_aoi_yolo11n_640_v3.pt",
        "clean_ntust_aoi_yolo11n_640_v2.pt",
        "clean_ntust_aoi_yolo11n_512.pt",
    ):
        aoi_pt = args.models_dir / cand
        if aoi_pt.exists():
            calib_aoi = sorted((clean_root / "ntust_aoi" / "train" / "images").glob("*.jpg"))[:32]
            thr_json = aoi_pt.with_suffix(".thresholds.json")
            print(f"[Export] Exporting & quantizing AOI model: {aoi_pt.name}")
            export_aoi_yolo(aoi_pt, out_dir, calib_aoi, thr_json)
            break

    # Find latest X-Ray checkpoint (prefer 576_v2 -> 512)
    for cand in (
        "clean_xray_multilabel_cam_576_v2.pt",
        "clean_xray_multilabel_cam_512.pt",
    ):
        xray_pt = args.models_dir / cand
        if xray_pt.exists():
            calib_xray = sorted((clean_root / "wire_xray_v1" / "train").glob("*.jpg"))[:32]
            print(f"[Export] Exporting & quantizing X-Ray model: {xray_pt.name}")
            export_xray_cam(xray_pt, out_dir, calib_xray)
            break


if __name__ == "__main__":
    main()

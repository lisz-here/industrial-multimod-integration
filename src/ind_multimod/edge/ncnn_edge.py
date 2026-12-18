"""Zero-PyTorch NCNN edge detector for ARM NEON devices (e.g. Raspberry Pi 4B)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import ncnn
import numpy as np
from PIL import Image

from ..schemas import DetectionBox, infer_pad_quadrant
from .onnx_edge import (
    NON_DEFECT_CLASSES,
    _canonicalize_defect_name,
    _per_class_nms_np,
    _to_rgb8,
)


def _read_ncnn_io_names(param_path: Path) -> tuple[str, str]:
    """Read input and output blob names from an NCNN .param file."""
    input_name = "in0"
    output_name = "out0"
    lines = [ln.strip() for ln in param_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        if parts[0] == "Input" and len(parts) >= 5:
            input_name = parts[4]
            break
    if lines:
        last_parts = lines[-1].split()
        if len(last_parts) >= 5 and last_parts[2].isdigit() and last_parts[3].isdigit():
            n_in = int(last_parts[2])
            if len(last_parts) > 4 + n_in:
                output_name = last_parts[4 + n_in]
    return input_name, output_name


class NcnnYoloEdgeDetector:
    """Zero-PyTorch YOLO11 NCNN detector using ARM NEON via pyncnn."""

    def __init__(
        self,
        ncnn_dir: str | Path,
        threads: int = 4,
        nms_iou: float = 0.45,
    ) -> None:
        self.model_dir = Path(ncnn_dir)
        self.model_path = self.model_dir
        param_path = self.model_dir / "model.ncnn.param"
        bin_path = self.model_dir / "model.ncnn.bin"
        meta_path = self.model_dir / "meta.json"
        if not param_path.exists() or not bin_path.exists():
            raise FileNotFoundError(
                f"NCNN model files (model.ncnn.param / model.ncnn.bin) not found in {self.model_dir}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = list(meta["classes"])
        self.img_size: int = int(meta.get("img_size", 640))
        self.class_thresholds: dict[str, float] = {
            str(k): float(v) for k, v in (meta.get("class_thresholds") or {}).items()
        }
        self.nms_iou = float(nms_iou)
        self.size_bytes = param_path.stat().st_size + bin_path.stat().st_size

        self.input_name, self.output_name = _read_ncnn_io_names(param_path)
        self.net = ncnn.Net()
        self.net.opt.num_threads = int(threads)
        self.net.opt.use_vulkan_compute = False
        self.net.load_param(str(param_path))
        self.net.load_model(str(bin_path))

    def _letterbox_rgb_u8(self, rgb: Image.Image) -> tuple[np.ndarray, float, float, float]:
        """Ultralytics-compatible letterbox returning contiguous uint8 RGB (S, S, 3)."""
        w, h = rgb.size
        s = self.img_size
        scale = min(s / float(w), s / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = rgb.resize((nw, nh), Image.BILINEAR)
        pad_x = (s - nw) / 2.0
        pad_y = (s - nh) / 2.0
        canvas = Image.new("RGB", (s, s), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x - 0.1)), int(round(pad_y - 0.1))))
        arr = np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))
        return arr, scale, pad_x, pad_y

    def detect_timed(
        self,
        img: Image.Image,
        default_threshold: float = 0.25,
        candidate_floor_factor: float = 0.50,
    ) -> tuple[list[DetectionBox], dict[str, float]]:
        """Run NCNN detection and return `(detections, {'preprocess_ms', 'infer_ms', 'postprocess_ms'})`."""
        t0 = time.perf_counter()
        rgb = _to_rgb8(img)
        orig_w, orig_h = rgb.size
        arr_u8, scale, pad_x, pad_y = self._letterbox_rgb_u8(rgb)
        mat_in = ncnn.Mat.from_pixels(
            arr_u8, ncnn.Mat.PixelType.PIXEL_RGB, self.img_size, self.img_size
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
        t1 = time.perf_counter()

        ex = self.net.create_extractor()
        ex.input(self.input_name, mat_in)
        ret, mat_out = ex.extract(self.output_name)
        if ret != 0:
            raise RuntimeError(f"NCNN extractor failed with code {ret} on output '{self.output_name}'")
        out_np = np.array(mat_out, copy=False)
        t2 = time.perf_counter()

        # NCNN YOLO11 output shape: (4 + C, 8400) or (1, 4 + C, 8400)
        if out_np.ndim == 3:
            out_np = out_np[0]
        preds = out_np.T  # (N, 4 + C)
        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]

        min_thr = min([default_threshold, *self.class_thresholds.values()])
        floor = float(min_thr * candidate_floor_factor)
        mask = scores >= floor
        if not mask.any():
            t3 = time.perf_counter()
            return [], {
                "preprocess_ms": (t1 - t0) * 1000.0,
                "infer_ms": (t2 - t1) * 1000.0,
                "postprocess_ms": (t3 - t2) * 1000.0,
            }

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        cx, cy, bw, bh = boxes_xywh.T
        x0 = (cx - bw / 2.0 - pad_x) / scale
        y0 = (cy - bh / 2.0 - pad_y) / scale
        x1 = (cx + bw / 2.0 - pad_x) / scale
        y1 = (cy + bh / 2.0 - pad_y) / scale
        xyxy = np.stack([x0, y0, x1, y1], axis=1).astype(np.float32)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0.0, float(orig_w))
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0.0, float(orig_h))

        keep = _per_class_nms_np(xyxy, scores, cls_ids, iou_threshold=self.nms_iou)
        xyxy, scores, cls_ids = xyxy[keep], scores[keep], cls_ids[keep]

        results: list[DetectionBox] = []
        for box, sc, cid in zip(xyxy, scores, cls_ids):
            raw_cls = self.classes[int(cid)]
            if raw_cls.strip().lower() in NON_DEFECT_CLASSES:
                continue
            cls_name = _canonicalize_defect_name(raw_cls)
            thr = float(
                self.class_thresholds.get(
                    cls_name, self.class_thresholds.get(raw_cls, default_threshold)
                )
            )
            if float(sc) < thr * candidate_floor_factor:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in box)
            norm_cx = ((bx0 + bx1) * 0.5) / max(float(orig_w), 1.0)
            norm_cy = ((by0 + by1) * 0.5) / max(float(orig_h), 1.0)
            results.append(
                DetectionBox(
                    cls=cls_name,
                    score=round(float(sc), 4),
                    threshold=round(thr, 4),
                    box=(round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)),
                    area_px=round(max(0.0, (bx1 - bx0) * (by1 - by0)), 1),
                    quadrant=infer_pad_quadrant(norm_cx, norm_cy),
                    threshold_ratio=round(float(sc) / max(thr, 1e-6), 4),
                )
            )
        results.sort(key=lambda b: b.threshold_ratio, reverse=True)
        t3 = time.perf_counter()
        return results, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
        }

    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.25,
        candidate_floor_factor: float = 0.50,
    ) -> list[DetectionBox]:
        detections, _ = self.detect_timed(
            img,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        return detections

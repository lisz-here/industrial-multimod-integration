"""Zero-PyTorch pure-ONNX edge detectors for Raspberry Pi / ARM64 / Edge CPU deployment.

Runs exclusively on `onnxruntime + numpy + Pillow` so the Raspberry Pi does not need
`torch` or `ultralytics` installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]
from PIL import Image

from ..schemas import DetectionBox, compute_tile_boxes, infer_pad_quadrant

NON_DEFECT_CLASSES: frozenset[str] = frozenset(
    {"good", "good wire", "good_wire", "normal", "ok", "pass"}
)


def _canonicalize_defect_name(raw_name: str) -> str:
    norm = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    if norm in ("sagged_loop", "sagging_loop"):
        return "sagged_wire"
    return norm


def _to_rgb8(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    return img.convert("RGB")


def _per_class_nms_np(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.45,
) -> np.ndarray:
    keep: list[int] = []
    for cls_idx in np.unique(labels):
        idx = np.where(labels == cls_idx)[0]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while idx.size:
            best = idx[0]
            keep.append(int(best))
            rest = idx[1:]
            if not rest.size:
                break
            b = boxes[best]
            r = boxes[rest]
            iw = np.clip(np.minimum(b[2], r[:, 2]) - np.maximum(b[0], r[:, 0]), 0.0, None)
            ih = np.clip(np.minimum(b[3], r[:, 3]) - np.maximum(b[1], r[:, 1]), 0.0, None)
            inter = iw * ih
            union = (
                (b[2] - b[0]) * (b[3] - b[1])
                + (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
                - inter
            )
            idx = rest[inter / np.maximum(union, 1e-9) <= iou_threshold]
    return np.array(sorted(keep), dtype=np.int64)


def _select_ort_providers() -> list[str]:
    """Prefer XNNPACK (ARM NEON / SIMD acceleration) when compiled into onnxruntime."""
    if ort is None:
        raise ImportError("onnxruntime is required for Onnx* detectors")
    avail = ort.get_available_providers()
    providers: list[str] = []
    if "XNNPACKExecutionProvider" in avail:
        providers.append("XNNPACKExecutionProvider")
    if "CPUExecutionProvider" in avail:
        providers.append("CPUExecutionProvider")
    return providers or avail


class OnnxYoloEdgeDetector:
    """Pure ONNX Runtime YOLO11/YOLOv8 detector for Raspberry Pi CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        threads: int = 4,
        nms_iou: float = 0.45,
    ) -> None:
        self.model_path = Path(onnx_path)
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing companion metadata JSON: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.name = self.model_path.stem
        self.classes: tuple[str, ...] = tuple(meta["classes"])
        self.img_size: int = int(meta["img_size"])
        self.class_thresholds: dict[str, float] = {
            k: float(v) for k, v in (meta.get("class_thresholds") or {}).items()
        }
        raw_tw = meta.get("tile_wh")
        raw_ts = meta.get("tile_stride_xy")
        self.tile_wh: tuple[int, int] | None = (
            (int(raw_tw[0]), int(raw_tw[1])) if raw_tw else None
        )
        self.tile_stride_xy: tuple[int, int] | None = (
            (int(raw_ts[0]), int(raw_ts[1])) if raw_ts else None
        )
        self.nms_iou = nms_iou

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=_select_ort_providers()
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, rgb: Image.Image) -> tuple[np.ndarray, float, float, float]:
        """Ultralytics-compatible letterbox to (1, 3, S, S) float32 in [0, 1]."""
        w, h = rgb.size
        s = self.img_size
        scale = min(s / float(w), s / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = rgb.resize((nw, nh), Image.BILINEAR)
        pad_x = (s - nw) / 2.0
        pad_y = (s - nh) / 2.0
        canvas = Image.new("RGB", (s, s), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x - 0.1)), int(round(pad_y - 0.1))))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = arr.transpose(2, 0, 1)[None]
        return tensor, scale, pad_x, pad_y

    def _infer_crop(
        self,
        crop: Image.Image,
        floor: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        import time

        t0 = time.perf_counter()
        cw, ch = crop.size
        x, scale, pad_x, pad_y = self._letterbox(crop)
        t1 = time.perf_counter()

        out = self.session.run(None, {self.input_name: x})[0]
        t2 = time.perf_counter()

        preds = out[0].T  # (N, 4 + C)
        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]
        mask = scores >= floor
        if not mask.any():
            t3 = time.perf_counter()
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                (t3 - t2) * 1000.0,
            )

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_ids = cls_ids[mask]
        cx, cy, bw, bh = boxes_xywh.T
        x0 = (cx - bw / 2.0 - pad_x) / scale
        y0 = (cy - bh / 2.0 - pad_y) / scale
        x1 = (cx + bw / 2.0 - pad_x) / scale
        y1 = (cy + bh / 2.0 - pad_y) / scale
        xyxy = np.stack([x0, y0, x1, y1], axis=1).astype(np.float32)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0.0, float(cw))
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0.0, float(ch))
        t3 = time.perf_counter()
        return (
            xyxy,
            scores.astype(np.float32),
            cls_ids.astype(np.int64),
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
        )

    def detect_timed(
        self,
        img: Image.Image,
        default_threshold: float = 0.25,
        candidate_floor_factor: float = 0.50,
    ) -> tuple[list[DetectionBox], dict[str, float]]:
        """Run detection and return `(detections, {'preprocess_ms', 'infer_ms', 'postprocess_ms'})`."""
        import time

        t_pre0 = time.perf_counter()
        rgb = _to_rgb8(img)
        orig_w, orig_h = rgb.size
        min_thr = min([default_threshold, *self.class_thresholds.values()])
        floor = float(min_thr * candidate_floor_factor)
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0
        inf_ms = 0.0
        post_ms = 0.0

        if self.tile_wh is not None and (orig_w > self.tile_wh[0] or orig_h > self.tile_wh[1]):
            tw, th = self.tile_wh
            sx, sy = self.tile_stride_xy or (max(1, tw * 3 // 5), max(1, th // 2))
            tile_boxes = compute_tile_boxes(orig_w, orig_h, tw, th, sx, sy)
        else:
            tile_boxes = [(0, 0, orig_w, orig_h)]

        all_b, all_s, all_c = [], [], []
        for ox, oy, x1, y1 in tile_boxes:
            crop = rgb if (ox == 0 and oy == 0 and x1 == orig_w and y1 == orig_h) else rgb.crop((ox, oy, x1, y1))
            b, s, c, p_ms, i_ms, q_ms = self._infer_crop(crop, floor)
            pre_ms += p_ms
            inf_ms += i_ms
            post_ms += q_ms
            if len(b) > 0:
                if ox or oy:
                    b[:, [0, 2]] += ox
                    b[:, [1, 3]] += oy
                all_b.append(b)
                all_s.append(s)
                all_c.append(c)

        if not all_b:
            return [], {"preprocess_ms": pre_ms, "infer_ms": inf_ms, "postprocess_ms": post_ms}

        t_nms0 = time.perf_counter()
        xyxy = np.concatenate(all_b, axis=0)
        scores = np.concatenate(all_s, axis=0)
        cls_ids = np.concatenate(all_c, axis=0)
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
        results.sort(key=lambda d: d.threshold_ratio, reverse=True)
        post_ms += (time.perf_counter() - t_nms0) * 1000.0
        return results, {
            "preprocess_ms": pre_ms,
            "infer_ms": inf_ms,
            "postprocess_ms": post_ms,
        }

    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.25,
        candidate_floor_factor: float = 0.50,
    ) -> list[DetectionBox]:
        dets, _ = self.detect_timed(
            img,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        return dets


class OnnxMultiLabelCamDetector:
    """Pure ONNX Runtime ResNet18 Multi-Label + Spatial CAM detector for Raspberry Pi CPU."""

    def __init__(self, onnx_path: str | Path, threads: int = 4) -> None:
        self.model_path = Path(onnx_path)
        meta_path = self.model_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing companion metadata JSON: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.name = self.model_path.stem
        self.classes: tuple[str, ...] = tuple(meta["classes"])
        self.img_size: int = int(meta["img_size"])
        self.class_thresholds: dict[str, float] = {
            k: float(v) for k, v in (meta.get("class_thresholds") or {}).items()
        }
        self.head_weights = np.asarray(meta["head_weights"], dtype=np.float32)  # (C, 512)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=_select_ort_providers()
        )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess(self, rgb: Image.Image) -> np.ndarray:
        resized = rgb.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (arr - mean) / std
        return norm.transpose(2, 0, 1)[None]

    def detect_timed(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.55,
    ) -> tuple[list[DetectionBox], dict[str, float]]:
        """Run detection and return `(detections, {'preprocess_ms', 'infer_ms', 'postprocess_ms'})`."""
        import time

        t0 = time.perf_counter()
        rgb = _to_rgb8(img)
        orig_w, orig_h = rgb.size
        x = self._preprocess(rgb)
        t1 = time.perf_counter()

        logits_out, fmap_out = self.session.run(None, {self.input_name: x})
        t2 = time.perf_counter()

        logits = logits_out[0]
        probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
        fmap = fmap_out[0]  # (512, Hf, Wf)
        _, hf, wf = fmap.shape

        results: list[DetectionBox] = []
        for cls_i, cls_name in enumerate(self.classes):
            sc = float(probs[cls_i])
            thr = float(self.class_thresholds.get(cls_name, default_threshold))
            if sc < thr * candidate_floor_factor:
                continue

            cam = np.maximum(np.tensordot(self.head_weights[cls_i], fmap, axes=(0, 0)), 0.0)
            cmax = float(cam.max())
            cam_norm = cam / cmax if cmax > 1e-6 else np.zeros_like(cam)
            ys, xs = np.where(cam_norm >= 0.75)
            if len(xs) == 0:
                py, px = divmod(int(cam_norm.argmax()), wf)
                xs, ys = np.array([px]), np.array([py])

            x0 = max(0.0, (float(xs.min()) - 0.15) / wf * orig_w)
            y0 = max(0.0, (float(ys.min()) - 0.15) / hf * orig_h)
            x1 = min(float(orig_w), (float(xs.max()) + 1.15) / wf * orig_w)
            y1 = min(float(orig_h), (float(ys.max()) + 1.15) / hf * orig_h)
            pky, pkx = divmod(int(cam_norm.argmax()), wf)
            norm_cx = (pkx + 0.5) / max(float(wf), 1.0)
            norm_cy = (pky + 0.5) / max(float(hf), 1.0)
            results.append(
                DetectionBox(
                    cls=cls_name,
                    score=round(sc, 4),
                    threshold=round(thr, 4),
                    box=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
                    area_px=round(max(0.0, (x1 - x0) * (y1 - y0)), 1),
                    quadrant=infer_pad_quadrant(norm_cx, norm_cy),
                    threshold_ratio=round(sc / max(thr, 1e-6), 4),
                )
            )
        results.sort(key=lambda d: d.threshold_ratio, reverse=True)
        t3 = time.perf_counter()
        return results, {
            "preprocess_ms": (t1 - t0) * 1000.0,
            "infer_ms": (t2 - t1) * 1000.0,
            "postprocess_ms": (t3 - t2) * 1000.0,
        }

    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.55,
    ) -> list[DetectionBox]:
        dets, _ = self.detect_timed(
            img,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        return dets

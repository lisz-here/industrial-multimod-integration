"""Pure-PyTorch (.pt) EdgeDetector implementations for Phase 1A (Optical AOI) & Phase 1B (X-Ray).

Provides three native PyTorch options sharing one unified `EdgeDetector` contract:
1. `PyTorchYoloDetector`: Wraps Ultralytics YOLO `.pt` checkpoints (supports overlapping 640x640
   tiling + `torchvision.ops.nms` for high-resolution microscope and X-Ray imagery).
2. `PyTorchYoloWorldDetector`: Zero-shot open-vocabulary PyTorch `YOLOWorld` (`.pt`) pre-mapped
   to semiconductor wire-bond defect prompts.
3. `PyTorchFewShotPrototypeDetector`: Native `torch + torchvision.models.resnet18` Few-shot
   feature prototype detector (`.pt`), ideal for rapid Optical AOI algorithm validation when
   only a few reference defect images per class are available.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.ops import nms as torch_nms

from ..schemas import DetectionBox, infer_pad_quadrant


def select_torch_device(preferred: str | None = None) -> torch.device:
    """Pick CUDA in Colab, MPS on Apple Silicon, or CPU fallback."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_rgb8(img: Image.Image) -> Image.Image:
    """Normalize arbitrary grayscale / RGBA / 16-bit PIL image to 8-bit RGB."""
    if img.mode == "RGB":
        return img
    if img.mode in ("I;16", "I;16L", "I;16B", "I"):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        norm = ((arr - lo) / max(hi - lo, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(norm, mode="L").convert("RGB")
    return img.convert("RGB")


def pil_to_normalized_tensor(img: Image.Image, size: int, device: torch.device) -> torch.Tensor:
    """Convert PIL image to ImageNet-normalized (1, 3, size, size) float32 torch.Tensor."""
    rgb = to_rgb8(img).resize((size, size), Image.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _grid_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    pos = list(range(0, length - tile_size + 1, stride))
    if pos[-1] + tile_size < length:
        pos.append(length - tile_size)
    return pos


def tile_offsets(width: int, height: int, tile: int, stride: int) -> list[tuple[int, int]]:
    return [
        (x, y)
        for y in _grid_positions(height, tile, stride)
        for x in _grid_positions(width, tile, stride)
    ]


class EdgeDetector(ABC):
    """Abstract interface for pure-PyTorch edge detectors across Optical AOI and X-Ray AXI."""

    name: str
    classes: tuple[str, ...]
    class_thresholds: dict[str, float]

    @abstractmethod
    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.60,
    ) -> list[DetectionBox]:
        """Return candidate detections down to `candidate_floor_factor * class_threshold`."""


class PyTorchYoloDetector(EdgeDetector):
    """Native PyTorch Ultralytics YOLO (.pt) detector with optional overlapping tiling & Torch NMS."""

    def __init__(
        self,
        weights_pt: str | Path = "yolo11n.pt",
        class_thresholds: dict[str, float] | None = None,
        enable_tiling: bool = True,
        tile_size: int = 640,
        tile_stride: int = 480,
        nms_iou: float = 0.50,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.device = select_torch_device(device)
        self.model = YOLO(str(weights_pt))
        self.name = Path(weights_pt).stem
        names_map: dict[int, str] = self.model.names
        self.classes = tuple(names_map[i] for i in sorted(names_map))
        self.class_thresholds = class_thresholds or {}
        self.enable_tiling = enable_tiling
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.nms_iou = nms_iou

    def _predict_single(self, crop: Image.Image, conf_floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.model.predict(
            crop,
            conf=max(0.03, conf_floor),
            device=str(self.device),
            verbose=False,
        )[0]
        if preds.boxes is None or len(preds.boxes) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            preds.boxes.xyxy.detach().cpu().numpy().astype(np.float32),
            preds.boxes.conf.detach().cpu().numpy().astype(np.float32),
            preds.boxes.cls.detach().cpu().numpy().astype(np.int64),
        )

    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.45,
        candidate_floor_factor: float = 0.60,
    ) -> list[DetectionBox]:
        rgb = to_rgb8(img)
        orig_w, orig_h = rgb.size
        min_thr = min([default_threshold, *self.class_thresholds.values()])
        conf_floor = float(min_thr * candidate_floor_factor)

        if not self.enable_tiling or max(orig_w, orig_h) <= int(self.tile_size * 1.25):
            boxes_np, scores_np, clss_np = self._predict_single(rgb, conf_floor)
        else:
            offs = tile_offsets(orig_w, orig_h, self.tile_size, self.tile_stride)
            all_b, all_s, all_c = [], [], []
            for ox, oy in offs:
                crop = rgb.crop((ox, oy, min(orig_w, ox + self.tile_size), min(orig_h, oy + self.tile_size)))
                b, s, c = self._predict_single(crop, conf_floor)
                if len(b) > 0:
                    b[:, [0, 2]] += ox
                    b[:, [1, 3]] += oy
                    all_b.append(b)
                    all_s.append(s)
                    all_c.append(c)
            if not all_b:
                return []
            boxes_t = torch.from_numpy(np.concatenate(all_b, axis=0))
            scores_t = torch.from_numpy(np.concatenate(all_s, axis=0))
            clss_t = torch.from_numpy(np.concatenate(all_c, axis=0))
            # Class-offset boxes for per-class torchvision.ops.nms
            max_coord = float(max(orig_w, orig_h)) + 100.0
            offsets_t = clss_t.to(boxes_t.dtype).unsqueeze(1) * max_coord
            keep = torch_nms(boxes_t + offsets_t, scores_t, self.nms_iou)
            boxes_np = boxes_t[keep].numpy()
            scores_np = scores_t[keep].numpy()
            clss_np = clss_t[keep].numpy()

        results: list[DetectionBox] = []
        for box, sc, cls_i in zip(boxes_np, scores_np, clss_np):
            cls_name = self.classes[int(cls_i)]
            thr = float(self.class_thresholds.get(cls_name, default_threshold))
            if float(sc) < thr * candidate_floor_factor:
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            norm_cx = ((x0 + x1) * 0.5) / max(float(orig_w), 1.0)
            norm_cy = ((y0 + y1) * 0.5) / max(float(orig_h), 1.0)
            results.append(
                DetectionBox(
                    cls=cls_name,
                    score=round(float(sc), 4),
                    threshold=round(thr, 4),
                    box=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
                    area_px=round(max(0.0, (x1 - x0) * (y1 - y0)), 1),
                    quadrant=infer_pad_quadrant(norm_cx, norm_cy),
                    threshold_ratio=round(float(sc) / max(thr, 1e-6), 4),
                )
            )
        results.sort(key=lambda d: d.threshold_ratio, reverse=True)
        return results


class PyTorchYoloWorldDetector(PyTorchYoloDetector):
    """Zero-shot open-vocabulary PyTorch YOLO-World (.pt) configured for Wire Bonding prompts."""

    WIREBOND_PROMPTS: dict[str, str] = {
        "broken gold bond wire": "broken_wire",
        "missing wire on bond pad": "missing_wire",
        "lifted ball bond": "lifted_ball",
        "lifted stitch bond tail": "lifted_stitch",
        "off center ball bond on pad": "off_center_ball",
        "swept curved bonding wire": "wire_sweep",
        "touching shorted bonding wires": "wire_short",
        "sagging wire loop": "sagging_loop",
    }

    def __init__(
        self,
        weights_pt: str | Path = "yolov8s-worldv2.pt",
        class_thresholds: dict[str, float] | None = None,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLOWorld

        self.device = select_torch_device(device)
        self.model = YOLOWorld(str(weights_pt))
        prompt_list = list(self.WIREBOND_PROMPTS.keys())
        self.model.set_classes(prompt_list)
        self.name = Path(weights_pt).stem
        self.classes = tuple(self.WIREBOND_PROMPTS[p] for p in prompt_list)
        self.class_thresholds = class_thresholds or {c: 0.25 for c in self.classes}
        self.enable_tiling = False
        self.tile_size = 640
        self.tile_stride = 480
        self.nms_iou = 0.45


class PyTorchFewShotPrototypeDetector(EdgeDetector):
    """Pure-PyTorch ResNet18 Few-shot Feature Prototype Detector (.pt) for rapid AOI validation.

    Extracts intermediate spatial feature maps (`layer2 + layer3`, 384-d) via PyTorch hooks,
    learns L2-normalized class prototypes + spatial defect localization from a handful of
    reference defect & good images, and saves/loads pure `.pt` checkpoints via `torch.save`.
    """

    def __init__(
        self,
        checkpoint_pt: str | Path | None = None,
        pretrained_backbone: bool = True,
        input_size: int = 320,
        device: str | None = None,
    ) -> None:
        self.device = select_torch_device(device)
        self.size = input_size
        self.name = "pytorch_resnet18_fewshot_prototype"

        weights = models.ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = models.resnet18(weights=weights).to(self.device).eval()
        for param in backbone.parameters():
            param.requires_grad_(False)
        self.backbone = backbone

        self._feats: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._make_hook("layer2"))
        self.backbone.layer3.register_forward_hook(self._make_hook("layer3"))

        self.classes: tuple[str, ...] = ()
        self.class_thresholds: dict[str, float] = {}
        self.defect_prototypes: torch.Tensor | None = None  # (C, 384)
        self.good_global_proto: torch.Tensor | None = None  # (1, 384)
        self.good_spatial_proto: torch.Tensor | None = None  # (H, W, 384)

        if checkpoint_pt and Path(checkpoint_pt).exists():
            self.load_pt(checkpoint_pt)

    def _make_hook(self, layer_name: str):
        def _hook(_module, _inp, output: torch.Tensor) -> None:
            self._feats[layer_name] = output.detach()

        return _hook

    @torch.no_grad()
    def extract_feature_map(self, img: Image.Image) -> torch.Tensor:
        """Return L2-normalized (H_grid, W_grid, 384) torch.Tensor on self.device."""
        x = pil_to_normalized_tensor(img, self.size, self.device)
        _ = self.backbone(x)
        f2 = F.avg_pool2d(self._feats["layer2"], kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(self._feats["layer3"], kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([f2, f3_up], dim=1)[0]  # (384, H, W)
        grid = cat.permute(1, 2, 0).contiguous()
        return F.normalize(grid, p=2, dim=-1)

    @torch.no_grad()
    def fit_support_set(
        self,
        good_images: list[Image.Image],
        defect_examples: dict[str, list[Image.Image]],
        base_threshold: float = 0.68,
    ) -> None:
        """Fit Few-shot class prototypes in pure PyTorch from good & labeled defect examples."""
        good_maps = torch.stack([self.extract_feature_map(im) for im in good_images], dim=0)
        self.good_spatial_proto = F.normalize(good_maps.mean(dim=0), p=2, dim=-1)
        good_vecs = F.normalize(good_maps.mean(dim=(1, 2)), p=2, dim=-1)
        self.good_global_proto = F.normalize(good_vecs.mean(dim=0, keepdim=True), p=2, dim=-1)

        cls_names: list[str] = []
        cls_vecs: list[torch.Tensor] = []
        for cls_name, imgs in sorted(defect_examples.items()):
            if not imgs or cls_name == "good":
                continue
            d_maps = torch.stack([self.extract_feature_map(im) for im in imgs], dim=0)
            # Focus prototype on spatial regions differing most from the normal good layout
            diff_mag = 1.0 - (d_maps * self.good_spatial_proto.unsqueeze(0)).sum(dim=-1)
            weights = F.softmax(diff_mag.view(len(imgs), -1) * 12.0, dim=-1).view(
                len(imgs), d_maps.shape[1], d_maps.shape[2], 1
            )
            salient_vec = (d_maps * weights).sum(dim=(1, 2)).mean(dim=0)
            cls_names.append(cls_name)
            cls_vecs.append(F.normalize(salient_vec, p=2, dim=-1))

        self.classes = tuple(cls_names)
        self.defect_prototypes = torch.stack(cls_vecs, dim=0)
        self.class_thresholds = {c: base_threshold for c in self.classes}

    def save_pt(self, pt_path: str | Path) -> Path:
        if self.defect_prototypes is None or self.good_spatial_proto is None:
            raise RuntimeError("Call fit_support_set() before save_pt().")
        out = Path(pt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "classes": self.classes,
                "class_thresholds": self.class_thresholds,
                "size": self.size,
                "defect_prototypes": self.defect_prototypes.cpu(),
                "good_global_proto": self.good_global_proto.cpu()
                if self.good_global_proto is not None
                else None,
                "good_spatial_proto": self.good_spatial_proto.cpu(),
            },
            out,
        )
        return out

    def load_pt(self, pt_path: str | Path) -> None:
        ckpt = torch.load(Path(pt_path), map_location=self.device, weights_only=True)
        self.classes = tuple(ckpt["classes"])
        self.class_thresholds = dict(ckpt["class_thresholds"])
        self.size = int(ckpt["size"])
        self.defect_prototypes = ckpt["defect_prototypes"].to(self.device)
        self.good_global_proto = (
            ckpt["good_global_proto"].to(self.device)
            if ckpt["good_global_proto"] is not None
            else None
        )
        self.good_spatial_proto = ckpt["good_spatial_proto"].to(self.device)

    @torch.no_grad()
    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.68,
        candidate_floor_factor: float = 0.60,
    ) -> list[DetectionBox]:
        if self.defect_prototypes is None or self.good_spatial_proto is None:
            raise RuntimeError("Few-shot prototype detector is not fitted or loaded.")

        rgb = to_rgb8(img)
        orig_w, orig_h = rgb.size
        fmap = self.extract_feature_map(rgb)  # (H, W, 384)
        gh, gw, _ = fmap.shape

        # Spatial deviation map relative to good layout
        diff_map = 1.0 - (fmap * self.good_spatial_proto).sum(dim=-1)  # (H, W)
        max_diff = float(diff_map.max().item())
        if max_diff < 0.045:
            return []

        weights = F.softmax(diff_map.view(-1) * 12.0, dim=-1).view(gh, gw, 1)
        query_vec = F.normalize((fmap * weights).sum(dim=(0, 1)), p=2, dim=-1)  # (384,)

        defect_sims = torch.mv(self.defect_prototypes, query_vec)  # (C,)
        best_idx = int(defect_sims.argmax().item())
        best_cls = self.classes[best_idx]
        best_sim = float(defect_sims[best_idx].item())

        # Combine prototype cosine similarity and spatial abnormality into calibrated confidence
        raw_conf = float(np.clip(best_sim * min(1.0, max_diff / 0.14), 0.0, 0.99))
        thr = float(self.class_thresholds.get(best_cls, default_threshold))
        if raw_conf < thr * candidate_floor_factor:
            return []

        # Localize bounding box around top-scoring spatial deviation region
        hot_mask = (diff_map >= max(max_diff * 0.62, 0.05)).cpu().numpy()
        ys, xs = np.where(hot_mask)
        if len(xs) == 0:
            peak = int(diff_map.view(-1).argmax().item())
            py, px = divmod(peak, gw)
            xs, ys = np.array([px]), np.array([py])

        x0 = max(0.0, (float(xs.min()) - 0.5) / gw * orig_w)
        y0 = max(0.0, (float(ys.min()) - 0.5) / gh * orig_h)
        x1 = min(float(orig_w), (float(xs.max()) + 1.5) / gw * orig_w)
        y1 = min(float(orig_h), (float(ys.max()) + 1.5) / gh * orig_h)

        norm_cx = ((x0 + x1) * 0.5) / max(float(orig_w), 1.0)
        norm_cy = ((y0 + y1) * 0.5) / max(float(orig_h), 1.0)
        return [
            DetectionBox(
                cls=best_cls,
                score=round(raw_conf, 4),
                threshold=round(thr, 4),
                box=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
                area_px=round(max(0.0, (x1 - x0) * (y1 - y0)), 1),
                quadrant=infer_pad_quadrant(norm_cx, norm_cy),
                threshold_ratio=round(raw_conf / max(thr, 1e-6), 4),
            )
        ]

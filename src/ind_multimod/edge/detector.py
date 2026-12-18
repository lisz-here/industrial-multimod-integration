"""Pure-PyTorch (.pt) EdgeDetector implementations with persistent Google Drive weight caching.

All pretrained weights (`resnet18-f37072fd.pth`, `yolov8s-worldv2.pt`, `yolo11n.pt`) are
stored in and loaded directly from `<workspace>/models/pretrained/` on Google Drive so
Colab VM restarts never trigger redundant downloads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.ops import nms as torch_nms

from ..schemas import DetectionBox, compute_tile_boxes, infer_pad_quadrant

NON_DEFECT_CLASSES: frozenset[str] = frozenset(
    {"good", "good wire", "good_wire", "normal", "ok", "pass"}
)


DEFECT_CLASS_ALIASES: dict[str, str] = {
    "sagged_loop": "sagged_wire",
    "sagging_loop": "sagged_wire",
}


def canonicalize_defect_name(raw_name: str) -> str:
    """Normalize dataset class names and unify synonyms (e.g. 'sagged_loop' -> 'sagged_wire')."""
    norm = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    return DEFECT_CLASS_ALIASES.get(norm, norm)


PRETRAINED_WEIGHT_URLS: dict[str, str] = {
    "resnet18-f37072fd.pth": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "yolov8s-worldv2.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt",
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
}


def select_torch_device(preferred: str | None = None) -> torch.device:
    """Pick CUDA in Colab, MPS on Apple Silicon, or CPU fallback."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_drive_weight_file(filename: str, pretrained_dir: str | Path) -> Path:
    """Ensure a pretrained weight file exists in Drive `models/pretrained/`; download once if absent."""
    p_dir = Path(pretrained_dir)
    p_dir.mkdir(parents=True, exist_ok=True)
    target = p_dir / filename
    if target.exists() and target.stat().st_size > 1024:
        return target

    if filename not in PRETRAINED_WEIGHT_URLS:
        return target

    url = PRETRAINED_WEIGHT_URLS[filename]
    print(f"[DriveCache] Downloading {filename} once to Drive -> {target}")
    tmp = target.with_suffix(target.suffix + ".part")
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=131072):
                    fh.write(chunk)
    tmp.rename(target)
    return target


def ensure_all_pretrained_weights_on_drive(
    models_dir: str | Path, include_ultralytics: bool = True
) -> dict[str, Path]:
    """Pre-populate Drive `models/pretrained/` with ResNet18 and YOLO/YOLO-World `.pt` weights."""
    pretrained_dir = Path(models_dir) / "pretrained"
    names = ["resnet18-f37072fd.pth"]
    if include_ultralytics:
        names.extend(["yolov8s-worldv2.pt", "yolo11n.pt"])
    return {name: ensure_drive_weight_file(name, pretrained_dir) for name in names}


def load_resnet18_backbone(
    pretrained: bool,
    device: torch.device,
    pretrained_dir: str | Path | None = None,
) -> nn.Module:
    """Load ResNet18 directly from Google Drive `models/pretrained/resnet18-f37072fd.pth`."""
    if not pretrained:
        backbone = models.resnet18(weights=None)
    elif pretrained_dir is not None:
        ckpt_file = ensure_drive_weight_file("resnet18-f37072fd.pth", pretrained_dir)
        backbone = models.resnet18(weights=None)
        state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state)
    else:
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    backbone = backbone.to(device).eval()
    for param in backbone.parameters():
        param.requires_grad_(False)
    return backbone


def resolve_yolo_weight_path(
    weights_pt: str | Path, pretrained_dir: str | Path | None
) -> Path:
    """Resolve bare YOLO weight filenames into persistent Drive `models/pretrained/`."""
    w_path = Path(weights_pt)
    if w_path.exists():
        return w_path
    if pretrained_dir is not None and not w_path.is_absolute() and len(w_path.parts) == 1:
        p_dir = Path(pretrained_dir)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(p_dir / "ultralytics_cfg"))
        return ensure_drive_weight_file(w_path.name, p_dir)
    return w_path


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


def pil_to_normalized_tensor(
    img: Image.Image, size: int, device: torch.device
) -> torch.Tensor:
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

    def detect_with_mask(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.60,
    ) -> tuple[list[DetectionBox], np.ndarray | None]:
        """Return `(detections, pixel_mask)` where `pixel_mask` is (H, W) float32 in [0, 1]."""
        dets = self.detect(
            img,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        if not dets:
            return dets, None
        w, h = img.size
        mask = np.zeros((h, w), dtype=np.float32)
        for d in dets:
            x0, y0, x1, y1 = (
                max(0, int(round(d.box[0]))),
                max(0, int(round(d.box[1]))),
                min(w, int(round(d.box[2]))),
                min(h, int(round(d.box[3]))),
            )
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], float(d.score))
        return dets, mask


class PyTorchYoloDetector(EdgeDetector):
    """Native PyTorch Ultralytics YOLO (.pt) detector backed by persistent Drive weight cache."""

    def __init__(
        self,
        weights_pt: str | Path = "yolo11n.pt",
        pretrained_dir: str | Path | None = None,
        class_thresholds: dict[str, float] | None = None,
        enable_tiling: bool = True,
        tile_size: int = 640,
        tile_stride: int = 480,
        tile_wh: tuple[int, int] | None = None,
        tile_stride_xy: tuple[int, int] | None = None,
        nms_iou: float = 0.50,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.device = select_torch_device(device)
        resolved_pt = resolve_yolo_weight_path(weights_pt, pretrained_dir)
        self.model = YOLO(str(resolved_pt))
        self.name = resolved_pt.stem
        names_map: dict[int, str] = self.model.names
        self.classes = tuple(names_map[i] for i in sorted(names_map))
        self.class_thresholds = class_thresholds or {}
        self.enable_tiling = enable_tiling
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_wh = tile_wh
        self.tile_stride_xy = tile_stride_xy
        self.nms_iou = nms_iou

    def _predict_single(
        self, crop: Image.Image, conf_floor: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

        use_rect_tiles = (
            self.enable_tiling
            and self.tile_wh is not None
            and (orig_w > self.tile_wh[0] or orig_h > self.tile_wh[1])
        )
        use_square_tiles = (
            self.enable_tiling
            and self.tile_wh is None
            and max(orig_w, orig_h) > int(self.tile_size * 1.25)
        )
        if not use_rect_tiles and not use_square_tiles:
            boxes_np, scores_np, clss_np = self._predict_single(rgb, conf_floor)
        else:
            if use_rect_tiles and self.tile_wh is not None:
                tw, th = self.tile_wh
                sx, sy = self.tile_stride_xy or (max(1, tw * 3 // 5), max(1, th // 2))
                tile_boxes = compute_tile_boxes(orig_w, orig_h, tw, th, sx, sy)
            else:
                offs = tile_offsets(orig_w, orig_h, self.tile_size, self.tile_stride)
                tile_boxes = [
                    (ox, oy, min(orig_w, ox + self.tile_size), min(orig_h, oy + self.tile_size))
                    for ox, oy in offs
                ]
            all_b, all_s, all_c = [], [], []
            for ox, oy, x1, y1 in tile_boxes:
                crop = rgb.crop((ox, oy, x1, y1))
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
            max_coord = float(max(orig_w, orig_h)) + 100.0
            offsets_t = clss_t.to(boxes_t.dtype).unsqueeze(1) * max_coord
            keep = torch_nms(boxes_t + offsets_t, scores_t, self.nms_iou)
            boxes_np = boxes_t[keep].numpy()
            scores_np = scores_t[keep].numpy()
            clss_np = clss_t[keep].numpy()

        results: list[DetectionBox] = []
        for box, sc, cls_i in zip(boxes_np, scores_np, clss_np):
            raw_cls_name = self.classes[int(cls_i)]
            if raw_cls_name.strip().lower() in NON_DEFECT_CLASSES:
                continue
            cls_name = canonicalize_defect_name(raw_cls_name)
            thr = float(
                self.class_thresholds.get(
                    cls_name, self.class_thresholds.get(raw_cls_name, default_threshold)
                )
            )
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

    def detect_with_mask(
        self,
        img: Image.Image,
        default_threshold: float = 0.45,
        candidate_floor_factor: float = 0.60,
    ) -> tuple[list[DetectionBox], np.ndarray | None]:
        """Extract native YOLO-Seg pixel masks if present, else box region masks."""
        rgb = to_rgb8(img)
        orig_w, orig_h = rgb.size
        dets = self.detect(
            rgb,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        # Check if underlying Ultralytics model outputs segmentation masks (e.g. yolo11n-seg.pt)
        min_thr = min([default_threshold, *self.class_thresholds.values()])
        preds = self.model.predict(
            rgb,
            conf=max(0.03, float(min_thr * candidate_floor_factor)),
            device=str(self.device),
            verbose=False,
        )[0]
        if getattr(preds, "masks", None) is not None and preds.masks is not None:
            m_data = preds.masks.data.detach().cpu()  # (N, Hm, Wm)
            if m_data.numel() > 0:
                up = F.interpolate(
                    m_data.unsqueeze(1).float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
                merged = up.max(dim=0).values.clamp(0.0, 1.0).numpy()
                return dets, merged
        return super().detect_with_mask(
            rgb,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )


class PyTorchYoloWorldDetector(PyTorchYoloDetector):
    """Zero-shot open-vocabulary PyTorch YOLO-World (.pt) backed by Drive weight cache."""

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
        pretrained_dir: str | Path | None = None,
        class_thresholds: dict[str, float] | None = None,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLOWorld

        self.device = select_torch_device(device)
        resolved_pt = resolve_yolo_weight_path(weights_pt, pretrained_dir)
        self.model = YOLOWorld(str(resolved_pt))
        prompt_list = list(self.WIREBOND_PROMPTS.keys())
        self.model.set_classes(prompt_list)
        self.name = resolved_pt.stem
        self.classes = tuple(self.WIREBOND_PROMPTS[p] for p in prompt_list)
        self.class_thresholds = class_thresholds or {c: 0.25 for c in self.classes}
        self.enable_tiling = False
        self.tile_size = 640
        self.tile_stride = 480
        self.nms_iou = 0.45


class PyTorchFewShotPrototypeDetector(EdgeDetector):
    """Pure-PyTorch ResNet18 Few-shot Feature Prototype Detector (.pt) backed by Drive cache."""

    def __init__(
        self,
        checkpoint_pt: str | Path | None = None,
        pretrained_backbone: bool = True,
        pretrained_dir: str | Path | None = None,
        input_size: int = 320,
        device: str | None = None,
    ) -> None:
        self.device = select_torch_device(device)
        self.size = input_size
        self.name = "pytorch_resnet18_fewshot_prototype"
        self.backbone = load_resnet18_backbone(
            pretrained=pretrained_backbone,
            device=self.device,
            pretrained_dir=pretrained_dir,
        )

        self._feats: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._make_hook("layer2"))  # type: ignore[union-attr]
        self.backbone.layer3.register_forward_hook(self._make_hook("layer3"))  # type: ignore[union-attr]

        self.classes: tuple[str, ...] = ()
        self.class_thresholds: dict[str, float] = {}
        self.defect_prototypes: torch.Tensor | None = None
        self.good_global_proto: torch.Tensor | None = None
        self.good_spatial_proto: torch.Tensor | None = None

        if checkpoint_pt and Path(checkpoint_pt).exists():
            self.load_pt(checkpoint_pt)

    def _make_hook(self, layer_name: str):
        def _hook(_module, _inp, output: torch.Tensor) -> None:
            self._feats[layer_name] = output.detach()

        return _hook

    @torch.no_grad()
    def extract_feature_map(self, img: Image.Image) -> torch.Tensor:
        x = pil_to_normalized_tensor(img, self.size, self.device)
        _ = self.backbone(x)
        f2 = F.avg_pool2d(self._feats["layer2"], kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(self._feats["layer3"], kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(
            f3, size=f2.shape[-2:], mode="bilinear", align_corners=False
        )
        cat = torch.cat([f2, f3_up], dim=1)[0]
        grid = cat.permute(1, 2, 0).contiguous()
        return F.normalize(grid, p=2, dim=-1)

    @torch.no_grad()
    def fit_support_set(
        self,
        good_images: list[Image.Image],
        defect_examples: dict[str, list[Image.Image]],
        base_threshold: float = 0.68,
    ) -> None:
        good_maps = torch.stack(
            [self.extract_feature_map(im) for im in good_images], dim=0
        )
        self.good_spatial_proto = F.normalize(good_maps.mean(dim=0), p=2, dim=-1)
        good_vecs = F.normalize(good_maps.mean(dim=(1, 2)), p=2, dim=-1)
        self.good_global_proto = F.normalize(
            good_vecs.mean(dim=0, keepdim=True), p=2, dim=-1
        )

        cls_names: list[str] = []
        cls_vecs: list[torch.Tensor] = []
        for cls_name, imgs in sorted(defect_examples.items()):
            if not imgs or cls_name == "good":
                continue
            d_maps = torch.stack([self.extract_feature_map(im) for im in imgs], dim=0)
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
        fmap = self.extract_feature_map(rgb)
        gh, gw, _ = fmap.shape

        diff_map = 1.0 - (fmap * self.good_spatial_proto).sum(dim=-1)
        max_diff = float(diff_map.max().item())
        if max_diff < 0.045:
            return []

        weights = F.softmax(diff_map.view(-1) * 12.0, dim=-1).view(gh, gw, 1)
        query_vec = F.normalize((fmap * weights).sum(dim=(0, 1)), p=2, dim=-1)

        defect_sims = torch.mv(self.defect_prototypes, query_vec)
        best_idx = int(defect_sims.argmax().item())
        best_cls = self.classes[best_idx]
        best_sim = float(defect_sims[best_idx].item())

        raw_conf = float(np.clip(best_sim * min(1.0, max_diff / 0.14), 0.0, 0.99))
        thr = float(self.class_thresholds.get(best_cls, default_threshold))
        if raw_conf < thr * candidate_floor_factor:
            return []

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

    @torch.no_grad()
    def detect_with_mask(
        self,
        img: Image.Image,
        default_threshold: float = 0.68,
        candidate_floor_factor: float = 0.60,
    ) -> tuple[list[DetectionBox], np.ndarray | None]:
        """Return detections plus full-resolution upsampled spatial deviation mask in [0, 1]."""
        rgb = to_rgb8(img)
        orig_w, orig_h = rgb.size
        dets = self.detect(
            rgb,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        fmap = self.extract_feature_map(rgb)
        assert self.good_spatial_proto is not None
        diff_map = (1.0 - (fmap * self.good_spatial_proto).sum(dim=-1)).clamp(min=0.0)
        up_diff = (
            F.interpolate(
                diff_map.unsqueeze(0).unsqueeze(0),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            .cpu()
            .numpy()
        )
        # Normalize salient region above background floor (0.045) into [0, 1] pixel mask
        norm_mask = np.clip((up_diff - 0.045) / max(float(up_diff.max()) - 0.045, 0.10), 0.0, 1.0)
        return dets, norm_mask.astype(np.float32)


class PyTorchMultiLabelCamDetector(EdgeDetector):
    """Pure-PyTorch ResNet18 Multi-Label Classifier + Spatial CAM Localizer (.pt) for 842 X-Ray scans.

    Because the public X-Ray Wire Bonding datasets (`wire_xray_v1` + `wire_xray_2_v4`) provide
    rich 12-class multi-label chip annotations (`_classes.csv`) without bounding boxes, this model
    learns multi-label defect classification at 512x512 and derives weakly-supervised pixel masks
    and hotspot ROI boxes directly from `layer4` Class Activation Maps (CAM).
    """

    def __init__(
        self,
        checkpoint_pt: str | Path | None = None,
        defect_classes: list[str] | tuple[str, ...] = (),
        pretrained_backbone: bool = True,
        pretrained_dir: str | Path | None = None,
        input_size: int = 512,
        device: str | None = None,
    ) -> None:
        self.device = select_torch_device(device)
        self.size = input_size
        self.name = "pytorch_resnet18_multilabel_cam"
        self._pretrained_dir = pretrained_dir
        self._pretrained_backbone = pretrained_backbone

        self.classes = tuple(defect_classes)
        self.class_thresholds: dict[str, float] = {c: 0.50 for c in self.classes}
        self.backbone: nn.Module | None = None
        self.head: nn.Linear | None = None
        self._layer4_feat: torch.Tensor | None = None

        if checkpoint_pt and Path(checkpoint_pt).exists():
            self.load_pt(checkpoint_pt)
        elif self.classes:
            self._init_network(len(self.classes))

    def _init_network(self, num_classes: int, unfreeze_all: bool = True) -> None:
        backbone = load_resnet18_backbone(
            pretrained=self._pretrained_backbone,
            device=self.device,
            pretrained_dir=self._pretrained_dir,
        )
        # Unfreeze full backbone so shallow conv1/layer1/layer2 adapt to thin 1-2px X-Ray bond wires
        for name, param in backbone.named_parameters():
            if unfreeze_all:
                param.requires_grad_(True)
            else:
                param.requires_grad_(name.startswith(("layer3", "layer4")))

        def _hook(_mod, _inp, out: torch.Tensor) -> None:
            self._layer4_feat = out

        backbone.layer4.register_forward_hook(_hook)  # type: ignore[union-attr]
        backbone.fc = nn.Identity()  # type: ignore[assignment]
        self.backbone = backbone
        self.head = nn.Linear(512, num_classes).to(self.device)

    def save_pt(self, pt_path: str | Path) -> Path:
        assert self.backbone is not None and self.head is not None
        out = Path(pt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "classes": self.classes,
                "class_thresholds": self.class_thresholds,
                "size": self.size,
                "backbone_state": self.backbone.state_dict(),
                "head_state": self.head.state_dict(),
            },
            out,
        )
        return out

    def load_pt(self, pt_path: str | Path) -> None:
        ckpt = torch.load(Path(pt_path), map_location="cpu", weights_only=True)
        self.classes = tuple(ckpt["classes"])
        self.class_thresholds = dict(ckpt["class_thresholds"])
        self.size = int(ckpt["size"])
        self._pretrained_backbone = False
        self._init_network(len(self.classes))
        assert self.backbone is not None and self.head is not None
        self.backbone.load_state_dict(ckpt["backbone_state"])
        self.head.load_state_dict(ckpt["head_state"])
        self.backbone.to(self.device).eval()
        self.head.to(self.device).eval()

    @torch.no_grad()
    def detect_with_mask(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.60,
    ) -> tuple[list[DetectionBox], np.ndarray | None]:
        assert self.backbone is not None and self.head is not None
        self.backbone.eval()
        self.head.eval()

        rgb = to_rgb8(img)
        orig_w, orig_h = rgb.size
        x = pil_to_normalized_tensor(rgb, self.size, self.device)
        pooled = self.backbone(x)  # (1, 512)
        logits = self.head(pooled)[0]  # (C,)
        probs = torch.sigmoid(logits).cpu().numpy()

        fmap = self._layer4_feat  # (1, 512, Hf, Wf)
        assert fmap is not None
        _, _, hf, wf = fmap.shape
        weights = self.head.weight.detach()  # (C, 512)

        results: list[DetectionBox] = []
        merged_mask = np.zeros((orig_h, orig_w), dtype=np.float32)

        for cls_i, cls_name in enumerate(self.classes):
            sc = float(probs[cls_i])
            thr = float(self.class_thresholds.get(cls_name, default_threshold))
            if sc < thr * candidate_floor_factor:
                continue

            # Compute class-specific spatial activation map (CAM)
            cam = torch.einsum("c,chw->hw", weights[cls_i], fmap[0])
            cam = F.relu(cam)
            cam_max = float(cam.max().item())
            if cam_max > 1e-6:
                cam_norm = cam / cam_max
            else:
                cam_norm = torch.zeros_like(cam)

            up_cam = (
                F.interpolate(
                    cam_norm.unsqueeze(0).unsqueeze(0),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )
            merged_mask = np.maximum(merged_mask, up_cam * sc)

            # Tighten hotspot localization to top >=0.75 peak region so bounding boxes
            # frame the specific defective wire/pad corner rather than 75% of the package
            hot = (cam_norm >= 0.75).cpu().numpy()
            ys, xs = np.where(hot)
            if len(xs) == 0:
                pk = int(cam_norm.view(-1).argmax().item())
                py, px = divmod(pk, wf)
                xs, ys = np.array([px]), np.array([py])

            x0 = max(0.0, (float(xs.min()) - 0.15) / wf * orig_w)
            y0 = max(0.0, (float(ys.min()) - 0.15) / hf * orig_h)
            x1 = min(float(orig_w), (float(xs.max()) + 1.15) / wf * orig_w)
            y1 = min(float(orig_h), (float(ys.max()) + 1.15) / hf * orig_h)
            pk_flat = int(cam_norm.view(-1).argmax().item())
            pky, pkx = divmod(pk_flat, wf)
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
        out_mask = merged_mask if merged_mask.max() > 0.05 else None
        return results, out_mask

    def detect(
        self,
        img: Image.Image,
        default_threshold: float = 0.50,
        candidate_floor_factor: float = 0.60,
    ) -> list[DetectionBox]:
        dets, _ = self.detect_with_mask(
            img,
            default_threshold=default_threshold,
            candidate_floor_factor=candidate_floor_factor,
        )
        return dets

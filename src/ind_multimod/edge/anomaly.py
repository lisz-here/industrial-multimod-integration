"""Pure-PyTorch (.pt) PatchCore Few-shot anomaly checker using Torchvision ResNet18 hooks.

Extracts intermediate `layer2 + layer3` 384-d patch descriptors directly in PyTorch on
CUDA / MPS / CPU, builds a greedy coreset memory bank from a handful of GOOD wire-bond units,
and saves/loads pure `.pt` checkpoints via `torch.save` (zero ONNX dependency).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import models

from ..schemas import PadQuadrant, infer_pad_quadrant
from .detector import (
    load_resnet18_backbone,
    pil_to_normalized_tensor,
    select_torch_device,
)


@dataclass
class AnomalyCheckOutput:
    score: float
    threshold: float
    flagged: bool
    heatmap: np.ndarray  # (H_grid, W_grid) float32 distance map
    peak_norm_xy: tuple[float, float]
    peak_quadrant: PadQuadrant


def _torch_greedy_coreset(
    features: torch.Tensor,
    max_patches: int = 1500,
    seed: int = 42,
    proj_dim: int = 128,
) -> torch.Tensor:
    """Greedy farthest-point coreset sampling on torch.Tensor."""
    if features.shape[0] <= max_patches:
        return features.clone()
    gen = torch.Generator(device=features.device)
    gen.manual_seed(seed)
    proj = torch.randn(
        (features.shape[1], proj_dim), generator=gen, device=features.device, dtype=features.dtype
    ) / (proj_dim**0.5)
    p = features @ proj
    chosen: list[int] = [int(torch.randint(0, p.shape[0], (1,), generator=gen, device=p.device).item())]
    min_dists = torch.cdist(p, p[chosen[0] : chosen[0] + 1]).squeeze(1)
    for _ in range(max_patches - 1):
        nxt = int(torch.argmax(min_dists).item())
        chosen.append(nxt)
        d_new = torch.cdist(p, p[nxt : nxt + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, d_new)
    return features[chosen].contiguous()


class TorchvisionPatchCoreChecker:
    """Native PyTorch ResNet18 PatchCore Few-shot anomaly detector (.pt memory bank)."""

    def __init__(
        self,
        bank_pt_path: str | Path | None = None,
        pretrained_backbone: bool = True,
        pretrained_dir: str | Path | None = None,
        input_size: int = 320,
        device: str | None = None,
    ) -> None:
        self.device = select_torch_device(device)
        self.size = input_size
        self.backbone = load_resnet18_backbone(
            pretrained=pretrained_backbone,
            device=self.device,
            pretrained_dir=pretrained_dir,
        )

        self._feats: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._make_hook("layer2"))  # type: ignore[union-attr]
        self.backbone.layer3.register_forward_hook(self._make_hook("layer3"))  # type: ignore[union-attr]

        self.bank: torch.Tensor | None = None
        self.threshold: float = 0.0

        if bank_pt_path and Path(bank_pt_path).exists():
            self.load_bank_pt(bank_pt_path)

    def _make_hook(self, name: str):
        def _hook(_module, _inp, output: torch.Tensor) -> None:
            self._feats[name] = output.detach()

        return _hook

    @torch.no_grad()
    def extract_patch_grid(self, img: Image.Image) -> torch.Tensor:
        """Return (rows, cols, 384) PyTorch patch feature tensor on self.device."""
        x = pil_to_normalized_tensor(img, self.size, self.device)
        _ = self.backbone(x)
        f2 = F.avg_pool2d(self._feats["layer2"], kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(self._feats["layer3"], kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([f2, f3_up], dim=1)[0]  # (384, H, W)
        return cat.permute(1, 2, 0).contiguous()

    @torch.no_grad()
    def fit_good_images(
        self,
        good_images: list[Image.Image],
        coreset_size: int = 1200,
        safety_margin: float = 1.20,
    ) -> float:
        """Build PyTorch PatchCore memory bank from few-shot good wire-bond images."""
        if not good_images:
            raise ValueError("Need at least 1 good reference image to fit PatchCore bank.")

        grids = [self.extract_patch_grid(im) for im in good_images]
        if len(grids) >= 4:
            split = max(2, int(len(grids) * 0.75))
            train_grids, calib_grids = grids[:split], grids[split:]
        else:
            train_grids, calib_grids = grids, grids

        flat_patches = torch.cat([g.reshape(-1, g.shape[-1]) for g in train_grids], dim=0)
        self.bank = _torch_greedy_coreset(flat_patches, max_patches=coreset_size)

        calib_scores: list[float] = []
        for g in calib_grids:
            q = g.reshape(-1, g.shape[-1])
            dists = torch.cdist(q, self.bank).min(dim=1).values
            calib_scores.append(float(dists.max().item()))

        max_good = max(calib_scores)
        if max_good < 1e-3:
            d_self = torch.cdist(flat_patches, self.bank).min(dim=1).values
            max_good = max(float(torch.quantile(d_self, 0.995).item()), 0.5)

        self.threshold = round(float(max_good * safety_margin), 4)
        return self.threshold

    def save_bank_pt(self, pt_path: str | Path) -> Path:
        if self.bank is None:
            raise RuntimeError("PatchCore bank has not been fitted yet.")
        out = Path(pt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "bank": self.bank.cpu(),
                "threshold": self.threshold,
                "size": self.size,
            },
            out,
        )
        return out

    def load_bank_pt(self, pt_path: str | Path) -> None:
        ckpt = torch.load(Path(pt_path), map_location=self.device, weights_only=True)
        self.bank = ckpt["bank"].to(self.device)
        self.threshold = float(ckpt["threshold"])
        self.size = int(ckpt["size"])

    @torch.no_grad()
    def check(self, img: Image.Image) -> AnomalyCheckOutput:
        if self.bank is None:
            raise RuntimeError("Call fit_good_images() or load_bank_pt() before check().")
        grid = self.extract_patch_grid(img)
        rows, cols, dim = grid.shape
        dists = torch.cdist(grid.reshape(-1, dim), self.bank).min(dim=1).values
        heatmap_t = dists.reshape(rows, cols)
        peak_flat = int(torch.argmax(heatmap_t).item())
        pr, pc = divmod(peak_flat, cols)
        norm_x = (pc + 0.5) / max(float(cols), 1.0)
        norm_y = (pr + 0.5) / max(float(rows), 1.0)
        score = round(float(heatmap_t[pr, pc].item()), 4)
        return AnomalyCheckOutput(
            score=score,
            threshold=round(self.threshold, 4),
            flagged=bool(score >= self.threshold),
            heatmap=heatmap_t.cpu().numpy(),
            peak_norm_xy=(round(norm_x, 3), round(norm_y, 3)),
            peak_quadrant=infer_pad_quadrant(norm_x, norm_y),
        )

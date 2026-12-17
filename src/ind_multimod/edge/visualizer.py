"""Intermediate visual debugging artifacts: BBox annotations + pixel masks + anomaly heatmaps on raw images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib import cm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from ..schemas import DetectionBox
from .anomaly import AnomalyCheckOutput
from .detector import to_rgb8


def _upsample_2d(grid: np.ndarray, width: int, height: int) -> np.ndarray:
    """Smoothly upsample a 2D float32 grid to (height, width) using bicubic PIL resize."""
    g = np.asarray(grid, dtype=np.float32)
    pil_f = Image.fromarray(g, mode="F").resize((width, height), Image.BICUBIC)
    return np.asarray(pil_f, dtype=np.float32)


def _binary_contour(binary_mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Compute a crisp contour ring from a boolean (H, W) mask using pure NumPy shifts."""
    m = binary_mask.astype(bool)
    if not m.any():
        return m
    eroded = m.copy()
    for _ in range(max(1, thickness)):
        up = np.pad(eroded[1:, :], ((0, 1), (0, 0)), constant_values=False)
        dn = np.pad(eroded[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        lf = np.pad(eroded[:, 1:], ((0, 0), (0, 1)), constant_values=False)
        rt = np.pad(eroded[:, :-1], ((0, 0), (1, 0)), constant_values=False)
        eroded = eroded & up & dn & lf & rt
    return m & (~eroded)


def render_annotated_mask_overlay(
    raw_img: Image.Image,
    detections: list[DetectionBox],
    detector_mask: np.ndarray | None = None,
    anomaly: AnomalyCheckOutput | None = None,
    mask_alpha: float = 0.38,
) -> Image.Image:
    """Overlay pixel-level defect/anomaly mask + contour + BBox labels onto the original image."""
    rgb = to_rgb8(raw_img)
    w, h = rgb.size
    base = np.asarray(rgb, dtype=np.float32).copy()

    # 1. Overlay detector pixel mask (red-orange tint + bright yellow contour)
    has_det_mask = False
    if detector_mask is not None:
        dm = (
            _upsample_2d(detector_mask, w, h)
            if detector_mask.shape != (h, w)
            else detector_mask
        )
        fg = dm >= 0.38
        if fg.any():
            has_det_mask = True
            alpha = (np.clip(dm, 0.0, 1.0) * mask_alpha)[..., None]
            tint = np.array([255.0, 68.0, 48.0], dtype=np.float32)
            base = np.where(fg[..., None], base * (1.0 - alpha) + tint * alpha, base)
            contour = _binary_contour(fg, thickness=max(2, min(w, h) // 220))
            base[contour] = np.array([255.0, 235.0, 40.0], dtype=np.float32)

    # 2. If closed-set detector had no foreground mask, overlay thresholded PatchCore anomaly mask!
    if not has_det_mask and anomaly is not None and anomaly.flagged:
        up_anom = _upsample_2d(anomaly.heatmap, w, h)
        anom_fg = up_anom >= float(anomaly.threshold)
        if anom_fg.any():
            rel = np.clip(
                (up_anom - anomaly.threshold * 0.85)
                / max(anomaly.threshold * 0.8, 1e-4),
                0.2,
                1.0,
            )
            alpha = (rel * mask_alpha)[..., None]
            tint = np.array([0.0, 215.0, 255.0], dtype=np.float32)
            base = np.where(
                anom_fg[..., None], base * (1.0 - alpha) + tint * alpha, base
            )
            contour = _binary_contour(anom_fg, thickness=max(2, min(w, h) // 220))
            base[contour] = np.array([0.0, 255.0, 255.0], dtype=np.float32)

    canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    box_w = max(2, min(w, h) // 180)

    # 3. Draw bounding boxes and readable dark-backed text pills
    for det in detections:
        x0, y0, x1, y1 = det.box
        if det.threshold_ratio >= 1.15:
            color = (255, 50, 50)
            tag_prefix = "NG_CONF"
        else:
            color = (255, 175, 0)
            tag_prefix = "CAND"
        draw.rectangle([x0, y0, x1, y1], outline=color, width=box_w)
        label = f"{tag_prefix}: {det.cls} {det.score:.2f} (thr {det.threshold:.2f})"
        tx = max(2, int(x0))
        ty = max(2, int(y0) - 16)
        tw = min(w - tx - 2, len(label) * 6 + 8)
        draw.rectangle([tx, ty, tx + tw, ty + 14], fill=(18, 20, 24))
        draw.text((tx + 4, ty + 1), label, fill=color)

    if anomaly is not None and anomaly.flagged:
        px = int(anomaly.peak_norm_xy[0] * w)
        py = int(anomaly.peak_norm_xy[1] * h)
        r = max(14, int(min(w, h) * 0.055))
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(0, 245, 255), width=box_w)
        alabel = f"PatchCore {anomaly.score:.2f} >= {anomaly.threshold:.2f}"
        tx = max(2, min(w - len(alabel) * 6 - 12, px - r))
        ty = min(h - 18, max(2, py + r + 3))
        draw.rectangle([tx, ty, tx + len(alabel) * 6 + 8, ty + 14], fill=(18, 20, 24))
        draw.text((tx + 4, ty + 1), alabel, fill=(0, 245, 255))

    return canvas


def render_anomaly_heatmap_overlay(
    raw_img: Image.Image,
    anomaly: AnomalyCheckOutput,
) -> Image.Image:
    """Overlay continuous PatchCore anomaly distance heatmap + alarm threshold contour onto raw image."""
    rgb = to_rgb8(raw_img)
    w, h = rgb.size
    base = np.asarray(rgb, dtype=np.float32) / 255.0

    up = _upsample_2d(anomaly.heatmap, w, h)
    thr = max(float(anomaly.threshold), 1e-4)
    # Normalize so threshold sits at 0.55 of the Turbo colormap range
    norm = np.clip(up / (thr * 1.85), 0.0, 1.0)
    cmap_rgba = matplotlib.colormaps["turbo"](norm)[..., :3].astype(np.float32)

    # Adaptive alpha: keep quiet normal wire areas crisp (0.16), highlight hot spots (up to 0.58)
    alpha = (0.16 + 0.42 * np.power(norm, 1.2))[..., None]
    blended = np.clip(base * (1.0 - alpha) + cmap_rgba * alpha, 0.0, 1.0)
    out_u8 = (blended * 255.0).astype(np.uint8)

    alarm_mask = up >= thr
    if alarm_mask.any():
        contour = _binary_contour(alarm_mask, thickness=max(2, min(w, h) // 220))
        out_u8[contour] = np.array([255, 255, 255], dtype=np.uint8)

    return Image.fromarray(out_u8, mode="RGB")


def render_three_panel_inspection_card(
    raw_img: Image.Image,
    annotated_mask_img: Image.Image,
    heatmap_mask_img: Image.Image,
    header_title: str,
    footer_note: str = "",
    panel_max_side: int = 520,
) -> Image.Image:
    """Compose `[Raw | Model BBox + Pixel Mask | PatchCore Heatmap Mask]` side-by-side card."""
    rgb = to_rgb8(raw_img)
    w, h = rgb.size
    scale = min(1.0, panel_max_side / float(max(w, h)))
    pw, ph = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    p1 = rgb.resize((pw, ph), Image.LANCZOS)
    p2 = annotated_mask_img.resize((pw, ph), Image.LANCZOS)
    p3 = heatmap_mask_img.resize((pw, ph), Image.LANCZOS)

    pad = 10
    top_bar = 44
    sub_bar = 22
    bot_bar = 30 if footer_note else 10
    total_w = pw * 3 + pad * 4
    total_h = top_bar + sub_bar + ph + bot_bar

    card = Image.new("RGB", (total_w, total_h), color=(22, 25, 32))
    draw = ImageDraw.Draw(card)
    draw.text((pad, 12), header_title, fill=(245, 247, 250))

    col_titles = [
        "[1] Raw Image (Original)",
        "[2] Detector BBox + Pixel Mask Overlay",
        "[3] PatchCore Anomaly Heatmap + Threshold Contour",
    ]
    for idx, (pane, ctitle) in enumerate(zip((p1, p2, p3), col_titles)):
        x = pad + idx * (pw + pad)
        draw.text((x + 4, top_bar + 2), ctitle, fill=(180, 200, 225))
        card.paste(pane, (x, top_bar + sub_bar))

    if footer_note:
        draw.text((pad, top_bar + sub_bar + ph + 7), footer_note, fill=(120, 235, 175))
    return card


class DebugVisualStore:
    """Persists full-resolution annotated masks, heatmaps, 3-panel cards, and summary grids on Drive."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace = Path(workspace_root)
        self.root = self.workspace / "debug_visuals"
        self.masks_dir = self.root / "annotated_masks"
        self.heatmaps_dir = self.root / "anomaly_heatmaps"
        self.panels_dir = self.root / "three_panel_cards"
        for d in (self.masks_dir, self.heatmaps_dir, self.panels_dir):
            d.mkdir(parents=True, exist_ok=True)

    def save_unit_visuals(
        self,
        unit_id: str,
        triage_level: str,
        raw_img: Image.Image,
        detections: list[DetectionBox],
        detector_mask: np.ndarray | None,
        anomaly: AnomalyCheckOutput,
        gt_verdict: str | None = None,
        gt_class: str | None = None,
        edge_verdict: str = "OK",
    ) -> dict[str, Path]:
        annot_img = render_annotated_mask_overlay(
            raw_img, detections=detections, detector_mask=detector_mask, anomaly=anomaly
        )
        heat_img = render_anomaly_heatmap_overlay(raw_img, anomaly=anomaly)

        top_det = (
            f"{detections[0].cls}({detections[0].score:.2f})" if detections else "none"
        )
        header = (
            f"{unit_id} | Triage: {triage_level} | Edge: {edge_verdict} (Top: {top_det}) | "
            f"PatchCore: {anomaly.score:.2f}/{anomaly.threshold:.2f} | "
            f"GT: {gt_verdict or '?'} ({gt_class or '?'})"
        )
        panel_img = render_three_panel_inspection_card(
            raw_img, annot_img, heat_img, header_title=header
        )

        m_sub = self.masks_dir / triage_level
        h_sub = self.heatmaps_dir / triage_level
        p_sub = self.panels_dir / triage_level
        for sub in (m_sub, h_sub, p_sub):
            sub.mkdir(parents=True, exist_ok=True)

        annot_path = m_sub / f"{unit_id}_annotated_mask.jpg"
        heat_path = h_sub / f"{unit_id}_anomaly_mask.jpg"
        panel_path = p_sub / f"{unit_id}_panel.jpg"

        annot_img.save(annot_path, format="JPEG", quality=92)
        heat_img.save(heat_path, format="JPEG", quality=90)
        panel_img.save(panel_path, format="JPEG", quality=90)

        return {
            "annotated_mask": annot_path,
            "anomaly_mask": heat_path,
            "panel": panel_path,
        }

    def render_edge_summary_grid(
        self,
        records: list[dict[str, Any]],
        output_path: str | Path,
        max_samples: int = 9,
    ) -> Path:
        """Create a multi-row contact sheet of 3-panel cards across NG_CONFIDENT, UNCERTAIN, and OK."""
        # Prioritize showing NG_CONFIDENT & UNCERTAIN first, plus a couple of OK references
        ng_c = [r for r in records if r["triage_level"] == "NG_CONFIDENT"]
        unc = [r for r in records if r["triage_level"] == "UNCERTAIN"]
        ok = [r for r in records if r["triage_level"] == "OK"]

        selected: list[dict[str, Any]] = []
        for bucket, quota in ((ng_c, 4), (unc, 4), (ok, 2)):
            selected.extend(bucket[:quota])
        if len(selected) < min(max_samples, len(records)):
            seen = {r["unit_id"] for r in selected}
            for r in records:
                if r["unit_id"] not in seen:
                    selected.append(r)
                if len(selected) >= max_samples:
                    break
        selected = selected[:max_samples]

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not selected:
            return out

        panel_imgs = [Image.open(r["panel_path"]).convert("RGB") for r in selected]
        pw, ph = panel_imgs[0].size
        sheet = Image.new("RGB", (pw, ph * len(panel_imgs)), color=(18, 20, 26))
        for i, pim in enumerate(panel_imgs):
            sheet.paste(pim.resize((pw, ph), Image.LANCZOS), (0, i * ph))
        sheet.save(out, format="PNG")
        return out

    def render_vlm_review_grid(
        self,
        reviewed_items: list[dict[str, Any]],
        output_path: str | Path,
        max_items: int = 12,
    ) -> Path:
        """Render contact sheet showing Annotated+Mask overlays paired with Cloud VLM verdicts."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        subset = reviewed_items[:max_items]
        if not subset:
            return out

        cols = min(3, len(subset))
        rows = (len(subset) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows))
        axes_flat = np.atleast_1d(axes).reshape(-1)

        for idx, ax in enumerate(axes_flat):
            if idx >= len(subset):
                ax.axis("off")
                continue
            item = subset[idx]
            uid = item["unit_id"]
            mask_cand = self.masks_dir / "UNCERTAIN" / f"{uid}_annotated_mask.jpg"
            img_path = mask_cand if mask_cand.exists() else Path(item["image_path"])
            im = Image.open(img_path).convert("RGB")
            ax.imshow(im)
            verdict = item["vlm_verdict"]
            title_color = "#1b8a3b" if verdict == "OK" else "#c92a2a"
            ax.set_title(
                f"{uid} | Edge:{item['edge_verdict']} -> VLM:{verdict} ({item['refined_class']})\n"
                f"GT:{item['gt_verdict']}({item['gt_class']}) | FA:{item['false_alarm_type']}",
                fontsize=9.5,
                color=title_color,
                fontweight="bold",
            )
            ax.axis("off")

        fig.suptitle(
            "Cloud VLM Review on UNCERTAIN Units (Raw Image + Edge Pixel Mask & BBox Overlay)",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out, dpi=145)
        plt.close(fig)
        return out

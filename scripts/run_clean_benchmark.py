#!/usr/bin/env python3
"""Production-realistic Clean Wire-Bonding Benchmark Runner (Track A: Optical AOI | Track B: 842 X-Ray).

Key improvements over the initial demo strip:
1. 100% real, unwatermarked micrographs / X-Ray scans unpacked directly from Google Drive
   `datasets/roboflow_clean_wirebond_bundle.tar.gz` (strictly split into `train` vs held-out `valid/test`).
2. Edge-realistic fixed 512x512 inference:
   - `aoi`: Fine-tunes compact PyTorch `YOLO11n` (512px) on 435 NTUST Optical AOI train images
     (ignoring benign `'good wire'` boxes when triggering defects) and evaluates on 36 unseen `valid+test` images.
   - `xray`: Fine-tunes compact PyTorch `ResNet18 Multi-Label + Spatial CAM` (512px) on 670 X-Ray train scans
     (`wire_xray_v1` + `wire_xray_2_v4`) and evaluates on 86 unseen `test` X-Ray scans.
3. Production `micro_roi` (~22 KB) Cloud VLM upload: sends `[288x288 Global Overview | 288x288 1:1 Micro-ROI]`
   to `qwen3-vl-plus` instead of multi-megabyte full frames.
4. Separate non-overlapping output directories (`reports_clean_aoi/` vs `reports_clean_xray/`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

from ind_multimod.analytics import WireBondAnalyticsEngine
from ind_multimod.bus import DriveFileBus
from ind_multimod.data import (
    synthesize_stage1a_telemetry,
    unpack_clean_roboflow_bundle_if_needed,
)
from ind_multimod.edge import (
    DebugVisualStore,
    EdgeDetector,
    PyTorchMultiLabelCamDetector,
    PyTorchYoloDetector,
    SmartTriageConfig,
    SmartTriageRouter,
    TorchvisionPatchCoreChecker,
    ensure_all_pretrained_weights_on_drive,
)
from ind_multimod.edge.detector import (
    NON_DEFECT_CLASSES,
    canonicalize_defect_name,
    pil_to_normalized_tensor,
    resolve_yolo_weight_path,
    select_torch_device,
)
from ind_multimod.schemas import InspectionEvent, VLMReviewResult
from ind_multimod.vlm import WireBondVLMReviewer, create_vlm_provider_from_env


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


# ---------------------------------------------------------------------------
# Track A: Clean NTUST Optical AOI (471 BBox images: 435 train / 36 held-out)
# ---------------------------------------------------------------------------


def prepare_clean_aoi_splits(clean_root: Path) -> tuple[Path, list[Path], list[dict[str, Any]]]:
    """Return `(fixed_data_yaml, good_train_imgs, heldout_eval_manifest)` for NTUST Optical AOI."""
    src_ntust_dir = clean_root / "ntust_aoi"
    # Stage dataset onto fast local SSD (/tmp) when running on Colab Drive FUSE mount
    if str(src_ntust_dir).startswith("/content/drive"):
        ssd_ntust = Path("/tmp/ind_multimod_ssd/ntust_aoi")
        if not (ssd_ntust / "data.yaml").exists():
            print("[CleanAOI] Staging 471 NTUST images from Drive FUSE to local SSD (/tmp) once...")
            ssd_ntust.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_ntust_dir, ssd_ntust, dirs_exist_ok=True)
        ntust_dir = ssd_ntust
    else:
        ntust_dir = src_ntust_dir
    raw_yaml = yaml.safe_load((ntust_dir / "data.yaml").read_text(encoding="utf-8"))
    names: list[str] = list(raw_yaml["names"])

    # Rewrite data.yaml with absolute Drive paths so Ultralytics resolves splits reliably anywhere
    fixed_yaml_path = ntust_dir / "data_resolved.yaml"
    fixed_cfg = {
        "path": str(ntust_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    fixed_yaml_path.write_text(yaml.safe_dump(fixed_cfg, sort_keys=False), encoding="utf-8")

    def _parse_gt(img_p: Path) -> tuple[str, str]:
        lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.txt"
        defect_hits: list[str] = []
        if lbl_p.exists() and not lbl_p.name.startswith("."):
            for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if not parts or not parts[0].isdigit():
                    continue
                cls_id = int(parts[0])
                if 0 <= cls_id < len(names):
                    cname = names[cls_id]
                    if cname.strip().lower() not in NON_DEFECT_CLASSES:
                        defect_hits.append(canonicalize_defect_name(cname))
        if defect_hits:
            return "NG", defect_hits[0]
        return "OK", "good"

    good_train_imgs: list[Path] = []
    for img_p in sorted((ntust_dir / "train" / "images").glob("*")):
        if img_p.name.startswith("."):
            continue
        verdict, _ = _parse_gt(img_p)
        if verdict == "OK":
            good_train_imgs.append(img_p)

    eval_imgs = [
        p
        for p in (
            sorted((ntust_dir / "valid" / "images").glob("*"))
            + sorted((ntust_dir / "test" / "images").glob("*"))
        )
        if not p.name.startswith(".")
    ]
    bonders = ("BONDER-01", "BONDER-02", "BONDER-03")
    eval_manifest: list[dict[str, Any]] = []
    for idx, img_p in enumerate(eval_imgs):
        gt_verdict, gt_cls = _parse_gt(img_p)
        # Align telemetry regimes realistically with real optical defect types
        if gt_verdict == "OK":
            bonder_id = "BONDER-01"
            regime = "nominal"
        elif gt_cls in ("missing_wire", "broken_wire"):
            bonder_id = "BONDER-02"
            regime = "capillary_wear_usg_drop"
        else:
            bonder_id = "BONDER-03"
            regime = "stage_thermal_airflow_drift"

        eval_manifest.append(
            {
                "unit_id": f"AOI-U{idx + 1:04d}",
                "strip_id": f"AOI-STRIP-{(idx // 12) + 1:02d}",
                "bonder_id": bonder_id if idx % 5 != 0 else bonders[idx % 3],
                "regime": regime,
                "perturbation_tag": "clean_real_aoi",
                "image_path": str(img_p),
                "image_name": img_p.name,
                "ground_truth_verdict": gt_verdict,
                "ground_truth_class": gt_cls,
            }
        )
    return fixed_yaml_path, good_train_imgs[:24], eval_manifest


def ensure_trained_aoi_yolo(
    data_yaml: Path,
    models_dir: Path,
    epochs: int = 40,
    imgsz: int = 640,
    retrain: bool = False,
) -> PyTorchYoloDetector:
    target_pt = models_dir / f"clean_ntust_aoi_yolo11n_{imgsz}_v2.pt"
    pretrained_dir = models_dir / "pretrained"
    if not target_pt.exists() or retrain:
        from ultralytics import YOLO

        base_pt = resolve_yolo_weight_path("yolo11n.pt", pretrained_dir)
        device = str(select_torch_device())
        print(
            f"[CleanAOI] Fine-tuning compact YOLO11n ({imgsz}px, {epochs} epochs, rot/flip aug) on real NTUST micrographs..."
        )
        model = YOLO(str(base_pt))
        res = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=16,
            degrees=15.0,
            flipud=0.5,
            fliplr=0.5,
            device=device,
            project=str(models_dir.parent / "runs"),
            name=f"ntust_aoi_yolo11n_{imgsz}_v2",
            exist_ok=True,
            verbose=False,
        )
        best_pt = Path(res.save_dir) / "weights" / "best.pt"
        shutil.copy2(best_pt, target_pt)
        print(f"[CleanAOI] Saved fine-tuned YOLO11n -> {target_pt}")
    else:
        print(f"[CleanAOI] Reusing persisted fine-tuned YOLO11n -> {target_pt}")

    return PyTorchYoloDetector(
        weights_pt=target_pt,
        pretrained_dir=pretrained_dir,
        class_thresholds={
            "broken_wire": 0.40,
            "missing_wire": 0.40,
            "sagged_wire": 0.40,
        },
        enable_tiling=False,
    )


# ---------------------------------------------------------------------------
# Track B: Clean Post-Molding X-Ray (842 scans: 670 train / 86 held-out test)
# ---------------------------------------------------------------------------

XRAY_DEFECT_CLASSES: tuple[str, ...] = (
    "wire_touch",
    "wire_sweep",
    "broken_wire",
    "broken_ball_neck",
    "lifted_stitch",
    "depress_wire",
    "ball_short_metal",
    "inner_shift_lead",
    "foreign_material",
    "damaged_unit",
    "double_boad",
    "conductive_ink",
)


def _preload_xray_tensors_to_ram(
    records: list[tuple[Path, np.ndarray]],
    size: int = 576,
    io_threads: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read X-Ray JPEGs from Google Drive ONCE in parallel into compact uint8 RAM tensors.

    Eliminates 20,000+ repeated per-epoch Google Drive FUSE file-open RPCs.
    """
    t0 = time.perf_counter()

    def _read_one(idx_rec: tuple[int, tuple[Path, np.ndarray]]) -> tuple[int, np.ndarray, np.ndarray]:
        i, (img_p, target_vec) = idx_rec
        im = Image.open(img_p).convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
        return i, arr, target_vec

    n = len(records)
    imgs_u8 = np.empty((n, 3, size, size), dtype=np.uint8)
    targets = np.empty((n, records[0][1].shape[0]), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=io_threads) as pool:
        for i, arr, tvec in pool.map(_read_one, enumerate(records)):
            imgs_u8[i] = arr
            targets[i] = tvec

    dt = time.perf_counter() - t0
    print(f"  [RAM Preload] Cached {n} X-Ray scans ({size}x{size}) from Drive into RAM in {dt:.1f}s")
    return torch.from_numpy(imgs_u8), torch.from_numpy(targets)


def _normalize_and_gpu_augment(
    xb_u8: torch.Tensor,
    device: torch.device,
    augment: bool,
) -> torch.Tensor:
    """Fast vectorized normalization + GPU batch rotation/flip/exposure augmentation."""
    x = xb_u8.to(device=device, dtype=torch.float32).div_(255.0)
    if augment:
        k90 = int(torch.randint(0, 4, (1,)).item())
        if k90:
            x = torch.rot90(x, k=k90, dims=(2, 3))
        bsz = x.shape[0]
        hflip = torch.rand((bsz, 1, 1, 1), device=device) < 0.5
        vflip = torch.rand((bsz, 1, 1, 1), device=device) < 0.5
        x = torch.where(hflip, torch.flip(x, dims=(3,)), x)
        x = torch.where(vflip, torch.flip(x, dims=(2,)), x)
        gain = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.92, 1.08)
        bias = torch.empty((bsz, 1, 1, 1), device=device).uniform_(-0.04, 0.04)
        x = (x * gain + bias).clamp_(0.0, 1.0)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _read_xray_split_rows(
    clean_root: Path, splits: tuple[str, ...]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ds_name in ("wire_xray_v1", "wire_xray_2_v4"):
        for sp in splits:
            sp_dir = clean_root / ds_name / sp
            csv_p = sp_dir / "_classes.csv"
            if not csv_p.exists():
                continue
            df = pd.read_csv(csv_p)
            df.columns = [c.strip() for c in df.columns]
            for _, r in df.iterrows():
                fname = str(r["filename"]).strip()
                if fname.startswith("."):
                    continue
                img_p = sp_dir / fname
                if not img_p.exists():
                    continue
                vec = np.zeros((len(XRAY_DEFECT_CLASSES),), dtype=np.float32)
                active_defects: list[str] = []
                for col in df.columns:
                    if col == "filename":
                        continue
                    val = int(r[col]) if pd.notna(r[col]) else 0
                    if val <= 0:
                        continue
                    canon = canonicalize_defect_name(col)
                    if canon in NON_DEFECT_CLASSES:
                        continue
                    if canon in XRAY_DEFECT_CLASSES:
                        vec[XRAY_DEFECT_CLASSES.index(canon)] = 1.0
                        active_defects.append(canon)
                rows.append(
                    {
                        "dataset": ds_name,
                        "image_path": img_p,
                        "target_vec": vec,
                        "gt_verdict": "NG" if active_defects else "OK",
                        "gt_class": active_defects[0] if active_defects else "good",
                    }
                )
    return rows


def prepare_clean_xray_splits(
    clean_root: Path,
) -> tuple[
    list[tuple[Path, np.ndarray]],
    list[tuple[Path, np.ndarray]],
    list[Path],
    list[dict[str, Any]],
]:
    train_rows = _read_xray_split_rows(clean_root, ("train",))
    valid_rows = _read_xray_split_rows(clean_root, ("valid",))
    test_rows = _read_xray_split_rows(clean_root, ("test",))

    train_pairs = [(r["image_path"], r["target_vec"]) for r in train_rows]
    valid_pairs = [(r["image_path"], r["target_vec"]) for r in valid_rows]
    good_train = [r["image_path"] for r in train_rows if r["gt_verdict"] == "OK"][:28]

    eval_manifest: list[dict[str, Any]] = []
    for idx, r in enumerate(test_rows):
        gt_v = r["gt_verdict"]
        gt_c = r["gt_class"]
        if gt_v == "OK":
            bonder_id, regime = "BONDER-01", "nominal"
        elif gt_c in ("lifted_stitch", "broken_ball_neck", "ball_short_metal"):
            bonder_id, regime = "BONDER-02", "capillary_wear_usg_drop"
        else:
            bonder_id, regime = "BONDER-03", "stage_thermal_airflow_drift"

        eval_manifest.append(
            {
                "unit_id": f"XRAY-U{idx + 1:04d}",
                "strip_id": f"XRAY-STRIP-{(idx // 12) + 1:02d}",
                "bonder_id": bonder_id,
                "regime": regime,
                "perturbation_tag": "clean_real_xray",
                "image_path": str(r["image_path"]),
                "image_name": r["image_path"].name,
                "ground_truth_verdict": gt_v,
                "ground_truth_class": gt_c,
            }
        )
    return train_pairs, valid_pairs, good_train, eval_manifest


@torch.no_grad()
def _predict_xray_probs_from_ram(
    det: PyTorchMultiLabelCamDetector,
    val_imgs_u8: torch.Tensor,
    val_targets: torch.Tensor,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    assert det.backbone is not None and det.head is not None
    det.backbone.eval()
    det.head.eval()
    use_amp = det.device.type == "cuda"
    all_p = []
    for start in range(0, len(val_imgs_u8), batch_size):
        xb = _normalize_and_gpu_augment(
            val_imgs_u8[start : start + batch_size], det.device, augment=False
        )
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = torch.sigmoid(det.head(det.backbone(xb))).float().cpu().numpy()
        all_p.append(probs)
    return np.concatenate(all_p, axis=0), val_targets.numpy()


def _calibrate_per_class_thresholds(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    classes: tuple[str, ...],
) -> tuple[dict[str, float], float]:
    """Calibrate per-class thresholds on independent `valid` split to maximize chip-level NG/OK F1."""
    base_thrs = np.full((len(classes),), 0.48, dtype=np.float32)
    grid = np.linspace(0.28, 0.72, 23)
    for c_i in range(len(classes)):
        y_c = val_targets[:, c_i] > 0.5
        if y_c.sum() < 2:
            continue
        best_t, best_f = 0.48, -1.0
        for t in grid:
            p_c = val_probs[:, c_i] >= t
            tp = float((y_c & p_c).sum())
            fp = float((~y_c & p_c).sum())
            fn = float((y_c & ~p_c).sum())
            # Slight recall emphasis (F_1.1) so subtle broken wires are not missed
            beta2 = 1.21
            f_b = (1 + beta2) * tp / max((1 + beta2) * tp + beta2 * fn + fp, 1e-8)
            if f_b > best_f:
                best_f = f_b
                best_t = float(t)
        base_thrs[c_i] = best_t

    # Fine-tune global scale multiplier on chip-level binary NG vs OK F1 across valid set
    val_gt_ng = val_targets.sum(axis=1) > 0.5
    best_mult, best_chip_f1 = 1.0, -1.0
    for mult in np.linspace(0.78, 1.22, 23):
        cand_thrs = np.clip(base_thrs * mult, 0.22, 0.82)
        pred_ng = (val_probs >= cand_thrs[None, :]).any(axis=1)
        tp = float((val_gt_ng & pred_ng).sum())
        fp = float((~val_gt_ng & pred_ng).sum())
        fn = float((val_gt_ng & ~pred_ng).sum())
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-8)
        if f1 > best_chip_f1:
            best_chip_f1 = f1
            best_mult = float(mult)

    final_thrs = np.clip(base_thrs * best_mult, 0.22, 0.82)
    return (
        {cls_name: round(float(final_thrs[i]), 3) for i, cls_name in enumerate(classes)},
        round(float(best_chip_f1), 4),
    )


def ensure_trained_xray_cam_detector(
    train_pairs: list[tuple[Path, np.ndarray]],
    valid_pairs: list[tuple[Path, np.ndarray]],
    models_dir: Path,
    epochs: int = 30,
    imgsz: int = 576,
    retrain: bool = False,
) -> PyTorchMultiLabelCamDetector:
    dev = select_torch_device()
    if dev.type == "cpu":
        print(
            "  [WARNING] Running on CPU (not T4 GPU)! Auto-adjusting X-Ray training to imgsz=448, epochs=14. "
            "For 20x faster runs, set Colab Runtime -> Change runtime type -> T4 GPU."
        )
        imgsz = min(imgsz, 448)
        epochs = min(epochs, 14)

    target_pt = models_dir / f"clean_xray_multilabel_cam_{imgsz}_v2.pt"
    pretrained_dir = models_dir / "pretrained"
    if not target_pt.exists() or retrain:
        import copy

        print(
            f"[CleanXRay] Training full-backbone PyTorch ResNet18 Multi-Label + CAM "
            f"(device={dev}, {imgsz}px, GPU aug + FP16, {len(train_pairs)} train / {len(valid_pairs)} valid, {epochs} epochs)..."
        )
        det = PyTorchMultiLabelCamDetector(
            defect_classes=XRAY_DEFECT_CLASSES,
            pretrained_backbone=True,
            pretrained_dir=pretrained_dir,
            input_size=imgsz,
        )
        assert det.backbone is not None and det.head is not None
        train_u8, train_y = _preload_xray_tensors_to_ram(train_pairs, size=imgsz)
        val_u8, val_y = _preload_xray_tensors_to_ram(valid_pairs, size=imgsz)

        pos_counts = train_y.numpy().sum(axis=0)
        neg_counts = len(train_pairs) - pos_counts
        pos_weight = torch.tensor(
            np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 3.8),
            dtype=torch.float32,
            device=det.device,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            [
                {"params": det.backbone.parameters(), "lr": 1.8e-4},
                {"params": det.head.parameters(), "lr": 6.0e-4},
            ],
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        use_amp = det.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        batch_size = 32 if use_amp else 16

        best_val_f1 = -1.0
        best_bb_state = copy.deepcopy(det.backbone.state_dict())
        best_hd_state = copy.deepcopy(det.head.state_dict())
        best_thrs: dict[str, float] = {c: 0.48 for c in XRAY_DEFECT_CLASSES}

        t_train0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            det.backbone.train()
            det.head.train()
            total_loss = 0.0
            perm = torch.randperm(len(train_u8))
            for start in range(0, len(train_u8), batch_size):
                idx = perm[start : start + batch_size]
                xb = _normalize_and_gpu_augment(train_u8[idx], det.device, augment=True)
                yb = train_y[idx].to(det.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = det.head(det.backbone(xb))
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item()) * len(idx)
            scheduler.step()

            if ep >= 6 and (ep % 2 == 0 or ep == epochs):
                vp, vy = _predict_xray_probs_from_ram(det, val_u8, val_y)
                thrs_ep, val_f1 = _calibrate_per_class_thresholds(
                    vp, vy, XRAY_DEFECT_CLASSES
                )
                if val_f1 >= best_val_f1:
                    best_val_f1 = val_f1
                    best_bb_state = copy.deepcopy(det.backbone.state_dict())
                    best_hd_state = copy.deepcopy(det.head.state_dict())
                    best_thrs = thrs_ep
                if ep in (6, 14, 22, epochs):
                    elapsed = time.perf_counter() - t_train0
                    print(
                        f"  [Epoch {ep:02d}/{epochs:02d} | {elapsed:.1f}s] Loss: {total_loss / len(train_u8):.4f} "
                        f"| Valid Calibrated F1: {val_f1:.2%} (Best: {best_val_f1:.2%})"
                    )

        det.backbone.load_state_dict(best_bb_state)
        det.head.load_state_dict(best_hd_state)
        det.class_thresholds = best_thrs
        det.backbone.eval()
        det.head.eval()
        det.save_pt(target_pt)
        print(
            f"[CleanXRay] Saved v2 X-Ray CAM detector (Valid F1={best_val_f1:.2%}) -> {target_pt}"
        )
        print(f"[CleanXRay] Calibrated thresholds: {det.class_thresholds}")
        return det

    print(f"[CleanXRay] Reusing persisted v2 X-Ray Multi-Label CAM detector -> {target_pt}")
    return PyTorchMultiLabelCamDetector(
        checkpoint_pt=target_pt,
        pretrained_dir=pretrained_dir,
        input_size=imgsz,
    )


# ---------------------------------------------------------------------------
# Unified Cloud-Edge Execution Loop (Edge 512px -> Triage -> 22KB Micro-ROI VLM -> SPC)
# ---------------------------------------------------------------------------


def execute_clean_track(
    workspace: Path,
    track: str,
    retrain: bool = False,
    save_debug_visuals: bool = True,
    workers: int = 3,
) -> None:
    datasets_root = workspace / "datasets"
    unpack_clean_roboflow_bundle_if_needed(datasets_root)
    clean_root = datasets_root / "roboflow_clean"
    if clean_root.exists():
        # Strip macOS AppleDouble `._*` and `.DS_Store` metadata files so Ultralytics/PIL/UTF-8 never choke
        for pattern in ("._*", ".DS_Store"):
            for dot_path in list(clean_root.rglob(pattern)):
                if dot_path.is_dir():
                    shutil.rmtree(dot_path, ignore_errors=True)
                elif dot_path.exists():
                    dot_path.unlink(missing_ok=True)
    if not clean_root.exists():
        raise FileNotFoundError(
            f"Clean dataset folder {clean_root} missing. Ensure roboflow_clean_wirebond_bundle.tar.gz is in {datasets_root}."
        )

    models_dir = workspace / "models"
    ensure_all_pretrained_weights_on_drive(models_dir, include_ultralytics=True)

    station_type = "AOI_OPTICAL" if track == "aoi" else "AXI_XRAY"
    track_workspace = workspace / f"clean_{track}_run"
    track_workspace.mkdir(parents=True, exist_ok=True)
    reports_dir = workspace / f"reports_clean_{track}"
    reports_dir.mkdir(parents=True, exist_ok=True)

    detector: EdgeDetector
    if track == "aoi":
        yaml_p, good_refs, eval_manifest = prepare_clean_aoi_splits(clean_root)
        detector = ensure_trained_aoi_yolo(yaml_p, models_dir, retrain=retrain)
        patch_pt = models_dir / "clean_aoi_patchcore.pt"
    else:
        train_pairs, valid_pairs, good_refs, eval_manifest = prepare_clean_xray_splits(
            clean_root
        )
        detector = ensure_trained_xray_cam_detector(
            train_pairs, valid_pairs, models_dir, retrain=retrain
        )
        patch_pt = models_dir / "clean_xray_patchcore.pt"

    patchcore = TorchvisionPatchCoreChecker(
        bank_pt_path=patch_pt if (patch_pt.exists() and not retrain) else None,
        pretrained_backbone=True,
        pretrained_dir=models_dir / "pretrained",
        input_size=320,
    )
    if patchcore.bank is None:
        good_pil = [Image.open(p).convert("RGB") for p in good_refs]
        thr = patchcore.fit_good_images(good_pil, coreset_size=1200, safety_margin=1.28)
        patchcore.save_bank_pt(patch_pt)
        print(f"[PatchCore] Fitted clean {track} good memory bank ({len(good_pil)} refs, thr={thr:.4f})")

    telem_parquet = track_workspace / f"telemetry_{track}.parquet"
    telem_df = synthesize_stage1a_telemetry(eval_manifest, output_parquet=telem_parquet)

    router = SmartTriageRouter(SmartTriageConfig(low_ratio_alpha=0.58, high_ratio_beta=1.22))
    bus = DriveFileBus(track_workspace / "triage_bus")
    bus.reset()
    viz_store = DebugVisualStore(track_workspace) if save_debug_visuals else None
    viz_records: list[dict[str, Any]] = []

    print(
        f"[{track.upper()}] Running 640px v2 Edge Inference + Smart Triage on {len(eval_manifest)} held-out clean units..."
    )
    latencies: list[float] = []
    for item in eval_manifest:
        img = Image.open(item["image_path"]).convert("RGB")
        t0 = time.perf_counter()
        cands, det_mask = detector.detect_with_mask(img, candidate_floor_factor=0.52)
        anom = patchcore.check(img)
        outcome = router.route(img, cands, anom)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        if viz_store is not None:
            saved_viz = viz_store.save_unit_visuals(
                unit_id=item["unit_id"],
                triage_level=outcome.triage_level,
                raw_img=img,
                detections=outcome.active_detections,
                detector_mask=det_mask,
                anomaly=anom,
                gt_verdict=item["ground_truth_verdict"],
                gt_class=item["ground_truth_class"],
                edge_verdict=outcome.edge_verdict,
            )
            if outcome.triage_level == "UNCERTAIN":
                outcome.overlay_image = Image.open(saved_viz["annotated_mask"]).convert("RGB")
            viz_records.append(
                {
                    "unit_id": item["unit_id"],
                    "triage_level": outcome.triage_level,
                    "panel_path": str(saved_viz["panel"]),
                }
            )

        ev = InspectionEvent(
            unit_id=item["unit_id"],
            strip_id=item["strip_id"],
            timestamp="",
            station_type=station_type,  # type: ignore[arg-type]
            source_image_name=item["image_name"],
            image_width=img.width,
            image_height=img.height,
            raw_image_bytes=0,
            transmitted_image_bytes=0,
            metadata_bytes=0,
            edge_latency_ms=round(lat_ms, 2),
            edge_verdict=outcome.edge_verdict,  # type: ignore[arg-type]
            triage_level=outcome.triage_level,
            triage_reason=outcome.triage_reason,
            top_defect_class=outcome.top_defect_class,
            top_defect_score=outcome.top_defect_score,
            top_quadrant=outcome.top_quadrant,
            detection_count=len(outcome.active_detections),
            detections=outcome.active_detections,
            anomaly_score=anom.score,
            anomaly_threshold=anom.threshold,
            anomaly_flagged=anom.flagged,
            anomaly_peak_quadrant=anom.peak_quadrant,
            ground_truth_verdict=item["ground_truth_verdict"],
            ground_truth_class=item["ground_truth_class"],
            perturbation_tag=item["perturbation_tag"],
        )
        bus.publish_unit(ev, img, outcome)

    events_parquet = bus.flush_parquet()
    bw_summary = bus.summarize_bandwidth()
    (reports_dir / "triage_bandwidth_summary.json").write_text(
        json.dumps(bw_summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if viz_store is not None and viz_records:
        viz_store.render_edge_summary_grid(
            viz_records, reports_dir / "edge_intermediate_masks_grid.png"
        )

    print(
        f"[{track.upper()}] Edge Avg Latency: {sum(latencies)/max(len(latencies),1):.1f} ms | "
        f"OK={bw_summary.ok_count}, NG_CONFIDENT={bw_summary.ng_confident_count}, "
        f"UNCERTAIN={bw_summary.uncertain_count} | Bandwidth Saved={bw_summary.bandwidth_saved_ratio:.2%}"
    )

    # Cloud VLM Review using production 22KB `micro_roi` [Global + 1:1 Crop] view!
    provider = create_vlm_provider_from_env(workspace=workspace)
    reviewer = WireBondVLMReviewer(
        provider=provider,
        cache_path=workspace / "vlm_cache" / f"reviews_clean_{track}.jsonl",
    )
    merged = bus.load_events_df().merge(telem_df, on="unit_id", suffixes=("", "_telem"))
    unc_df = merged[merged["triage_level"] == "UNCERTAIN"]
    print(
        f"[{track.upper()}] Cloud VLM ({provider.provider_name}, mode=micro_roi ~22KB) "
        f"reviewing {len(unc_df)} UNCERTAIN units..."
    )

    tasks = []
    for _, row in unc_df.iterrows():
        uid = str(row["unit_id"])
        ipath = row["uncertain_raw_path"] or row["uncertain_overlay_path"]
        if not ipath or not Path(ipath).exists():
            continue
        dets = json.loads(row["detections_json"]) if row.get("detections_json") else []
        top_box = dets[0]["box"] if dets else None
        q_xy = {"NW": (0.25, 0.25), "NE": (0.75, 0.25), "SW": (0.25, 0.75), "SE": (0.75, 0.75)}.get(
            str(row.get("anomaly_peak_quadrant", "CENTER")), (0.5, 0.5)
        )
        ctx = {
            "unit_id": uid,
            "station_type": station_type,
            "bonder_id": row["bonder_id"],
            "vlm_upload_mode": "micro_roi",
            "focus_box": top_box,
            "focus_norm_xy": q_xy,
            "triage_reason": row["triage_reason"],
            "top_defect_class": row["top_defect_class"],
            "top_defect_score": float(row["top_defect_score"]),
            "anomaly_score": float(row["anomaly_score"]),
            "anomaly_threshold": float(row["anomaly_threshold"]),
            "capillary_touch_count": int(row["capillary_touch_count"]),
            "usg_power_mw": float(row["usg_power_mw"]),
            "stage_temp_c": float(row["stage_temp_c"]),
        }
        tasks.append((uid, str(ipath), ctx, row))

    reviews: dict[str, VLMReviewResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fmap = {
            pool.submit(reviewer.review_uncertain_unit, uid, ip, ctx): (uid, row)
            for (uid, ip, ctx, row) in tasks
        }
        for idx_done, fut in enumerate(as_completed(fmap), 1):
            uid, row = fmap[fut]
            res = fut.result()
            reviews[uid] = res
            print(
                f"  [{idx_done:02d}/{len(tasks):02d}] {uid}: GT={row['ground_truth_verdict']}({row['ground_truth_class']}) "
                f"| Edge={row['edge_verdict']} => VLM={res.final_verdict}({res.refined_defect_class})"
            )

    bus.apply_vlm_reviews(reviews)
    if viz_store is not None and reviews:
        grid_items = [
            {
                "unit_id": uid,
                "image_path": str(row["uncertain_overlay_path"] or row["uncertain_raw_path"]),
                "edge_verdict": str(row["edge_verdict"]),
                "vlm_verdict": reviews[uid].final_verdict,
                "refined_class": reviews[uid].refined_defect_class,
                "false_alarm_type": reviews[uid].false_alarm_type,
                "gt_verdict": str(row["ground_truth_verdict"]),
                "gt_class": str(row["ground_truth_class"]),
            }
            for (uid, _, _, row) in tasks
            if uid in reviews
        ]
        viz_store.render_vlm_review_grid(grid_items, reports_dir / "vlm_reviewed_masks_grid.png")

    engine = WireBondAnalyticsEngine(events_parquet, telem_parquet)
    gain = engine.evaluate_collaborative_gain()
    print(f"\n[{track.upper()}] === Accuracy Gain (Held-out Clean Test Set) ===")
    print(json.dumps(gain, indent=2, ensure_ascii=False))
    engine.generate_visual_reports(reports_dir)
    briefing = engine.generate_diagnostic_briefing(bw_summary.to_dict(), reports_dir)
    print(f"[{track.upper()}] All reports & mask grids saved to -> {reports_dir} ({briefing.name})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run production-realistic Clean AOI (471 imgs) & Clean X-Ray (842 imgs) benchmarks."
    )
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument(
        "--track",
        choices=["aoi", "xray", "both"],
        default="both",
        help="Run clean Optical AOI (`aoi`), clean 842 X-Ray (`xray`), or `both` sequentially.",
    )
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--no-debug-visuals", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    tracks = ["aoi", "xray"] if args.track == "both" else [args.track]
    for tr in tracks:
        execute_clean_track(
            workspace=args.workspace,
            track=tr,
            retrain=args.retrain,
            save_debug_visuals=not args.no_debug_visuals,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()

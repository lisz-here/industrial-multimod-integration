#!/usr/bin/env python3
"""Step 01: Ensure persisted Optical AOI dataset, telemetry, and PyTorch (.pt) banks in Google Drive."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from ind_multimod.data import (
    ROBOFLOW_WIREBOND_DATASETS,
    build_stage1a_validation_strip,
    download_roboflow_wirebond_dataset,
    ensure_optical_aoi_samples,
    load_cached_support_samples,
    synthesize_stage1a_telemetry,
    unpack_drive_dataset_bundle_if_needed,
)
from ind_multimod.edge import (
    PyTorchFewShotPrototypeDetector,
    TorchvisionPatchCoreChecker,
    ensure_all_pretrained_weights_on_drive,
)


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def run_step01(
    workspace: Path,
    total_units: int = 72,
    pretrained_backbone: bool = True,
    roboflow_dataset: str | None = None,
    force_rebuild: bool = False,
) -> None:
    print(f"[Step 01] Workspace: {workspace.resolve()}")
    datasets_root = workspace / "datasets"
    ds_dir = datasets_root / "stage1a_aoi"
    models_dir = workspace / "models"
    datasets_root.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Optional: pull & persist Roboflow Optical AOI (1A) or X-Ray (1B) dataset onto Drive
    if roboflow_dataset:
        rf_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not rf_key and not (datasets_root / roboflow_dataset / "data.yaml").exists():
            raise RuntimeError(
                f"--roboflow-dataset={roboflow_dataset} requires ROBOFLOW_API_KEY env var on first download."
            )
        rf_dest = download_roboflow_wirebond_dataset(
            roboflow_dataset,
            api_key=rf_key,
            target_dir=datasets_root,
            force=force_rebuild,
        )
        print(f"[Step 01] Roboflow dataset ready on Drive -> {rf_dest}")

    manifest_path = ds_dir / "stage1a_strip_manifest.json"
    telemetry_path = datasets_root / "telemetry_stage1a.parquet"

    if not force_rebuild and unpack_drive_dataset_bundle_if_needed(datasets_root):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_samples = load_cached_support_samples(ds_dir) or ensure_optical_aoi_samples(ds_dir)
        good_ref_paths = sorted((ds_dir / "fewshot_good_refs").glob("*.png"))
        print(
            f"[Step 01] Reusing persisted Drive dataset ({len(manifest)} strip units, zero external download)."
        )
    else:
        print("[Step 01] Pulling Optical AOI wire-bond reference & variant micrographs to Drive...")
        base_samples = ensure_optical_aoi_samples(ds_dir)
        print(f"[Step 01] Persisted {len(base_samples)} reference/variant images on Drive.")
        manifest, good_ref_paths = build_stage1a_validation_strip(
            base_samples=base_samples,
            output_dir=ds_dir,
            total_units=total_units,
        )

    if force_rebuild or not telemetry_path.exists():
        telem_df = synthesize_stage1a_telemetry(manifest, output_parquet=telemetry_path)
        print(f"[Step 01] Persisted Wire Bonder telemetry ({len(telem_df)} rows) -> {telemetry_path}")
    else:
        print(f"[Step 01] Reusing persisted telemetry table -> {telemetry_path}")

    pretrained_dir = models_dir / "pretrained"
    if pretrained_backbone:
        cached = ensure_all_pretrained_weights_on_drive(
            models_dir, include_ultralytics=True
        )
        print(
            f"[Step 01] Pretrained weights ready in Drive: {[p.name for p in cached.values()]}"
        )

    bank_pt = models_dir / "patchcore_good_bank.pt"
    proto_pt = models_dir / "fewshot_prototype_detector.pt"
    good_imgs = [Image.open(p).convert("RGB") for p in good_ref_paths]

    if force_rebuild or not bank_pt.exists():
        print("[Step 01] Fitting pure-PyTorch ResNet18 PatchCore few-shot memory bank (.pt)...")
        patchcore = TorchvisionPatchCoreChecker(
            pretrained_backbone=pretrained_backbone,
            pretrained_dir=pretrained_dir,
        )
        anom_thr = patchcore.fit_good_images(good_imgs, coreset_size=1000, safety_margin=1.22)
        patchcore.save_bank_pt(bank_pt)
        print(f"[Step 01] Saved PatchCore memory bank -> {bank_pt} (thr={anom_thr:.4f})")
    else:
        print(f"[Step 01] Reusing persisted PatchCore memory bank -> {bank_pt}")

    if force_rebuild or not proto_pt.exists():
        print("[Step 01] Fitting pure-PyTorch ResNet18 Few-shot Prototype Detector (.pt)...")
        defect_examples: dict[str, list[Image.Image]] = {}
        for item in base_samples:
            if item.get("split") == "variant":
                continue
            cls_name = item["ground_truth_class"]
            if cls_name != "good":
                defect_examples.setdefault(cls_name, []).append(
                    Image.open(item["image_path"]).convert("RGB")
                )
        proto_det = PyTorchFewShotPrototypeDetector(
            pretrained_backbone=pretrained_backbone,
            pretrained_dir=pretrained_dir,
        )
        proto_det.fit_support_set(good_images=good_imgs, defect_examples=defect_examples)
        proto_det.save_pt(proto_pt)
        print(f"[Step 01] Saved PyTorch Few-shot detector -> {proto_pt}")
    else:
        print(f"[Step 01] Reusing persisted Few-shot detector -> {proto_pt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Wire Bonding AOI data & PyTorch banks.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument("--units", type=int, default=72)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--roboflow-dataset",
        choices=list(ROBOFLOW_WIREBOND_DATASETS.keys()),
        default=None,
    )
    args = parser.parse_args()
    run_step01(
        workspace=args.workspace,
        total_units=args.units,
        pretrained_backbone=not args.no_pretrained,
        roboflow_dataset=args.roboflow_dataset,
        force_rebuild=args.force_rebuild,
    )


if __name__ == "__main__":
    main()

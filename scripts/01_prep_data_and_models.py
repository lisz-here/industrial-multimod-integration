#!/usr/bin/env python3
"""Step 01: Prepare Optical AOI wire-bond dataset, equipment telemetry, and pure-PyTorch (.pt) support banks."""

from __future__ import annotations

import argparse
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
    synthesize_stage1a_telemetry,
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
) -> None:
    print(f"[Step 01] Workspace: {workspace.resolve()}")
    ds_dir = workspace / "datasets" / "stage1a_aoi"
    models_dir = workspace / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Optional: pull full Roboflow Optical AOI (1A) or X-Ray (1B) dataset if requested
    if roboflow_dataset:
        rf_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not rf_key:
            raise RuntimeError(
                f"--roboflow-dataset={roboflow_dataset} requires ROBOFLOW_API_KEY env var."
            )
        rf_dest = download_roboflow_wirebond_dataset(
            roboflow_dataset, api_key=rf_key, target_dir=workspace / "datasets"
        )
        print(f"[Step 01] Downloaded Roboflow dataset '{roboflow_dataset}' -> {rf_dest}")

    print("[Step 01] Pulling real Optical AOI wire-bond reference micrographs...")
    base_samples = ensure_optical_aoi_samples(ds_dir)
    print(f"[Step 01] Loaded {len(base_samples)} reference classes.")

    print(f"[Step 01] Building {total_units}-unit Wire Bonder production validation strip...")
    manifest, good_ref_paths = build_stage1a_validation_strip(
        base_samples=base_samples,
        output_dir=ds_dir,
        total_units=total_units,
    )

    telemetry_path = workspace / "datasets" / "telemetry_stage1a.parquet"
    telem_df = synthesize_stage1a_telemetry(manifest, output_parquet=telemetry_path)
    print(
        f"[Step 01] Generated Wire Bonder telemetry table ({len(telem_df)} rows) -> {telemetry_path}"
    )

    pretrained_dir = models_dir / "pretrained"
    if pretrained_backbone:
        cached = ensure_all_pretrained_weights_on_drive(
            models_dir, include_ultralytics=True
        )
        print(
            f"[Step 01] Pretrained weights persisted in Drive: {[p.name for p in cached.values()]}"
        )

    good_imgs = [Image.open(p).convert("RGB") for p in good_ref_paths]

    print("[Step 01] Fitting pure-PyTorch ResNet18 PatchCore few-shot memory bank (.pt)...")
    patchcore = TorchvisionPatchCoreChecker(
        pretrained_backbone=pretrained_backbone,
        pretrained_dir=pretrained_dir,
    )
    anom_thr = patchcore.fit_good_images(good_imgs, coreset_size=1000, safety_margin=1.22)
    bank_pt = patchcore.save_bank_pt(models_dir / "patchcore_good_bank.pt")
    print(f"[Step 01] Saved PatchCore memory bank -> {bank_pt} (calibrated thr={anom_thr:.4f})")

    print("[Step 01] Fitting pure-PyTorch ResNet18 Few-shot Prototype Detector (.pt)...")
    defect_examples: dict[str, list[Image.Image]] = {}
    for item in base_samples:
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
    proto_pt = proto_det.save_pt(models_dir / "fewshot_prototype_detector.pt")
    print(f"[Step 01] Saved PyTorch Few-shot detector -> {proto_pt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Wire Bonding AOI data & PyTorch banks.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument("--units", type=int, default=72)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet weight download (used for offline unit smoke tests).",
    )
    parser.add_argument(
        "--roboflow-dataset",
        choices=list(ROBOFLOW_WIREBOND_DATASETS.keys()),
        default=None,
        help="Optional Roboflow dataset key (e.g. ntust_aoi or wire_xray_v1).",
    )
    args = parser.parse_args()
    run_step01(
        workspace=args.workspace,
        total_units=args.units,
        pretrained_backbone=not args.no_pretrained,
        roboflow_dataset=args.roboflow_dataset,
    )


if __name__ == "__main__":
    main()

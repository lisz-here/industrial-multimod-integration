#!/usr/bin/env python3
"""Train a production-sized lightweight PyTorch YOLO11n (512px) baseline on clean Drive datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ind_multimod.edge.detector import resolve_yolo_weight_path, select_torch_device


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a compact 512px YOLO11n (.pt) baseline on clean AOI or X-Ray data."
    )
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument(
        "--dataset",
        default="wire_xray_v1",
        help="Dataset folder under `<workspace>/datasets/roboflow_clean/` (e.g. ntust_aoi or wire_xray_v1).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    from ultralytics import YOLO

    data_yaml = args.workspace / "datasets" / "roboflow_clean" / args.dataset / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Clean dataset YAML not found at {data_yaml}. Run scripts/00_pull_clean_datasets.py first."
        )

    models_dir = args.workspace / "models"
    pretrained_pt = resolve_yolo_weight_path("yolo11n.pt", models_dir / "pretrained")
    device = str(select_torch_device())

    print(
        f"[TrainBaseline] Training compact YOLO11n (imgsz={args.imgsz}, epochs={args.epochs}) "
        f"on {data_yaml} (device={device})..."
    )
    model = YOLO(str(pretrained_pt))
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(args.workspace / "runs"),
        name=f"{args.dataset}_yolo11n_{args.imgsz}",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    persisted_pt = models_dir / f"{args.dataset}_yolo11n_{args.imgsz}.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, persisted_pt)
        print(f"[TrainBaseline] Persisted trained edge baseline -> {persisted_pt}")


if __name__ == "__main__":
    main()

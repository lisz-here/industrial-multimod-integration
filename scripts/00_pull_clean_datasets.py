#!/usr/bin/env python3
"""Step 00: Pull and persist clean unannotated Optical AOI (1A) & X-Ray (1B) datasets to Google Drive."""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ind_multimod.data import (
    ROBOFLOW_WIREBOND_DATASETS,
    download_roboflow_wirebond_dataset,
    unpack_clean_roboflow_bundle_if_needed,
)
from ind_multimod.vlm.reviewer import _load_env_file_if_exists


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def resolve_roboflow_key(workspace: Path) -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if key:
        return key
    for candidate in (workspace / "vlm_config.env", workspace / ".env"):
        env_map = _load_env_file_if_exists(candidate)
        if env_map.get("ROBOFLOW_API_KEY"):
            return env_map["ROBOFLOW_API_KEY"].strip()
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and persist clean Optical AOI & X-Ray Wire Bonding datasets on Drive."
    )
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument(
        "--suite",
        choices=["aoi", "xray", "all"],
        default="all",
        help="Which clean dataset suite to persist into Drive `datasets/roboflow_clean/`.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    api_key = resolve_roboflow_key(args.workspace)
    if not args.force:
        unpack_clean_roboflow_bundle_if_needed(args.workspace / "datasets")
    clean_root = args.workspace / "datasets" / "roboflow_clean"
    clean_root.mkdir(parents=True, exist_ok=True)

    targets: list[str] = []
    if args.suite in ("aoi", "all"):
        targets.extend(["ntust_aoi", "whu_mems_aoi"])
    if args.suite in ("xray", "all"):
        targets.extend(["wire_xray_v1", "wire_xray_2_v4"])

    for ds_key in targets:
        expected_yaml = clean_root / ds_key / "data.yaml"
        if expected_yaml.exists() and not args.force:
            print(f"[Step 00] Already persisted on Drive: {expected_yaml.parent}")
            continue
        if not api_key:
            raise RuntimeError(
                "Missing ROBOFLOW_API_KEY. Set ROBOFLOW_API_KEY in environment or "
                f"add `ROBOFLOW_API_KEY=...` to {args.workspace / 'vlm_config.env'}."
            )
        spec = ROBOFLOW_WIREBOND_DATASETS[ds_key]
        print(
            f"[Step 00] Pulling clean dataset '{ds_key}' ({spec['stage']}, ~{spec['images']} imgs) -> Drive..."
        )
        dest = download_roboflow_wirebond_dataset(
            dataset_key=ds_key,
            api_key=api_key,
            target_dir=clean_root,
            export_format="yolov8",
            force=args.force,
        )
        img_count = sum(1 for _ in dest.rglob("*.jpg")) + sum(1 for _ in dest.rglob("*.png"))
        print(f"[Step 00] Persisted '{ds_key}' ({img_count} image files) -> {dest}")


if __name__ == "__main__":
    main()

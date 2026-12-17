#!/usr/bin/env python3
"""One-click runner executing the complete Phase 1A Wire Bonding pipeline (Steps 01 -> 04)."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def _load_script_module(script_name: str):
    script_path = Path(__file__).resolve().parent / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    s01 = _load_script_module("01_prep_data_and_models.py")
    s02 = _load_script_module("02_run_edge_triage.py")
    s03 = _load_script_module("03_run_vlm_review.py")
    s04 = _load_script_module("04_run_spc_analytics.py")

    parser = argparse.ArgumentParser(
        description="Run full Phase 1A Semiconductor Wire Bonding validation pipeline."
    )
    parser.add_argument("--workspace", type=Path, default=s01.default_workspace())
    parser.add_argument("--units", type=int, default=72)
    parser.add_argument(
        "--detector",
        choices=["fewshot", "yolo-world", "yolo"],
        default="fewshot",
    )
    parser.add_argument("--yolo-weights", type=str, default="")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    pretrained = not args.no_pretrained
    s01.run_step01(
        workspace=args.workspace,
        total_units=args.units,
        pretrained_backbone=pretrained,
    )
    s02.run_step02(
        workspace=args.workspace,
        detector_mode=args.detector,
        yolo_weights=args.yolo_weights,
        pretrained_backbone=pretrained,
    )
    s03.run_step03(workspace=args.workspace)
    s04.run_step04(workspace=args.workspace)


if __name__ == "__main__":
    main()

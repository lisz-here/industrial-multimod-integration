#!/usr/bin/env python3
"""Step 02: Run pure-PyTorch edge inference + PatchCore anomaly check + 3-tier Smart Triage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from ind_multimod.bus import DriveFileBus
from ind_multimod.data import resolve_manifest_image_path
from ind_multimod.edge import (
    DebugVisualStore,
    EdgeDetector,
    PyTorchFewShotPrototypeDetector,
    PyTorchYoloDetector,
    PyTorchYoloWorldDetector,
    SmartTriageConfig,
    SmartTriageRouter,
    TorchvisionPatchCoreChecker,
)
from ind_multimod.schemas import InspectionEvent


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def build_detector(
    mode: str,
    models_dir: Path,
    yolo_weights: str,
    pretrained_backbone: bool = True,
) -> EdgeDetector:
    pretrained_dir = models_dir / "pretrained"
    if mode == "fewshot":
        ckpt = models_dir / "fewshot_prototype_detector.pt"
        return PyTorchFewShotPrototypeDetector(
            checkpoint_pt=ckpt,
            pretrained_backbone=pretrained_backbone,
            pretrained_dir=pretrained_dir,
        )
    if mode == "yolo-world":
        return PyTorchYoloWorldDetector(
            weights_pt=yolo_weights or "yolov8s-worldv2.pt",
            pretrained_dir=pretrained_dir,
        )
    if mode == "yolo":
        return PyTorchYoloDetector(
            weights_pt=yolo_weights or "yolo11n.pt",
            pretrained_dir=pretrained_dir,
        )
    raise ValueError(f"Unsupported detector mode: {mode}")


def run_step02(
    workspace: Path,
    detector_mode: str = "fewshot",
    yolo_weights: str = "",
    alpha: float = 0.65,
    beta: float = 1.15,
    pretrained_backbone: bool = True,
    save_debug_visuals: bool = True,
) -> None:
    manifest_path = workspace / "datasets" / "stage1a_aoi" / "stage1a_strip_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Strip manifest missing at {manifest_path}. Run scripts/01_prep_data_and_models.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_dir = workspace / "models"

    detector = build_detector(
        mode=detector_mode,
        models_dir=models_dir,
        yolo_weights=yolo_weights,
        pretrained_backbone=pretrained_backbone,
    )
    patchcore = TorchvisionPatchCoreChecker(
        bank_pt_path=models_dir / "patchcore_good_bank.pt",
        pretrained_backbone=pretrained_backbone,
        pretrained_dir=models_dir / "pretrained",
    )
    router = SmartTriageRouter(
        SmartTriageConfig(low_ratio_alpha=alpha, high_ratio_beta=beta)
    )
    bus = DriveFileBus(workspace / "triage_bus")
    bus.reset()
    viz_store = DebugVisualStore(workspace) if save_debug_visuals else None
    viz_records: list[dict] = []

    print(
        f"[Step 02] Running PyTorch Edge Simulation ({detector.name} + PatchCore) on {len(manifest)} units..."
    )
    latencies: list[float] = []

    ds_dir = workspace / "datasets" / "stage1a_aoi"
    for item in manifest:
        img_path = resolve_manifest_image_path(ds_dir, item)
        img = Image.open(img_path).convert("RGB")
        t0 = time.perf_counter()
        candidates, det_mask = detector.detect_with_mask(
            img, candidate_floor_factor=min(0.55, alpha)
        )
        anom = patchcore.check(img)
        outcome = router.route(img, candidates, anom)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)

        if viz_store is not None:
            saved_viz = viz_store.save_unit_visuals(
                unit_id=item["unit_id"],
                triage_level=outcome.triage_level,
                raw_img=img,
                detections=outcome.active_detections,
                detector_mask=det_mask,
                anomaly=anom,
                gt_verdict=item.get("ground_truth_verdict"),
                gt_class=item.get("ground_truth_class"),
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

        w, h = img.size
        ev = InspectionEvent(
            unit_id=item["unit_id"],
            strip_id=item["strip_id"],
            timestamp="",
            station_type="AOI_OPTICAL",
            source_image_name=item["image_name"],
            image_width=w,
            image_height=h,
            raw_image_bytes=0,
            transmitted_image_bytes=0,
            metadata_bytes=0,
            edge_latency_ms=round(latency_ms, 2),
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
            ground_truth_verdict=item.get("ground_truth_verdict"),
            ground_truth_class=item.get("ground_truth_class"),
            perturbation_tag=item.get("perturbation_tag", "clean"),
        )
        bus.publish_unit(ev, img, outcome)

    parquet_path = bus.flush_parquet()
    summary = bus.summarize_bandwidth()
    reports_dir = workspace / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "triage_bandwidth_summary.json"
    summary_path.write_text(
        json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if viz_store is not None and viz_records:
        grid_path = viz_store.render_edge_summary_grid(
            viz_records, reports_dir / "edge_intermediate_masks_grid.png"
        )
        print(f"[Step 02] Saved per-unit Annotated+Mask visuals -> {viz_store.root}")
        print(f"[Step 02] Saved 3-panel intermediate inspection grid -> {grid_path}")

    avg_lat = sum(latencies) / max(len(latencies), 1)
    print(f"[Step 02] Persisted events Parquet -> {parquet_path}")
    print(
        f"[Step 02] Avg Latency: {avg_lat:.1f} ms/unit | "
        f"OK={summary.ok_count}, NG_CONFIDENT={summary.ng_confident_count}, UNCERTAIN={summary.uncertain_count}"
    )
    print(
        f"[Step 02] Cloud-Edge Bandwidth Saved: {summary.bandwidth_saved_ratio:.2%} "
        f"({summary.total_raw_image_bytes / 1024:.1f} KB -> {summary.total_transmitted_bytes / 1024:.1f} KB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch edge inference & smart triage.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument(
        "--detector",
        choices=["fewshot", "yolo-world", "yolo"],
        default="fewshot",
        help="Pure-PyTorch detector backend (.pt).",
    )
    parser.add_argument("--yolo-weights", type=str, default="")
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--beta", type=float, default=1.15)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--no-debug-visuals",
        action="store_true",
        help="Disable saving per-unit annotated mask & heatmap overlays to debug_visuals/.",
    )
    args = parser.parse_args()
    run_step02(
        workspace=args.workspace,
        detector_mode=args.detector,
        yolo_weights=args.yolo_weights,
        alpha=args.alpha,
        beta=args.beta,
        pretrained_backbone=not args.no_pretrained,
        save_debug_visuals=not args.no_debug_visuals,
    )


if __name__ == "__main__":
    main()

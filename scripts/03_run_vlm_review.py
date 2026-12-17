#!/usr/bin/env python3
"""Step 03: Concurrent Cloud VLM Zero-shot semantic review on UNCERTAIN edge packages."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from ind_multimod.bus import DriveFileBus
from ind_multimod.edge import DebugVisualStore
from ind_multimod.schemas import VLMReviewResult
from ind_multimod.vlm import WireBondVLMReviewer, create_vlm_provider_from_env


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def run_step03(
    workspace: Path,
    workers: int = 3,
    vlm_upload_mode: str = "micro_roi",
) -> None:
    bus = DriveFileBus(workspace / "triage_bus")
    events_df = bus.load_events_df()
    telemetry_df = pd.read_parquet(workspace / "datasets" / "telemetry_stage1a.parquet")
    merged = events_df.merge(telemetry_df, on="unit_id", suffixes=("", "_telem"))

    uncertain_df = merged[merged["triage_level"] == "UNCERTAIN"]
    provider = create_vlm_provider_from_env(workspace=workspace)
    reviewer = WireBondVLMReviewer(
        provider=provider,
        cache_path=workspace / "vlm_cache" / "reviews.jsonl",
    )

    total = len(uncertain_df)
    print(
        f"[Step 03] VLM Provider: {provider.provider_name} | "
        f"Reviewing {total} UNCERTAIN packages (workers={workers}, upload_mode={vlm_upload_mode})..."
    )

    tasks: list[tuple[str, str, dict, pd.Series]] = []
    for _, row in uncertain_df.iterrows():
        uid = str(row["unit_id"])
        img_path = row["uncertain_raw_path"] or row["uncertain_overlay_path"]
        if not img_path or not Path(img_path).exists():
            continue
        import json as _json

        dets = _json.loads(row["detections_json"]) if row.get("detections_json") else []
        top_box = dets[0]["box"] if dets else None
        q_to_xy = {
            "NW": (0.25, 0.25),
            "NE": (0.75, 0.25),
            "SW": (0.25, 0.75),
            "SE": (0.75, 0.75),
            "CENTER": (0.50, 0.50),
        }
        focus_xy = q_to_xy.get(str(row.get("anomaly_peak_quadrant", "CENTER")), (0.5, 0.5))
        context = {
            "unit_id": uid,
            "station_type": row["station_type"],
            "bonder_id": row["bonder_id"],
            "vlm_upload_mode": vlm_upload_mode,
            "focus_box": top_box,
            "focus_norm_xy": focus_xy,
            "triage_reason": row["triage_reason"],
            "top_defect_class": row["top_defect_class"],
            "top_defect_score": float(row["top_defect_score"]),
            "anomaly_score": float(row["anomaly_score"]),
            "anomaly_threshold": float(row["anomaly_threshold"]),
            "capillary_touch_count": int(row["capillary_touch_count"]),
            "usg_power_mw": float(row["usg_power_mw"]),
            "bond_force_gf": float(row["bond_force_gf"]),
            "stage_temp_c": float(row["stage_temp_c"]),
        }
        tasks.append((uid, str(img_path), context, row))

    reviews: dict[str, VLMReviewResult] = {}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fut_map = {
            pool.submit(reviewer.review_uncertain_unit, uid, ipath, ctx): (uid, row)
            for (uid, ipath, ctx, row) in tasks
        }
        for fut in as_completed(fut_map):
            uid, row = fut_map[fut]
            res = fut.result()
            reviews[uid] = res
            done_cnt += 1
            print(
                f"  [{done_cnt:02d}/{len(tasks):02d}] {uid}: Edge={row['edge_verdict']} ({row['top_defect_class']}) "
                f"=> VLM={res.final_verdict} ({res.refined_defect_class}) | "
                f"false_alarm={res.false_alarm_type} | cached={res.cached}"
            )

    bus.apply_vlm_reviews(reviews)
    print(f"[Step 03] Backfilled {len(reviews)} VLM reviews into {bus.events_parquet}")

    if reviews:
        viz_store = DebugVisualStore(workspace)
        grid_items = []
        for uid, _, _, row in tasks:
            if uid in reviews:
                rev = reviews[uid]
                grid_items.append(
                    {
                        "unit_id": uid,
                        "image_path": str(
                            row["uncertain_overlay_path"] or row["uncertain_raw_path"]
                        ),
                        "edge_verdict": str(row["edge_verdict"]),
                        "vlm_verdict": rev.final_verdict,
                        "refined_class": rev.refined_defect_class,
                        "false_alarm_type": rev.false_alarm_type,
                        "gt_verdict": str(row.get("ground_truth_verdict") or "?"),
                        "gt_class": str(row.get("ground_truth_class") or "?"),
                    }
                )
        vlm_grid = viz_store.render_vlm_review_grid(
            grid_items, workspace / "reports" / "vlm_reviewed_masks_grid.png"
        )
        print(f"[Step 03] Saved VLM reviewed mask contact sheet -> {vlm_grid}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cloud VLM review on uncertain units.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--vlm-upload-mode",
        choices=["micro_roi", "full_1024"],
        default="micro_roi",
        help="Production `micro_roi` (~22KB global+1:1 crop) vs `full_1024` full-frame JPEG.",
    )
    args = parser.parse_args()
    run_step03(
        workspace=args.workspace,
        workers=args.workers,
        vlm_upload_mode=args.vlm_upload_mode,
    )


if __name__ == "__main__":
    main()

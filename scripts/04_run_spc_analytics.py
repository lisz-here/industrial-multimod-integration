#!/usr/bin/env python3
"""Step 04: DuckDB cross-modal SPC & Root-Cause Analysis over vision verdicts + bonder telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ind_multimod.analytics import WireBondAnalyticsEngine


def default_workspace() -> Path:
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/industrial-multimod-wirebond")
    return Path("./local_workspace")


def run_step04(workspace: Path) -> None:
    events_parquet = workspace / "triage_bus" / "inspection_events.parquet"
    telemetry_parquet = workspace / "datasets" / "telemetry_stage1a.parquet"
    reports_dir = workspace / "reports"
    summary_json = reports_dir / "triage_bandwidth_summary.json"

    engine = WireBondAnalyticsEngine(
        events_parquet=events_parquet,
        telemetry_parquet=telemetry_parquet,
    )

    gain = engine.evaluate_collaborative_gain()
    if gain:
        print("\n[Step 04] === Edge-Only vs. Cloud-Edge Collaborative Accuracy ===")
        print(f"  Edge PyTorch Only : {gain['edge_only']}")
        print(f"  Cloud-Edge + VLM  : {gain['cloud_edge_collaborative']}")
        print(
            f"  F1 Gain: {gain['f1_delta']:+.2%} | "
            f"False Alarms Blocked: {gain['false_alarms_intercepted']} | "
            f"Missed/Unseen Defects Rescued: {gain['rescued_missed_defects']}"
        )

    spc_df = engine.query_bonder_spc_summary()
    print("\n[Step 04] === Wire Bonder SPC Summary ===")
    print(spc_df.to_string(index=False))

    charts = engine.generate_visual_reports(reports_dir)
    bw_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    briefing_path = engine.generate_diagnostic_briefing(bw_summary, reports_dir)

    print(f"\n[Step 04] Visual SPC Chart       -> {charts['spc_chart']}")
    print(f"[Step 04] Quadrant/Triage Chart  -> {charts['quadrant_triage_chart']}")
    print(f"[Step 04] RCA Briefing Markdown  -> {briefing_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DuckDB Wire Bonder SPC & RCA analytics.")
    parser.add_argument("--workspace", type=Path, default=default_workspace())
    args = parser.parse_args()
    run_step04(workspace=args.workspace)


if __name__ == "__main__":
    main()

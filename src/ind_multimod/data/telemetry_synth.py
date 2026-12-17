"""Synthesize realistic Wire Bonder machine telemetry aligned with inspected strip units."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..schemas import WireBonderTelemetry


def synthesize_stage1a_telemetry(
    units_manifest: list[dict[str, Any]],
    output_parquet: str | Path,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate per-unit Wire Bonder process parameters reflecting physical defect mechanisms.

    - Nominal window:
      capillary_touch_count: 8,000 ~ 32,000 (spec limit: 45,000)
      usg_power_mw: 95.0 ± 2.2 mW
      bond_force_gf: 25.0 ± 0.9 gf
      stage_temp_c: 175.0 ± 1.8 °C
      efo_current_ma: 32.0 ± 0.6 mA
    - `capillary_wear_usg_drop` (BONDER-02):
      capillary_touch_count ramps from 44,500 -> 53,000+ while usg_power_mw drops to ~77.5 mW
    - `stage_thermal_airflow_drift` (BONDER-03):
      stage_temp_c drifts up to ~196 °C with wider bond_force variance
    """
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 12, 17, 9, 0, 0, tzinfo=timezone.utc)
    records: list[dict[str, Any]] = []

    bonder_counters = {
        "BONDER-01": 14200,
        "BONDER-02": 39500,
        "BONDER-03": 21800,
    }

    for idx, item in enumerate(units_manifest):
        bonder = str(item["bonder_id"])
        regime = str(item.get("regime", "nominal"))
        ts = (base_time + timedelta(seconds=idx * 12)).isoformat()

        # Each unit has ~64 bond wires -> increment capillary touch count
        bonder_counters[bonder] += int(rng.integers(220, 340))
        cap_count = bonder_counters[bonder]

        usg = float(rng.normal(95.0, 2.0))
        force = float(rng.normal(25.0, 0.8))
        temp = float(rng.normal(175.0, 1.6))
        efo = float(rng.normal(32.0, 0.5))

        if regime == "capillary_wear_usg_drop":
            cap_count = max(cap_count, int(45500 + idx * 115))
            bonder_counters[bonder] = cap_count
            usg = float(rng.normal(77.8, 2.4))
            force = float(rng.normal(22.4, 1.1))
        elif regime == "stage_thermal_airflow_drift":
            temp = float(rng.normal(195.5, 2.8))
            force = float(rng.normal(26.8, 1.7))

        telem = WireBonderTelemetry(
            unit_id=str(item["unit_id"]),
            strip_id=str(item["strip_id"]),
            timestamp=ts,
            station_type="AOI_OPTICAL",
            lot_id="LOT-WB-202612A",
            bonder_id=bonder,
            capillary_touch_count=cap_count,
            usg_power_mw=round(usg, 2),
            bond_force_gf=round(force, 2),
            stage_temp_c=round(temp, 2),
            efo_current_ma=round(efo, 2),
            injected_regime=regime,
        )
        records.append(telem.to_dict())

    df = pd.DataFrame(records)
    out_path = Path(output_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df

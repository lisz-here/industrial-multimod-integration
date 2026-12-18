"""Cross-modal DuckDB OLAP analytics correlating wire-bond vision defects with bonder telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class WireBondAnalyticsEngine:
    """Zero-server DuckDB analytics over Drive Parquet inspection & equipment telemetry tables."""

    def __init__(
        self,
        events_parquet: str | Path,
        telemetry_parquet: str | Path,
    ) -> None:
        self.events_parquet = Path(events_parquet)
        self.telemetry_parquet = Path(telemetry_parquet)
        self.con = duckdb.connect(database=":memory:")
        self._register_views()

    def _register_views(self) -> None:
        ev_p = str(self.events_parquet).replace("'", "''")
        tm_p = str(self.telemetry_parquet).replace("'", "''")
        self.con.execute(
            f"CREATE OR REPLACE VIEW events AS SELECT * FROM read_parquet('{ev_p}')"
        )
        self.con.execute(
            f"CREATE OR REPLACE VIEW telemetry AS SELECT * FROM read_parquet('{tm_p}')"
        )
        self.con.execute(
            """
            CREATE OR REPLACE VIEW joined_units AS
            SELECT
                e.unit_id,
                e.strip_id,
                e.station_type,
                e.edge_verdict,
                e.triage_level,
                e.triage_reason,
                e.top_defect_class,
                e.top_defect_score,
                e.top_quadrant,
                e.anomaly_score,
                e.anomaly_flagged,
                e.raw_image_bytes,
                e.transmitted_image_bytes,
                e.metadata_bytes,
                e.edge_latency_ms,
                e.ground_truth_verdict,
                e.ground_truth_class,
                e.perturbation_tag,
                e.vlm_reviewed,
                COALESCE(e.final_verdict, e.edge_verdict) AS final_verdict,
                COALESCE(e.final_defect_class, e.top_defect_class) AS final_defect_class,
                e.vlm_false_alarm_type,
                e.vlm_suspected_cause,
                t.bonder_id,
                t.lot_id,
                t.capillary_touch_count,
                t.usg_power_mw,
                t.bond_force_gf,
                t.stage_temp_c,
                t.efo_current_ma,
                t.injected_regime
            FROM events e
            JOIN telemetry t USING (unit_id)
            """
        )

    def refresh(self) -> None:
        self._register_views()

    @staticmethod
    def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
        """Compute 95% Wilson score confidence interval for binomial proportion k / n."""
        if n <= 0:
            return (0.0, 0.0)
        p = k / n
        denom = 1.0 + (z * z) / n
        center = (p + (z * z) / (2.0 * n)) / denom
        half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
        return (round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4))

    @classmethod
    def _binary_metrics(cls, y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
        tp = int(((y_true == "NG") & (y_pred == "NG")).sum())
        fp = int(((y_true == "OK") & (y_pred == "NG")).sum())
        fn = int(((y_true == "NG") & (y_pred == "OK")).sum())
        tn = int(((y_true == "OK") & (y_pred == "OK")).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        p_ci = cls._wilson_ci(tp, tp + fp)
        r_ci = cls._wilson_ci(tp, tp + fn)
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "precision_ci95": list(p_ci),
            "recall": round(recall, 4),
            "recall_ci95": list(r_ci),
            "f1": round(f1, 4),
        }

    def evaluate_collaborative_gain(self) -> dict[str, Any]:
        """Compare Edge-only verdict accuracy vs Edge + Cloud VLM collaborative verdict."""
        df = self.con.execute(
            """
            SELECT unit_id, ground_truth_verdict, edge_verdict, final_verdict,
                   triage_level, vlm_false_alarm_type, final_defect_class
            FROM joined_units
            WHERE ground_truth_verdict IS NOT NULL
            """
        ).df()
        if df.empty:
            return {}
        edge_m = self._binary_metrics(df["ground_truth_verdict"], df["edge_verdict"])
        collab_m = self._binary_metrics(df["ground_truth_verdict"], df["final_verdict"])
        rescued = int(
            (
                (df["ground_truth_verdict"] == "NG")
                & (df["edge_verdict"] == "OK")
                & (df["final_verdict"] == "NG")
            ).sum()
        )
        false_alarms_blocked = int(
            (
                (df["ground_truth_verdict"] == "OK")
                & (df["edge_verdict"] == "NG")
                & (df["final_verdict"] == "OK")
            ).sum()
        )
        return {
            "evaluated_units": len(df),
            "edge_only": edge_m,
            "cloud_edge_collaborative": collab_m,
            "f1_delta": round(collab_m["f1"] - edge_m["f1"], 4),
            "rescued_missed_defects": rescued,
            "false_alarms_intercepted": false_alarms_blocked,
        }

    def query_bonder_spc_summary(self) -> pd.DataFrame:
        """Per-bonder yield, capillary wear, ultrasonic power, and temperature SPC table."""
        return self.con.execute(
            """
            SELECT
                bonder_id,
                COUNT(*) AS total_units,
                SUM(CASE WHEN final_verdict = 'NG' THEN 1 ELSE 0 END) AS ng_units,
                ROUND(100.0 * SUM(CASE WHEN final_verdict = 'OK' THEN 1 ELSE 0 END) / COUNT(*), 2) AS fpy_yield_pct,
                ROUND(AVG(capillary_touch_count), 0) AS avg_capillary_touches,
                MAX(capillary_touch_count) AS max_capillary_touches,
                ROUND(AVG(usg_power_mw), 2) AS avg_usg_power_mw,
                ROUND(AVG(stage_temp_c), 2) AS avg_stage_temp_c,
                CASE
                    WHEN MAX(capillary_touch_count) > 45000 OR AVG(usg_power_mw) < 85.0
                        THEN 'ALERT: Capillary Wear / Low USG'
                    WHEN AVG(stage_temp_c) > 185.0
                        THEN 'ALERT: Stage Thermal Drift'
                    ELSE 'IN_CONTROL'
                END AS spc_status
            FROM joined_units
            GROUP BY bonder_id
            ORDER BY bonder_id
            """
        ).df()

    def query_capillary_wear_correlation(self) -> pd.DataFrame:
        """Bucket capillary touch count to verify monotonic lift/ball defect correlation."""
        return self.con.execute(
            """
            SELECT
                CASE
                    WHEN capillary_touch_count < 30000 THEN '1_Fresh (<30k)'
                    WHEN capillary_touch_count <= 45000 THEN '2_MidLife (30k-45k)'
                    ELSE '3_OverLimit (>45k)'
                END AS capillary_life_bucket,
                COUNT(*) AS units,
                SUM(CASE WHEN final_verdict = 'NG' THEN 1 ELSE 0 END) AS ng_count,
                ROUND(100.0 * SUM(CASE WHEN final_verdict = 'NG' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ng_rate_pct,
                ROUND(AVG(usg_power_mw), 2) AS avg_usg_mw
            FROM joined_units
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

    def query_defect_pareto(self) -> pd.DataFrame:
        return self.con.execute(
            """
            SELECT
                final_defect_class AS defect_class,
                bonder_id,
                COUNT(*) AS defect_count
            FROM joined_units
            WHERE final_verdict = 'NG'
            GROUP BY 1, 2
            ORDER BY defect_count DESC
            """
        ).df()

    def query_quadrant_distribution(self) -> pd.DataFrame:
        return self.con.execute(
            """
            SELECT
                top_quadrant AS pad_quadrant,
                COUNT(*) AS ng_count
            FROM joined_units
            WHERE final_verdict = 'NG'
            GROUP BY 1
            ORDER BY ng_count DESC
            """
        ).df()

    def generate_visual_reports(self, reports_dir: str | Path) -> dict[str, Path]:
        """Render SPC & Pad Quadrant diagnostic figures directly to Drive reports folder."""
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        spc_df = self.query_bonder_spc_summary()
        wear_df = self.query_capillary_wear_correlation()
        quad_df = self.query_quadrant_distribution()
        triage_df = self.con.execute(
            """
            SELECT
                triage_level,
                COUNT(*) AS cnt,
                SUM(raw_image_bytes) / 1024.0 AS raw_kb,
                SUM(transmitted_image_bytes + metadata_bytes) / 1024.0 AS tx_kb
            FROM joined_units
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

        # Chart 1: Bonder FPY Yield & Capillary Life Bucket Defect Rate
        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
        colors = [
            "#2ca02c" if s == "IN_CONTROL" else "#d62728"
            for s in spc_df["spc_status"]
        ]
        bars = ax1.bar(spc_df["bonder_id"], spc_df["fpy_yield_pct"], color=colors, width=0.52)
        ax1.axhline(90.0, color="#ff7f0e", linestyle="--", linewidth=1.5, label="SPC Target FPY (90%)")
        ax1.set_ylim(0, 108)
        ax1.set_ylabel("First Pass Yield (%)")
        ax1.set_title("Wire Bonder First-Pass Yield & SPC Alert Status")
        ax1.legend(loc="lower right")
        for b, v in zip(bars, spc_df["fpy_yield_pct"]):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=10)

        ax2.plot(
            wear_df["capillary_life_bucket"],
            wear_df["ng_rate_pct"],
            marker="o",
            linewidth=2.4,
            color="#d62728",
        )
        ax2.set_ylabel("Defect Rate (%)")
        ax2.set_title("Capillary Touch Life vs. Wire-Bond Defect Rate")
        ax2.grid(True, alpha=0.3)
        for x_i, y_v in enumerate(wear_df["ng_rate_pct"]):
            ax2.text(x_i, y_v + 1.5, f"{y_v:.1f}%", ha="center", fontsize=10)

        fig1.tight_layout()
        spc_chart_path = out_dir / "spc_capillary_wear.png"
        fig1.savefig(spc_chart_path, dpi=150)
        plt.close(fig1)

        # Chart 2: Die Pad Spatial Heatmap (3x3 layout) & Cloud-Edge Bandwidth Reduction
        fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 4.6))
        q_counts = {row["pad_quadrant"]: int(row["ng_count"]) for _, row in quad_df.iterrows()}
        grid = np.array(
            [
                [q_counts.get("NW", 0), 0, q_counts.get("NE", 0)],
                [0, q_counts.get("CENTER", 0), 0],
                [q_counts.get("SW", 0), 0, q_counts.get("SE", 0)],
            ],
            dtype=np.float32,
        )
        im = ax3.imshow(grid, cmap="YlOrRd")
        labels_grid = [["NW Pad", "", "NE Pad"], ["", "DIE CENTER", ""], ["SW Pad", "", "SE Pad"]]
        for r in range(3):
            for c in range(3):
                if labels_grid[r][c]:
                    ax3.text(
                        c,
                        r,
                        f"{labels_grid[r][c]}\n({int(grid[r, c])} NG)",
                        ha="center",
                        va="center",
                        fontweight="bold",
                    )
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_title("Chip / Leadframe Spatial Defect Concentration")
        fig2.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

        x_pos = np.arange(len(triage_df))
        ax4.bar(x_pos - 0.18, triage_df["raw_kb"], width=0.34, label="Raw Image (KB)", color="#7f7f7f")
        ax4.bar(x_pos + 0.18, triage_df["tx_kb"], width=0.34, label="Uploaded Payload (KB)", color="#1f77b4")
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(triage_df["triage_level"])
        ax4.set_ylabel("Payload Volume (KB)")
        ax4.set_title("Smart Triage Cloud-Edge Bandwidth Reduction")
        ax4.legend()

        fig2.tight_layout()
        quad_chart_path = out_dir / "pad_quadrant_heatmap.png"
        fig2.savefig(quad_chart_path, dpi=150)
        plt.close(fig2)

        return {
            "spc_chart": spc_chart_path,
            "quadrant_triage_chart": quad_chart_path,
        }

    def generate_diagnostic_briefing(
        self,
        bandwidth_summary: dict[str, Any],
         reports_dir: str | Path,
    ) -> Path:
        """Compile an automated Markdown SPC & Root-Cause Analysis briefing on Drive."""
        spc_df = self.query_bonder_spc_summary()
        wear_df = self.query_capillary_wear_correlation()
        pareto_df = self.query_defect_pareto()
        gain = self.evaluate_collaborative_gain()

        alerts = spc_df[spc_df["spc_status"] != "IN_CONTROL"]
        alert_lines = []
        for _, row in alerts.iterrows():
            alert_lines.append(
                f"- **{row['bonder_id']}** (`{row['spc_status']}`)：直通率降至 **{row['fpy_yield_pct']}%** "
                f"（劈刀最高累计打线 `{int(row['max_capillary_touches'])}` 次，平均超声功率 `{row['avg_usg_power_mw']} mW`，"
                f"平均加热台温度 `{row['avg_stage_temp_c']} °C`）。"
            )
        if not alert_lines:
            alert_lines.append("- 所有焊线机台均处于受控状态（IN_CONTROL）。")

        gain_section = ""
        if gain:
            e_m = gain["edge_only"]
            c_m = gain["cloud_edge_collaborative"]
            e_pci = e_m.get("precision_ci95", [0, 0])
            e_rci = e_m.get("recall_ci95", [0, 0])
            c_pci = c_m.get("precision_ci95", [0, 0])
            c_rci = c_m.get("recall_ci95", [0, 0])
            gain_section = (
                f"## 2. 云边多模态协同复判收益对比 (n={gain['evaluated_units']})\n\n"
                f"- **纯边缘基线 (Edge PyTorch Only)**：Precision `{e_m['precision']:.2%}` "
                f"(95% CI: `[{e_pci[0]:.1%}, {e_pci[1]:.1%}]`) | "
                f"Recall `{e_m['recall']:.2%}` (95% CI: `[{e_rci[0]:.1%}, {e_rci[1]:.1%}]`) | "
                f"F1 `{e_m['f1']:.2%}`\n"
                f"- **云边协同 (Edge + PatchCore + Cloud VLM)**：Precision `{c_m['precision']:.2%}` "
                f"(95% CI: `[{c_pci[0]:.1%}, {c_pci[1]:.1%}]`) | "
                f"Recall `{c_m['recall']:.2%}` (95% CI: `[{c_rci[0]:.1%}, {c_rci[1]:.1%}]`) | "
                f"F1 `{c_m['f1']:.2%}` (**F1 变化 `{gain['f1_delta']:+.2%}`**)\n"
                f"- **成功拦截伪缺陷过杀**：`{gain['false_alarms_intercepted']}` 颗 ｜ "
                f"**成功挽回模糊/未知真缺陷**：`{gain['rescued_missed_defects']}` 颗\n\n"
            )

        md = (
            "# 半导体引线键合（Wire Bonding）云边协同质量与根因诊断简报\n\n"
            "## 1. 边缘智能分流与带宽减负表现\n\n"
            f"- **受检芯片总数**：`{bandwidth_summary['total_units']}` 颗\n"
            f"- **三级分流分布**：`OK` 放行 `{bandwidth_summary['ok_count']}` 颗 ｜ "
            f"`NG_CONFIDENT` 局部 ROI 上传 `{bandwidth_summary['ng_confident_count']}` 颗 ｜ "
            f"`UNCERTAIN` 疑难原图上云复判 `{bandwidth_summary['uncertain_count']}` 颗\n"
            f"- **总体上云流量节省率**：**`{bandwidth_summary['bandwidth_saved_ratio']:.2%}`** "
            f"（原始图像总计 `{bandwidth_summary['total_raw_image_bytes'] / 1024:.1f} KB` -> "
            f"分流后实际传输 `{bandwidth_summary['total_transmitted_bytes'] / 1024:.1f} KB`）\n\n"
            f"{gain_section}"
            "## 3. 焊线机台 SPC 监控与异常告警\n\n"
            + "\n".join(alert_lines)
            + "\n\n### 机台汇总表\n\n"
            + spc_df.to_markdown(index=False)
            + "\n\n### 劈刀寿命分段与不良率相关性\n\n"
            + wear_df.to_markdown(index=False)
            + "\n\n### 缺陷柏拉图分布 (Top Defects by Bonder)\n\n"
            + (pareto_df.head(10).to_markdown(index=False) if not pareto_df.empty else "无不良检出")
            + "\n\n## 4. 工艺改善建议\n\n"
            "1. **耗材预防性维护**：针对劈刀累计打线超 `45,000` 次且伴随 `lifted_stitch` / `off_center_ball` 上升的机台，立即停机更换劈刀并重做超声阻抗校准。\n"
            "2. **热应力与局部气流排查**：针对加热台温度偏高（`>185 °C`）引发的 `wire_sweep` / `sagging_loop`，检查温控闭环与保护气吹嘴角度。\n"
            "3. **光学反光样本沉淀**：将 VLM 识别出的 `pad_specular_glare` 焊盘反光伪缺陷归档为负样本，供下一阶段增量微调使用。\n"
        )

        out_path = Path(reports_dir) / "diagnostic_briefing.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        return out_path

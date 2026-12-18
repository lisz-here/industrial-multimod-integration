# 半导体引线键合（Wire Bonding）云边协同质量与根因诊断简报

## 1. 边缘智能分流与带宽减负表现

- **受检芯片总数**：`12` 颗
- **三级分流分布**：`OK` 放行 `3` 颗 ｜ `NG_CONFIDENT` 局部 ROI 上传 `6` 颗 ｜ `UNCERTAIN` 疑难原图上云复判 `3` 颗
- **总体上云流量节省率**：**`71.78%`** （原始图像总计 `34951.6 KB` -> 分流后实际传输 `9863.5 KB`）

## 2. 云边多模态协同复判收益对比 (n=12)

- **纯边缘基线 (Edge PyTorch Only)**：Precision `100.00%` (95% CI: `[61.0%, 100.0%]`) | Recall `66.67%` (95% CI: `[35.4%, 87.9%]`) | F1 `80.00%`
- **云边协同 (Edge + PatchCore + Cloud VLM)**：Precision `88.89%` (95% CI: `[56.5%, 98.0%]`) | Recall `88.89%` (95% CI: `[56.5%, 98.0%]`) | F1 `88.89%` (**F1 变化 `+8.89%`**)
- **成功拦截伪缺陷过杀**：`0` 颗 ｜ **成功挽回模糊/未知真缺陷**：`2` 颗

## 3. 焊线机台 SPC 监控与异常告警

- **BONDER-02** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **25.0%** （劈刀最高累计打线 `46538` 次，平均超声功率 `81.55 mW`，平均加热台温度 `174.76 °C`）。
- **BONDER-03** (`ALERT: Stage Thermal Drift`)：直通率降至 **16.67%** （劈刀最高累计打线 `23417` 次，平均超声功率 `95.58 mW`，平均加热台温度 `197.07 °C`）。

### 机台汇总表

| bonder_id   |   total_units |   ng_units |   fpy_yield_pct |   avg_capillary_touches |   max_capillary_touches |   avg_usg_power_mw |   avg_stage_temp_c | spc_status                      |
|:------------|--------------:|-----------:|----------------:|------------------------:|------------------------:|-------------------:|-------------------:|:--------------------------------|
| BONDER-01   |             2 |          1 |           50    |                   14643 |                   14763 |              94.95 |             176.36 | IN_CONTROL                      |
| BONDER-02   |             4 |          3 |           25    |                   46132 |                   46538 |              81.55 |             174.76 | ALERT: Capillary Wear / Low USG |
| BONDER-03   |             6 |          5 |           16.67 |                   22755 |                   23417 |              95.58 |             197.07 | ALERT: Stage Thermal Drift      |

### 劈刀寿命分段与不良率相关性

| capillary_life_bucket   |   units |   ng_count |   ng_rate_pct |   avg_usg_mw |
|:------------------------|--------:|-----------:|--------------:|-------------:|
| 1_Fresh (<30k)          |       8 |          6 |            75 |        95.42 |
| 3_OverLimit (>45k)      |       4 |          3 |            75 |        81.55 |

### 缺陷柏拉图分布 (Top Defects by Bonder)

| defect_class   | bonder_id   |   defect_count |
|:---------------|:------------|---------------:|
| sagged_wire    | BONDER-03   |              3 |
| broken_wire    | BONDER-03   |              2 |
| sagged_wire    | BONDER-01   |              1 |
| sagged_wire    | BONDER-02   |              1 |
| missing_wire   | BONDER-02   |              1 |
| broken_wire    | BONDER-02   |              1 |

## 4. 工艺改善建议

1. **耗材预防性维护**：针对劈刀累计打线超 `45,000` 次且伴随 `lifted_stitch` / `off_center_ball` 上升的机台，立即停机更换劈刀并重做超声阻抗校准。
2. **热应力与局部气流排查**：针对加热台温度偏高（`>185 °C`）引发的 `wire_sweep` / `sagging_loop`，检查温控闭环与保护气吹嘴角度。
3. **光学反光样本沉淀**：将 VLM 识别出的 `pad_specular_glare` 焊盘反光伪缺陷归档为负样本，供下一阶段增量微调使用。

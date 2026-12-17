# 半导体引线键合（Wire Bonding）云边协同质量与根因诊断简报

## 1. 边缘智能分流与带宽减负表现

- **受检芯片总数**：`72` 颗
- **三级分流分布**：`OK` 放行 `23` 颗 ｜ `NG_CONFIDENT` 局部 ROI 上传 `49` 颗 ｜ `UNCERTAIN` 疑难原图上云复判 `0` 颗
- **总体上云流量节省率**：**`85.78%`** （原始图像总计 `64213.9 KB` -> 分流后实际传输 `9131.7 KB`）

## 2. 云边多模态协同复判收益对比

- **纯边缘基线 (Edge PyTorch Only)**：Precision `61.22%` | Recall `100.00%` | F1 `75.95%`
- **云边协同 (Edge + PatchCore + Cloud VLM)**：Precision `61.22%` | Recall `100.00%` | F1 `75.95%` (**F1 变化 `+0.00%`**)
- **成功拦截伪缺陷过杀**：`0` 颗 ｜ **成功挽回模糊/未知真缺陷**：`0` 颗

## 3. 焊线机台 SPC 监控与异常告警

- **BONDER-02** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **33.33%** （劈刀最高累计打线 `53743` 次，平均超声功率 `82.92 mW`，平均加热台温度 `175.17 °C`）。
- **BONDER-03** (`ALERT: Stage Thermal Drift`)：直通率降至 **16.67%** （劈刀最高累计打线 `28812` 次，平均超声功率 `95.27 mW`，平均加热台温度 `189.15 °C`）。

### 机台汇总表

| bonder_id   |   total_units |   ng_units |   fpy_yield_pct |   avg_capillary_touches |   max_capillary_touches |   avg_usg_power_mw |   avg_stage_temp_c | spc_status                      |
|:------------|--------------:|-----------:|----------------:|------------------------:|------------------------:|-------------------:|-------------------:|:--------------------------------|
| BONDER-01   |            24 |         13 |           45.83 |                   17728 |                   21062 |              94.88 |             174.92 | IN_CONTROL                      |
| BONDER-02   |            24 |         16 |           33.33 |                   47695 |                   53743 |              82.92 |             175.17 | ALERT: Capillary Wear / Low USG |
| BONDER-03   |            24 |         20 |           16.67 |                   25465 |                   28812 |              95.27 |             189.15 | ALERT: Stage Thermal Drift      |

### 劈刀寿命分段与不良率相关性

| capillary_life_bucket   |   units |   ng_count |   ng_rate_pct |   avg_usg_mw |
|:------------------------|--------:|-----------:|--------------:|-------------:|
| 1_Fresh (<30k)          |      48 |         33 |         68.75 |        95.08 |
| 2_MidLife (30k-45k)     |       8 |          1 |         12.5  |        94.06 |
| 3_OverLimit (>45k)      |      16 |         15 |         93.75 |        77.35 |

### 缺陷柏拉图分布 (Top Defects by Bonder)

| defect_class    | bonder_id   |   defect_count |
|:----------------|:------------|---------------:|
| wire_short      | BONDER-03   |             11 |
| wire_short      | BONDER-01   |              9 |
| lifted_ball     | BONDER-02   |              5 |
| lifted_ball     | BONDER-01   |              4 |
| wire_short      | BONDER-02   |              4 |
| lifted_stitch   | BONDER-02   |              4 |
| off_center_ball | BONDER-02   |              3 |
| lifted_ball     | BONDER-03   |              3 |
| wire_sweep      | BONDER-03   |              3 |
| broken_wire     | BONDER-03   |              2 |

## 4. 工艺改善建议

1. **耗材预防性维护**：针对劈刀累计打线超 `45,000` 次且伴随 `lifted_stitch` / `off_center_ball` 上升的机台，立即停机更换劈刀并重做超声阻抗校准。
2. **热应力与局部气流排查**：针对加热台温度偏高（`>185 °C`）引发的 `wire_sweep` / `sagging_loop`，检查温控闭环与保护气吹嘴角度。
3. **光学反光样本沉淀**：将 VLM 识别出的 `pad_specular_glare` 焊盘反光伪缺陷归档为负样本，供下一阶段增量微调使用。

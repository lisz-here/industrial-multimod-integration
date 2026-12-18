# 半导体引线键合（Wire Bonding）云边协同质量与根因诊断简报

## 1. 边缘智能分流与带宽减负表现

- **受检芯片总数**：`37` 颗
- **三级分流分布**：`OK` 放行 `6` 颗 ｜ `NG_CONFIDENT` 局部 ROI 上传 `26` 颗 ｜ `UNCERTAIN` 疑难原图上云复判 `5` 颗
- **总体上云流量节省率**：**`84.85%`** （原始图像总计 `85818.9 KB` -> 分流后实际传输 `12997.6 KB`）

## 2. 云边多模态协同复判收益对比 (n=37)

- **纯边缘基线 (Edge PyTorch Only)**：Precision `85.19%` (95% CI: `[67.5%, 94.1%]`) | Recall `82.14%` (95% CI: `[64.4%, 92.1%]`) | F1 `83.64%`
- **云边协同 (Edge + PatchCore + Cloud VLM)**：Precision `83.87%` (95% CI: `[67.4%, 92.9%]`) | Recall `92.86%` (95% CI: `[77.3%, 98.0%]`) | F1 `88.14%` (**F1 变化 `+4.50%`**)
- **成功拦截伪缺陷过杀**：`0` 颗 ｜ **成功挽回模糊/未知真缺陷**：`3` 颗

## 3. 焊线机台 SPC 监控与异常告警

- **BONDER-01** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **30.0%** （劈刀最高累计打线 `48950` 次，平均超声功率 `93.63 mW`，平均加热台温度 `177.44 °C`）。
- **BONDER-02** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **9.09%** （劈刀最高累计打线 `49717` 次，平均超声功率 `79.33 mW`，平均加热台温度 `175.3 °C`）。
- **BONDER-03** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **12.5%** （劈刀最高累计打线 `49858` 次，平均超声功率 `92.14 mW`，平均加热台温度 `192.68 °C`）。

### 机台汇总表

| bonder_id   |   total_units |   ng_units |   fpy_yield_pct |   avg_capillary_touches |   max_capillary_touches |   avg_usg_power_mw |   avg_stage_temp_c | spc_status                      |
|:------------|--------------:|-----------:|----------------:|------------------------:|------------------------:|-------------------:|-------------------:|:--------------------------------|
| BONDER-01   |            10 |          7 |           30    |                   19016 |                   48950 |              93.63 |             177.44 | ALERT: Capillary Wear / Low USG |
| BONDER-02   |            11 |         10 |            9.09 |                   47736 |                   49717 |              79.33 |             175.3  | ALERT: Capillary Wear / Low USG |
| BONDER-03   |            16 |         14 |           12.5  |                   44738 |                   49858 |              92.14 |             192.68 | ALERT: Capillary Wear / Low USG |

### 劈刀寿命分段与不良率相关性

| capillary_life_bucket   |   units |   ng_count |   ng_rate_pct |   avg_usg_mw |
|:------------------------|--------:|-----------:|--------------:|-------------:|
| 1_Fresh (<30k)          |      11 |          8 |         72.73 |        95.46 |
| 3_OverLimit (>45k)      |      26 |         23 |         88.46 |        85.89 |

### 缺陷柏拉图分布 (Top Defects by Bonder)

| defect_class   | bonder_id   |   defect_count |
|:---------------|:------------|---------------:|
| sagged_wire    | BONDER-03   |             13 |
| missing_wire   | BONDER-02   |              5 |
| sagged_wire    | BONDER-01   |              4 |
| sagged_wire    | BONDER-02   |              4 |
| broken_wire    | BONDER-01   |              2 |
| missing_wire   | BONDER-01   |              1 |
| missing_wire   | BONDER-03   |              1 |
| broken_wire    | BONDER-02   |              1 |

## 4. 工艺改善建议

1. **耗材预防性维护**：针对劈刀累计打线超 `45,000` 次且伴随 `lifted_stitch` / `off_center_ball` 上升的机台，立即停机更换劈刀并重做超声阻抗校准。
2. **热应力与局部气流排查**：针对加热台温度偏高（`>185 °C`）引发的 `wire_sweep` / `sagging_loop`，检查温控闭环与保护气吹嘴角度。
3. **光学反光样本沉淀**：将 VLM 识别出的 `pad_specular_glare` 焊盘反光伪缺陷归档为负样本，供下一阶段增量微调使用。

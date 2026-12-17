# 半导体引线键合（Wire Bonding）云边协同质量与根因诊断简报

## 1. 边缘智能分流与带宽减负表现

- **受检芯片总数**：`86` 颗
- **三级分流分布**：`OK` 放行 `33` 颗 ｜ `NG_CONFIDENT` 局部 ROI 上传 `50` 颗 ｜ `UNCERTAIN` 疑难原图上云复判 `3` 颗
- **总体上云流量节省率**：**`88.43%`** （原始图像总计 `33855.4 KB` -> 分流后实际传输 `3916.5 KB`）

## 2. 云边多模态协同复判收益对比

- **纯边缘基线 (Edge PyTorch Only)**：Precision `96.23%` | Recall `89.47%` | F1 `92.73%`
- **云边协同 (Edge + PatchCore + Cloud VLM)**：Precision `98.00%` | Recall `85.96%` | F1 `91.59%` (**F1 变化 `-1.14%`**)
- **成功拦截伪缺陷过杀**：`1` 颗 ｜ **成功挽回模糊/未知真缺陷**：`0` 颗

## 3. 焊线机台 SPC 监控与异常告警

- **BONDER-02** (`ALERT: Capillary Wear / Low USG`)：直通率降至 **0.0%** （劈刀最高累计打线 `54815` 次，平均超声功率 `77.14 mW`，平均加热台温度 `174.7 °C`）。
- **BONDER-03** (`ALERT: Stage Thermal Drift`)：直通率降至 **20.0%** （劈刀最高累计打线 `32867` 次，平均超声功率 `95.5 mW`，平均加热台温度 `195.87 °C`）。

### 机台汇总表

| bonder_id   |   total_units |   ng_units |   fpy_yield_pct |   avg_capillary_touches |   max_capillary_touches |   avg_usg_power_mw |   avg_stage_temp_c | spc_status                      |
|:------------|--------------:|-----------:|----------------:|------------------------:|------------------------:|-------------------:|-------------------:|:--------------------------------|
| BONDER-01   |            29 |          1 |           96.55 |                   18545 |                   22611 |              95.46 |             174.85 | IN_CONTROL                      |
| BONDER-02   |            17 |         17 |            0    |                   50730 |                   54815 |              77.14 |             174.7  | ALERT: Capillary Wear / Low USG |
| BONDER-03   |            40 |         32 |           20    |                   27411 |                   32867 |              95.5  |             195.87 | ALERT: Stage Thermal Drift      |

### 劈刀寿命分段与不良率相关性

| capillary_life_bucket   |   units |   ng_count |   ng_rate_pct |   avg_usg_mw |
|:------------------------|--------:|-----------:|--------------:|-------------:|
| 1_Fresh (<30k)          |      58 |         22 |         37.93 |        95.43 |
| 2_MidLife (30k-45k)     |      11 |         11 |        100    |        95.74 |
| 3_OverLimit (>45k)      |      17 |         17 |        100    |        77.14 |

### 缺陷柏拉图分布 (Top Defects by Bonder)

| defect_class     | bonder_id   |   defect_count |
|:-----------------|:------------|---------------:|
| inner_shift_lead | BONDER-03   |              7 |
| damaged_unit     | BONDER-03   |              6 |
| double_boad      | BONDER-03   |              6 |
| lifted_stitch    | BONDER-02   |              6 |
| wire_touch       | BONDER-02   |              5 |
| depress_wire     | BONDER-03   |              5 |
| broken_ball_neck | BONDER-02   |              5 |
| wire_touch       | BONDER-03   |              2 |
| conductive_ink   | BONDER-03   |              2 |
| broken_wire      | BONDER-03   |              2 |

## 4. 工艺改善建议

1. **耗材预防性维护**：针对劈刀累计打线超 `45,000` 次且伴随 `lifted_stitch` / `off_center_ball` 上升的机台，立即停机更换劈刀并重做超声阻抗校准。
2. **热应力与局部气流排查**：针对加热台温度偏高（`>185 °C`）引发的 `wire_sweep` / `sagging_loop`，检查温控闭环与保护气吹嘴角度。
3. **光学反光样本沉淀**：将 VLM 识别出的 `pad_specular_glare` 焊盘反光伪缺陷归档为负样本，供下一阶段增量微调使用。

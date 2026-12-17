# Phase 1 实验方案设计：半导体 Wire Bonding 纯 PyTorch 云边协同验证（Colab + Google Drive）

## 1. 阶段原则与双工位规划

第一阶段定位为**算法与跨模态分析验证**，全程使用 **纯 PyTorch (`.pt`) 原生动态图生态** 在 Google Colab GPU 上实验，不掺杂任何 ONNX / 端侧编译转换步骤，让光学 AOI 与 X-Ray AXI 两个阶段共享 **100% 同一套 PyTorch 代码底座**：

| 维度 | Phase 1A：塑封前光学显微检测（当前首发实施） | Phase 1B：塑封后 X-Ray 透视检测（第二阶段无缝切换） |
| :--- | :--- | :--- |
| **物理工位** | Wire Bonder（焊线机打线后、塑封前） | Transfer Molding（环氧黑胶塑封后） |
| **主力检测模型 (`.pt`)** | 纯 PyTorch `Ultralytics`：<br/>• 免训练冷启动：`YOLOWorld("yolov8s-worldv2.pt")` 开放词汇检测<br/>• 或公开 AOI 集轻量基线：`YOLO("yolo11n.pt")` | 纯 PyTorch `YOLO("yolo11n.pt")` / `YOLO("yolo11n-obb.pt")` |
| **未知异常兜底 (`.pt`)** | 纯 PyTorch `TorchvisionPatchCore`（`resnet18` Hook 提取 `layer2+layer3` 384 维特征 + `torch.cdist`，记忆库存为 `.pt`） | 同左（可选开启） |
| **核心缺陷类别** | `broken_wire`, `missing_wire`, `lifted_ball`, `lifted_stitch`, `off_center_ball`, `wire_sweep`, `wire_short`, `sagging_loop` + 未知晶粒异物/划伤 | `wire_sweep`（冲丝）, `wire_touch`（碰线）, `broken_ball_neck`（断颈）, `lifted_stitch`, `foreign_material` |
| **数据来源** | 1) 免 Key 即跑：开源实拍光学焊线样本 + 72 颗产线芯片批次构建器<br/>2) Roboflow 公开光学集：NTUST (113 张) + 武大 MEMS (61 张) + M11-13 (294 张) | Roboflow 公开 X-Ray 集：`wire-xray` (500 张) + `wire-xray-2` (342 张)，共 **842 张** |
| **VLM 复判核心价值** | 过滤焊盘镜面高光（`pad_specular_glare`）等伪缺陷；对 PatchCore 抓到的未知晶粒划伤/异物定性命名 | 区分 3D 金线弧度在 2D X-Ray 投影下的“正常空间交叉”与“真实碰线短路（`wire_touch`）” |
| **关联机台工况参数** | 焊线机号 `bonder_id`、劈刀打线次数 `capillary_touch_count`、超声功率 `usg_power_mw`、键合压力 `bond_force_gf`、加热台温度 `stage_temp_c` | 注塑流速 `mold_injection_speed`、模腔压力 `cavity_pressure_mpa`、塑封料温度 `compound_temp_c` |

---

## 2. 纯 PyTorch 边缘模拟双路推理与三级分流设计

### 2.1 主力检测器：`PyTorchYoloDetector` & `PyTorchYoloWorldDetector`
* 直接基于 PyTorch `nn.Module` 与 GPU Tensor 运行，支持两种无缝工作模式：
  1. **开放词汇 Zero-shot 模式（免训练开箱即跑）**：使用 `YOLOWorld("yolov8s-worldv2.pt")`，注入半导体引线键合缺陷英文语义描述词，零训练即可对焊线图像产出候选框；
  2. **标准监督 `.pt` 模式**：加载任意微调好的 `YOLO` `.pt` 权重（无论是光学 AOI 还是 842 张 X-Ray 数据集）。
* **高清大图切块（Tiling）与 `torchvision.ops.nms`**：针对高分辨率显微图像，支持开启重叠滑窗切块（如 `640×640`，步长 `320`）并在原图坐标系下调用 `torchvision.ops.nms` 合并重复框。
* **模糊带候选保留**：向下保留至 `0.60 * class_threshold` 的边界候选框，防止低置信度真缺陷在进入分流器前被静默丢弃。

### 2.2 Few-shot 未知异常检测：`TorchvisionPatchCore`
* 利用 PyTorch `register_forward_hook` 挂钩 `torchvision.models.resnet18` 的 `layer2` 与 `layer3` 动态特征图，经 `3×3 AvgPool` 聚合局部邻域并双线性插值对齐后拼接为 `384` 维特征向量。
* 仅需 **10~15 张正常良品焊线图** 即可在 GPU/CPU 上通过随机投影贪心最远点采样（Coreset）建立记忆库并保存为 `patchcore_bank.pt`。
* 推理时通过 `torch.cdist` 一步算出整张图像的特征距离热力图，精准定位训练集之外的晶粒污染或划痕。

### 2.3 `SmartTriageRouter` 三级分流规则
1. **`OK`（零图片上传）**：所有候选框低于模糊下界且 PatchCore 未报警 → 仅记录轻量计数指标。
2. **`NG_CONFIDENT`（仅传局部缺陷 ROI 小图）**：候选框置信度显著高于阈值（`ratio >= 1.15`）→ 本地直接判定 NG，仅裁剪缺陷局部小图归档。
3. **`UNCERTAIN`（传无损原图 + 视觉辅助框图触发云端 VLM 复判）**：候选框落入模糊带 `[0.65, 1.15)`，或主力检测器未检出高置信缺陷但 `TorchvisionPatchCore` 触发未知异常报警。

---

## 3. Google Drive 工作区目录与 4 个 Colab Notebooks

所有实验产物持久化在 `/content/drive/MyDrive/industrial-multimod-wirebond/`：

```text
/content/drive/MyDrive/industrial-multimod-wirebond/
├── models/
│   ├── yolov8s-worldv2.pt              # PyTorch 开放词汇基线权重 (或微调后的 wirebond_yolo11n.pt)
│   └── patchcore_good_bank.pt          # 纯 PyTorch 保存的 Few-shot 良品特征记忆库
├── datasets/
│   ├── stage1a_aoi/                    # 光学 AOI 样本集与 72 颗产线芯片测试条带
│   ├── stage1b_xray/                   # (下一阶段) Roboflow 842 张 X-Ray 焊线数据集
│   └── telemetry_stage1a.parquet       # 对齐每颗芯片的 Wire Bonder 机台工况表
├── triage_bus/
│   ├── inspection_events.parquet       # 全量检测与分流事件表
│   ├── roi_crops/                      # 高置信 NG 局部裁剪图
│   └── uncertain_packages/             # 疑难样本原图 + 候选框/异常峰值叠加图
├── vlm_cache/
│   └── reviews.jsonl                   # VLM 复判 SHA-256 缓存
└── reports/
    ├── triage_bandwidth_summary.json   # 带宽减负量化结果
    ├── spc_capillary_wear.png          # 劈刀磨损与脱焊率 SPC 控制图
    ├── pad_quadrant_heatmap.png        # 芯片焊盘象限热力图与流量对比图
    └── diagnostic_briefing.md          # 自动生成的质量与工艺根因诊断简报
```

### 4 个递进式 Colab Notebooks
1. **`01_aoi_data_and_pytorch_prep.ipynb`**：挂载 Drive → 拉取光学 AOI 焊线实拍样本并构建 72 颗产线批次（同时预留一键拉取 Roboflow 光学/X-Ray 数据集入口）→ 用纯 PyTorch `ResNet18` 拟合 12 张良品图的 `patchcore_bank.pt` → 合成焊线机工况时序表。
2. **`02_pytorch_edge_inference_and_triage.ipynb`**：在 Colab GPU 上运行纯 PyTorch `YOLO / YOLO-World` + `TorchvisionPatchCore` 双路推理 → 执行三级智能分流写入 Drive → 量化评估单帧延迟与**上云流量节省率**。
3. **`03_cloud_vlm_semantic_review.ipynb`**：读取 Drive 中分流出的 `UNCERTAIN` 疑难样本 → 调用可插拔 `VLMReviewer`（支持真实 API，未配 Key 时自动启用离线启发式仿真器）→ 拦截焊盘高光伪缺陷并确认未知晶粒污染 → 对比单模型与云边协同 F1 提升。
4. **`04_wirebond_spc_and_rca_analytics.ipynb`**：用 **DuckDB** 关联视觉复判表与机台工况表 → 输出劈刀寿命 SPC 图、焊盘空间热力图与《半导体引线键合质量与根因诊断简报》。

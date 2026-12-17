# Industrial Multimodal Integration (`industrial-multimod-integration`)

面向**半导体后道封测引线键合（Semiconductor Wire Bonding）**的**边缘轻量模型筛查 + 云边协同多模态复判与跨工位工艺归因（SPC/RCA）**实验与参考架构工程。

## 核心业务场景与纯 PyTorch 验证路线

在算法与数据验证阶段（Phase 1），全链路基于 **Google Colab (GPU) + Google Drive + 纯 PyTorch (`.pt`) + DuckDB** 构建，**不提前引入 ONNX/量化等端侧静态导出包袱**，保留最大的模型实验与特征调试自由度：

* **Phase 1A（当前首发：塑封前光学显微检测 Optical AOI）**
  * **主力检测（纯 PyTorch `.pt`）**：基于 `Ultralytics` 原生 PyTorch 模型（支持免训练冷启动的开放词汇 `YOLO-World` `.pt`，以及针对公开光学焊线数据集微调的 `YOLO11n / YOLOv8n` `.pt`，内置高清显微大图重叠切图 + `torchvision.ops.nms`）。
  * **Few-shot 未知异常兜底（纯 PyTorch `.pt`）**：基于 `torchvision` 原生 `ResNet18`（利用 PyTorch Hook 提取 `layer2 + layer3` 中间层特征拼接为 384 维局部张量），仅需十几张良品图即可在 GPU/CPU 上构建 PatchCore 记忆库（`.pt`），捕捉闭集检测器未见过的晶粒表面划伤或异物污染。
  * **三级智能分流（Smart Triage）**：`OK` 仅记指标；高置信已知缺陷 `NG_CONFIDENT` 仅存局部 ROI 小图；模糊区间预测或触发 PatchCore 未知异常的 `UNCERTAIN` 样本保存原图与视觉提示框，移交云端 VLM。
  * **云端 VLM 疑难复判 + 焊线机（Wire Bonder）SPC 根因分析**：拦截焊盘镜面反光等伪缺陷过杀，关联劈刀累计打线次数（`capillary_touch_count`）、超声功率（`usg_power_mw`）、键合压力（`bond_force_gf`）与加热台温度（`stage_temp_c`）输出诊断简报。
* **Phase 1B（无缝扩展第二工位：塑封后 X-Ray 透视检测 AXI，842 张）**
  * 同一套纯 PyTorch `PyTorchYoloDetector` 直接切换至 Roboflow 公开 X-Ray 焊线数据集（`wire-xray` 500 张 + `wire-xray-2` 342 张），聚焦模流冲丝（`wire_sweep`）、碰线短路（`wire_touch`）与金球断颈（`broken_ball_neck`），重点验证 VLM 对二维 X-Ray 金线交叉投影“伪碰线”过杀的拦截，并关联注塑机工况实现跨工位溯源。
* **Phase 2 & 3（数据飞轮与物理边缘端部署）**
  * 待算法指标在纯 PyTorch 下充分收敛后，再统一引入自动预标注飞轮，以及面向树莓派 / Jetson / RK3588 的端侧推理导出与视频流接入。

---

## 在 Google Colab 中一键拉取与运行

挂载 Google Drive 后，直接在 Colab 代码单元中执行：

```bash
# 首次克隆（若已克隆则执行 git -C /content/industrial-multimod-integration pull）
!git clone https://github.com/lisz-here/industrial-multimod-integration.git /content/industrial-multimod-integration
%cd /content/industrial-multimod-integration
!pip install -q -e .

# 一键跑通 Phase 1A 全链路（也可按 scripts/01 ~ 04 分步运行）
!python scripts/run_pipeline.py --workspace /content/drive/MyDrive/industrial-multimod-wirebond
```

或者直接在 Colab 中打开交互式 Notebook：`notebooks/colab_wirebond_stage1a.ipynb`。

---

## 文档导航

* [**Phase 1 纯 PyTorch 实验方案 (`docs/phase1-colab-design.md`)**](docs/phase1-colab-design.md)：双阶段（1A 光学 AOI → 1B X-Ray AXI）的数据源、PyTorch 双路模型与三级分流设计、焊线机工况建模及 4 个 Colab Notebooks 说明。
* [长期系统总体架构 (`docs/architecture.md`)](docs/architecture.md)：面向半导体封测产线的云边分层目标架构与三层多模态融合定义。
* [架构决策记录 (`docs/decisions.md`)](docs/decisions.md)：已确认的架构共识（ADR-001 ~ ADR-006）。

---

## 工程目录结构

```text
industrial-multimod-integration/
├── pyproject.toml                # 纯 PyTorch + DuckDB 核心依赖声明 (零 ONNX 依赖)
├── docs/                         # 架构设计与实验方案文档
├── src/
│   └── ind_multimod/             # 云边逻辑解耦的核心 Python 包（Colab 直接安装/挂载）
│       ├── schemas.py            # 焊线检测事件、机台工况、分流等级与复判结果 Schema
│       ├── data/                 # 光学 AOI / Roboflow X-Ray 数据集加载 & 焊线机工况合成器
│       ├── edge/                 # 纯 PyTorch YOLO/YOLO-World 切图检测器 + Torchvision PatchCore + 三级分流器
│       ├── bus/                  # DriveFileBus 持久化分流总线
│       ├── vlm/                  # 可插拔 VLM 复判器 (真实多模态 API + 离线启发式 Mock + Drive 缓存)
│       └── analytics/            # DuckDB 跨模态统计、焊盘空间热力图、劈刀磨损 SPC 预警与诊断报告
├── notebooks/                    # Google Colab 分步实验 Notebooks (01 ~ 04)
└── tests/                        # 纯 PyTorch 全链路本地冒烟测试
```

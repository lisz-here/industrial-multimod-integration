# 半导体引线键合（Wire Bonding）云边协同多模态分析系统架构设计

## 1. 设计背景与阶段演进策略

在半导体后道封测（OSAT）的引线键合（Wire Bonding）与塑封（Molding）质检中：
* **边缘侧**需要轻量高速视觉模型拦截绝大多数常规样本并通过智能分流大幅削减高清显微/X-Ray 图像的上云带宽；
* **云端侧**需要多模态大模型（VLM）解决边缘小模型面对**焊盘镜面反光（光学 AOI）**、**三维金线投影重叠（X-Ray AXI）**以及**未知晶粒污染**时的误报与漏检，并结合机台时序参数完成跨工位统计过程控制（SPC）与根因分析（RCA）。

**研发阶段解耦原则**：
* **Phase 1（当前：Colab + Google Drive 算法与数据验证期）**：全程使用**纯 PyTorch (`.pt`) 原生动态图生态**（`Ultralytics YOLO / YOLO-World` + `Torchvision ResNet18 PatchCore`）与 **DuckDB**，保证光学 AOI 与 X-Ray AXI 两个阶段代码同构、中间特征透明可调，不提前引入任何静态图转换（如 ONNX/量化）负担。
* **Phase 2 & 3（后续：数据飞轮与物理边缘板卡落地期）**：在 PyTorch 算法指标定型后，再引入自动化增量训练飞轮，并针对树莓派 / Jetson / RK3588 导出端侧推理格式与对接 MQTT/S3 实时流。

---

## 2. 三层多模态（Multimodal）融合架构

1. **成像物理模态递进（Pre-Molding Optical AOI + Post-Molding X-Ray AXI）**
   * 前道可见光显微成像检表面焊点与断线/异物；后道 X-Ray 透视成像检塑封内部冲丝（`wire_sweep`）、碰线（`wire_touch`）与断颈（`broken_ball_neck`），通过 `strip_id / unit_id` 串联。
2. **模型认知模态协同（PyTorch Vision Models + Cloud Vision-Language Model）**
   * 边缘侧 PyTorch 检测器 + PatchCore 异常热力图提供定量空间候选；云端 VLM 结合视觉提示图与机台工况文本进行 Zero-shot 语义复判。
3. **视觉特征与设备工况时序融合（Visual Metadata + Equipment Telemetry）**
   * 在 DuckDB 中对齐缺陷空间分布（焊盘象限、缺陷类别、面积）与焊线机/注塑机实时工艺参数（劈刀打线寿命计数、超声功率、键合压力、加热台温度、注塑流速），输出预防性维护告警。

---

## 3. 系统总体数据流图（Phase 1 纯 PyTorch 验证架构）

```mermaid
flowchart TB
    subgraph EdgeSim["边缘推理模拟层 (Colab GPU 纯 PyTorch .pt 运行时)"]
        ImgIn["输入图像流<br/>1A: 光学显微 AOI | 1B: 塑封后 X-Ray"] --> Det["PyTorch 主力检测器 (EdgeDetector)<br/>YOLO11 / YOLOv8 / YOLO-World (.pt)<br/>支持高清大图切块 + torchvision.ops.nms"]
        ImgIn --> Patch["PyTorch Few-shot 异常检测<br/>Torchvision ResNet18 Hook (.pt)<br/>layer2+layer3 特征 + torch.cdist 热力图"]
        Det --> Triage["SmartTriage 三级智能分流器"]
        Patch --> Triage
    end

    subgraph DriveBus["云边持久化总线 (Google Drive)"]
        Parquet["结构化事件流<br/>inspection_events.parquet"]
        ROI["高置信已知缺陷切片<br/>roi_crops/*.jpg"]
        UncPkg["疑难/未知异常样本包<br/>uncertain_packages/ (原图 + 视觉提示框)"]
    end

    subgraph CloudAnalytics["云端多模态复判与跨模态工艺分析层"]
        VLM["可插拔 VLM 复判引擎<br/>(伪缺陷防过杀 + 未知缺陷命名 + SHA256 缓存)"]
        Telem["机台工况时序表<br/>Wire Bonder / Molding Telemetry (.parquet)"]
        Duck["DuckDB 跨模态关联分析引擎"]
        Report["SPC 劈刀磨损控制图 / 焊盘象限热力图 / 根因诊断简报"]
    end

    Triage -->|"全量轻量元数据 (OK 零图片)"| Parquet
    Triage -->|"NG_CONFIDENT"| ROI
    Triage -->|"UNCERTAIN"| UncPkg
    UncPkg --> VLM
    VLM -->|"回填复判结论与语义归因"| Parquet
    Parquet --> Duck
    Telem --> Duck
    Duck --> Report
```

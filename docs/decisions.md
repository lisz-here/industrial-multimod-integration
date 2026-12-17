# 架构决策记录与待探讨清单 (ADR)

本文档持续沉淀我们在架构探讨中达成的关键设计共识（ADR）。

---

## 已确认的架构共识 (Confirmed Decisions)

### ADR-001：采用“边缘轻量检测 + Few-shot 异常兜底 + 云端多模态协同”架构
* **决策**：边缘侧通过**轻量目标检测（YOLO 系列）+ 轻量 PatchCore 异常特征比对**并发运行，覆盖高速已知缺陷拦截与未知异常报警；云端部署 **VLM 多模态模型**，专职处理边缘端分流上来的模糊置信度样本与未知异常热点。

### ADR-002：采用“边缘三级智能分流（Smart Triage）”替代全量原图上云
* **决策**：`OK` 样本零图像上传；`NG_CONFIDENT` 高置信已知缺陷仅上传结构化元数据与局部裁剪 ROI 小图；仅 `UNCERTAIN`（模糊区间候选框或 PatchCore 未知异常报警）上传无损原图触发云端 VLM 复判。

### ADR-003：Phase 1 依托 Google Colab + Google Drive + DuckDB 完成数据与算法验证
* **决策**：第一阶段不引入物理板卡视频流调试与重型分布式中间件，使用 **Google Drive** 作为云边持久化数据总线，使用 **DuckDB + Parquet** 执行毫秒级跨模态 SQL 关联分析。

### ADR-004：Phase 1 聚焦“分流 + VLM 复判 + 封测工艺归因”，自动化训练与 OTA 飞轮后置
* **决策**：优先验证智能分流省带宽、VLM 防过杀/挽回未知缺陷、以及结合焊线机/注塑机参数的 SPC 根因分析闭环。

### ADR-005：可插拔 VLM 复判接口设计（内置 Drive 缓存与离线 Mock 回退）
* **决策**：抽象 `VLMProvider` 接口（支持 OpenAI 兼容多模态端点与 Gemini REST 接口），通过环境变量或 Colab Secrets 注入凭证，并提供离线启发式 Mock 模式以便随时验证全链路；所有复判结果按图像 SHA-256 缓存在 Google Drive。

### ADR-006：锁定半导体 Wire Bonding 双工位路线（1A 光学 AOI → 1B X-Ray AXI），且算法验证期全程采用纯 PyTorch (`.pt`) 原生生态
* **背景**：在 Colab 算法与数据探索阶段，过早引入 `.onnx` / 量化等端侧静态部署格式会限制中间层特征可视化、参数微调与骨干替换的灵活性。
* **决策**：
  1. **全程纯 PyTorch (`.pt`)**：主力检测统一采用 `Ultralytics` 原生 PyTorch 模型（支持免训练开放词汇 `YOLO-World` `.pt` 冷启动与标准 `YOLO11 / YOLOv8` `.pt` 微调权重，内置大图切块与 `torchvision.ops.nms`）；Few-shot 异常检测直接基于 `torchvision.models.resnet18` 动态 Hook 提取 `layer2 + layer3` 特征并用 `torch.cdist` 计算异常热力图，记忆库保存为 `.pt` 文件。端侧导出（ONNX / TensorRT / NCNN）全部留到后续上物理板卡阶段。
  2. **双工位同构递进**：先在 **Phase 1A 塑封前光学显微 AOI** 跑通全套 PyTorch 代码与焊线机（劈刀寿命、超声功率、加热台温度）SPC 分析；随后无缝切换同一套 PyTorch 检测与分析底座至 **Phase 1B 塑封后 X-Ray 焊线数据集（842 张）**。

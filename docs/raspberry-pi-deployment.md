# 树莓派（Raspberry Pi）纯 ONNX 边缘部署与压测指南

在树莓派上验证模型时，**无需安装沉重的 PyTorch 或 Ultralytics**，全链路仅依赖轻量 `onnxruntime + numpy + Pillow`，**也无需连接 Google Drive**——量化后的 INT8 ONNX 模型与测试集（共约 38 MB）已直接打包进仓库 `pi_bundle/` 目录，树莓派直接从 GitHub 拉取即可运行！

## 1. 树莓派端拉取代码与安装极简依赖

```bash
git clone https://github.com/lisz-here/industrial-multimod-integration.git
cd industrial-multimod-integration
python3 -m venv .venv-pi
source .venv-pi/bin/activate
pip install -r requirements-pi.txt
```

## 2. 一键运行树莓派精度与性能（延迟 / FPS / 内存 / 带宽）对比压测

```bash
PYTHONPATH=src python scripts/pi_edge_benchmark.py --workspace ./pi_bundle --track both --threads 4
```

脚本会自动解压 `pi_bundle/datasets/pi_eval_bundle.tar.gz` 并测试 `pi_bundle/models/onnx/` 中的模型：
* **光学 AOI (`YOLO11n 640px`)**：对比 `FP32 ONNX (10.7 MB)` vs `INT8 静态量化 ONNX (3.2 MB)`；
* **X-Ray (`ResNet18 CAM 576px`)**：运行 `INT8 静态量化 ONNX (11.4 MB)`；
* **输出指标**：Precision、Recall（含 95% Wilson 置信区间）、F1、单帧平均耗时（ms）、P50/P95 尾延迟、FPS、峰值内存占用（RSS MB）以及三级智能分流上云流量节省率；
* 报告保存至 `pi_bundle/reports_pi/pi_benchmark_report.md`。

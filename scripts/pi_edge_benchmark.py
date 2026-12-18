#!/usr/bin/env python3
"""Raspberry Pi Zero-PyTorch ONNX Edge Benchmark (Accuracy + Latency/FPS/RSS/Bandwidth).

Runs exclusively on `onnxruntime + numpy + Pillow` (no `torch` or `ultralytics` required).
Evaluates both FP32 ONNX and INT8 Quantized ONNX on held-out AOI / X-Ray test images.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import resource
import sys
import tarfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
import yaml

from ind_multimod.edge.onnx_edge import (
    NON_DEFECT_CLASSES,
    OnnxMultiLabelCamDetector,
    OnnxYoloEdgeDetector,
    _canonicalize_defect_name,
)
from ind_multimod.edge.triage import SmartTriageConfig, SmartTriageRouter


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4))


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux returns KB; macOS returns bytes
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 1)
    return round(rss / 1024.0, 1)


def _unpack_if_needed(datasets_root: Path) -> Path:
    clean_dir = datasets_root / "roboflow_clean"
    for name in ("pi_eval_bundle.tar.gz", "roboflow_clean_wirebond_bundle.tar.gz"):
        bundle = datasets_root / name
        if not (clean_dir / "wire_xray_v1").exists() and bundle.exists():
            print(f"[Pi] Unpacking {bundle.name} -> {datasets_root} ...")
            with tarfile.open(bundle, "r:gz") as tar:
                tar.extractall(path=datasets_root)
            break
    return clean_dir


def _load_aoi_test_items(clean_root: Path) -> list[tuple[Path, str]]:
    ntust_dir = clean_root / "ntust_aoi"
    raw_yaml = yaml.safe_load((ntust_dir / "data.yaml").read_text(encoding="utf-8"))
    names = list(raw_yaml["names"])
    items: list[tuple[Path, str]] = []
    for sp in ("valid", "test"):
        for img_p in sorted((ntust_dir / sp / "images").glob("*")):
            if img_p.name.startswith("."):
                continue
            lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.txt"
            is_ng = False
            if lbl_p.exists():
                for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if parts and parts[0].isdigit():
                        cname = names[int(parts[0])]
                        if cname.strip().lower() not in NON_DEFECT_CLASSES:
                            is_ng = True
                            break
            items.append((img_p, "NG" if is_ng else "OK"))
    return items


def _load_xray_test_items(clean_root: Path) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for ds_name in ("wire_xray_v1", "wire_xray_2_v4"):
        sp_dir = clean_root / ds_name / "test"
        csv_p = sp_dir / "_classes.csv"
        if not csv_p.exists():
            continue
        with csv_p.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                row_clean = {k.strip(): v for k, v in row.items() if k}
                fname = row_clean["filename"].strip()
                if fname.startswith("."):
                    continue
                img_p = sp_dir / fname
                if not img_p.exists():
                    continue
                is_ng = False
                for col, val in row_clean.items():
                    if col == "filename":
                        continue
                    if int(float(val or 0)) > 0 and _canonicalize_defect_name(col) not in NON_DEFECT_CLASSES:
                        is_ng = True
                        break
                items.append((img_p, "NG" if is_ng else "OK"))
    return items


def _benchmark_detector(
    detector: OnnxYoloEdgeDetector | OnnxMultiLabelCamDetector,
    items: list[tuple[Path, str]],
    warmup: int = 3,
) -> dict[str, Any]:
    router = SmartTriageRouter(SmartTriageConfig(low_ratio_alpha=0.50, high_ratio_beta=1.22))

    # Warmup ONNX Runtime CPU arena
    if items:
        warm_img = Image.open(items[0][0]).convert("RGB")
        for _ in range(min(warmup, len(items))):
            detector.detect(warm_img)

    latencies_ms: list[float] = []
    tp = fp = fn = tn = 0
    triage_counts = {"OK": 0, "NG_CONFIDENT": 0, "UNCERTAIN": 0}
    raw_bytes = 0
    tx_bytes = 0

    import io

    for img_p, gt in items:
        raw_bytes += img_p.stat().st_size
        im = Image.open(img_p).convert("RGB")

        t0 = time.perf_counter()
        cands = detector.detect(im)
        outcome = router.route(im, cands, anomaly=None)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        triage_counts[outcome.triage_level] += 1
        if outcome.triage_level == "NG_CONFIDENT":
            for crop in outcome.roi_crops:
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=88)
                tx_bytes += len(buf.getvalue())
        elif outcome.triage_level == "UNCERTAIN":
            tx_bytes += img_p.stat().st_size

        pred = outcome.edge_verdict
        if gt == "NG" and pred == "NG":
            tp += 1
        elif gt == "OK" and pred == "NG":
            fp += 1
        elif gt == "NG" and pred == "OK":
            fn += 1
        else:
            tn += 1

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean()) if arr.size else 0.0
    bw_saved = 1.0 - (tx_bytes / max(raw_bytes, 1))

    return {
        "model": detector.model_path.name,
        "size_mb": round(detector.model_path.stat().st_size / (1024.0 * 1024.0), 2),
        "units": len(items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "precision_ci95": list(_wilson_ci(tp, tp + fp)),
        "recall": round(rec, 4),
        "recall_ci95": list(_wilson_ci(tp, tp + fn)),
        "f1": round(f1, 4),
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2) if arr.size else 0.0,
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2) if arr.size else 0.0,
        "fps": round(1000.0 / max(mean_ms, 1e-3), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "triage_counts": triage_counts,
        "bandwidth_saved_ratio": round(float(bw_saved), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi ONNX FP32 vs INT8 Benchmark.")
    parser.add_argument("--workspace", type=Path, default=Path("./pi_bundle"))
    parser.add_argument("--track", choices=["aoi", "xray", "both"], default="both")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--drive-folder-url", type=str, default="")
    args = parser.parse_args()

    if args.drive_folder_url:
        import subprocess

        args.workspace.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["gdown", "--folder", args.drive_folder_url, "-O", str(args.workspace)],
            check=True,
        )

    clean_root = _unpack_if_needed(args.workspace / "datasets")
    onnx_dir = args.workspace / "models" / "onnx"
    if not onnx_dir.exists():
        raise FileNotFoundError(
            f"ONNX models folder not found at {onnx_dir}. Export or copy `models/onnx/` first."
        )

    results: list[dict[str, Any]] = []
    tracks = ["aoi", "xray"] if args.track == "both" else [args.track]

    for tr in tracks:
        if tr == "aoi":
            items = _load_aoi_test_items(clean_root)
            cands = sorted(onnx_dir.glob("*aoi*.onnx"))
            cls_factory = OnnxYoloEdgeDetector
        else:
            items = _load_xray_test_items(clean_root)
            cands = sorted(onnx_dir.glob("*xray*.onnx"))
            cls_factory = OnnxMultiLabelCamDetector

        print(f"\n[Pi Benchmark] Track={tr.upper()} | {len(items)} test images | models={[c.name for c in cands]}")
        for onnx_file in cands:
            det = cls_factory(onnx_file, threads=args.threads)
            res = _benchmark_detector(det, items)
            res["track"] = tr
            results.append(res)
            print(
                f"  -> {res['model']} ({res['size_mb']} MB): "
                f"P={res['precision']:.2%} R={res['recall']:.2%} F1={res['f1']:.2%} | "
                f"mean={res['latency_mean_ms']}ms p95={res['latency_p95_ms']}ms ({res['fps']} FPS) | "
                f"BW Saved={res['bandwidth_saved_ratio']:.2%}"
            )

    rep_dir = args.workspace / "reports_pi"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "pi_benchmark_report.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Raspberry Pi ONNX Edge Benchmark Report (FP32 vs INT8)\n",
        "| Track | Model | Size (MB) | Precision | Recall | F1 | Mean (ms) | P95 (ms) | FPS | Peak RSS (MB) | BW Saved |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['track'].upper()} | `{r['model']}` | {r['size_mb']} | "
            f"{r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | "
            f"{r['latency_mean_ms']} | {r['latency_p95_ms']} | {r['fps']} | "
            f"{r['peak_rss_mb']} | {r['bandwidth_saved_ratio']:.2%} |"
        )
    md_path = rep_dir / "pi_benchmark_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Pi Benchmark] Saved report -> {md_path}")


if __name__ == "__main__":
    main()

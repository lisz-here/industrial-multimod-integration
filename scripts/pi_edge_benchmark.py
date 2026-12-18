#!/usr/bin/env python3
"""Raspberry Pi Zero-PyTorch ONNX Edge Benchmark with multi-granularity metrics.

Outputs:
1. Overall Accuracy (Precision / Recall with 95% Wilson CI / F1) & FPS / Memory / Bandwidth
2. Stage-by-Stage Latency Breakdown (Image Decode, Preprocess, ONNX Infer, Postprocess, Triage+ROI Encode)
3. Per-Triage-Tier Breakdown (`OK`, `NG_CONFIDENT`, `UNCERTAIN` purity, leakage, and payload KB)
4. Per-Defect-Class Recall & Triage Routing Breakdown
5. Per-image trace CSV (`pi_per_image_metrics.csv`)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import platform
import resource
import sys
import tarfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
import yaml

from ind_multimod.edge.onnx_edge import NON_DEFECT_CLASSES, _canonicalize_defect_name
from ind_multimod.edge.triage import SmartTriageConfig, SmartTriageRouter

try:
    from ind_multimod.edge.onnx_edge import (
        OnnxMultiLabelCamDetector,
        OnnxYoloEdgeDetector,
    )
except ImportError:
    OnnxMultiLabelCamDetector = None  # type: ignore[assignment,misc]
    OnnxYoloEdgeDetector = None  # type: ignore[assignment,misc]

try:
    from ind_multimod.edge.ncnn_edge import (
        NcnnMultiLabelCamDetector,
        NcnnYoloEdgeDetector,
    )
except ImportError:
    NcnnMultiLabelCamDetector = None  # type: ignore[assignment,misc]
    NcnnYoloEdgeDetector = None  # type: ignore[assignment,misc]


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


def _load_aoi_test_items(clean_root: Path) -> list[tuple[Path, str, str]]:
    """Return list of `(img_path, gt_verdict, gt_primary_class)`."""
    ntust_dir = clean_root / "ntust_aoi"
    raw_yaml = yaml.safe_load((ntust_dir / "data.yaml").read_text(encoding="utf-8"))
    names = list(raw_yaml["names"])
    items: list[tuple[Path, str, str]] = []
    test_imgs = sorted((ntust_dir / "test" / "images").glob("*"))
    splits = ("test",) if len([p for p in test_imgs if not p.name.startswith(".")]) >= 30 else ("valid", "test")
    for sp in splits:
        for img_p in sorted((ntust_dir / sp / "images").glob("*")):
            if img_p.name.startswith("."):
                continue
            lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.txt"
            defects: list[str] = []
            if lbl_p.exists():
                for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if parts and parts[0].isdigit():
                        cname = names[int(parts[0])]
                        if cname.strip().lower() not in NON_DEFECT_CLASSES:
                            defects.append(_canonicalize_defect_name(cname))
            gt_v = "NG" if defects else "OK"
            gt_c = defects[0] if defects else "good"
            items.append((img_p, gt_v, gt_c))
    return items


def _load_xray_test_items(clean_root: Path) -> list[tuple[Path, str, str]]:
    """Return list of `(img_path, gt_verdict, gt_primary_class)`."""
    items: list[tuple[Path, str, str]] = []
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
                defects: list[str] = []
                for col, val in row_clean.items():
                    if col == "filename":
                        continue
                    canon = _canonicalize_defect_name(col)
                    if int(float(val or 0)) > 0 and canon not in NON_DEFECT_CLASSES:
                        defects.append(canon)
                gt_v = "NG" if defects else "OK"
                gt_c = defects[0] if defects else "good"
                items.append((img_p, gt_v, gt_c))
    return items


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
    }


def _benchmark_detector(
    track: str,
    detector: OnnxYoloEdgeDetector | OnnxMultiLabelCamDetector,
    items: list[tuple[Path, str, str]],
    warmup: int = 3,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    router = SmartTriageRouter(SmartTriageConfig(low_ratio_alpha=0.50, high_ratio_beta=1.22))

    if items:
        warm_img = Image.open(items[0][0]).convert("RGB")
        for _ in range(min(warmup, len(items))):
            detector.detect_timed(warm_img)

    t_decode, t_pre, t_infer, t_post, t_triage, t_total = [], [], [], [], [], []
    tp = fp = fn = tn = 0

    tier_stats: dict[str, dict[str, int]] = {
        "OK": {"count": 0, "gt_ok": 0, "gt_ng": 0, "raw_bytes": 0, "tx_bytes": 0},
        "NG_CONFIDENT": {"count": 0, "gt_ok": 0, "gt_ng": 0, "raw_bytes": 0, "tx_bytes": 0},
        "UNCERTAIN": {"count": 0, "gt_ok": 0, "gt_ng": 0, "raw_bytes": 0, "tx_bytes": 0},
    }
    cls_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "edge_ng": 0, "ng_conf": 0, "uncertain": 0, "ok_missed": 0}
    )
    per_image_rows: list[dict[str, Any]] = []

    for img_p, gt_v, gt_c in items:
        fsize = img_p.stat().st_size

        td0 = time.perf_counter()
        im = Image.open(img_p).convert("RGB")
        td1 = time.perf_counter()
        decode_ms = (td1 - td0) * 1000.0

        cands, tim = detector.detect_timed(im)

        tr0 = time.perf_counter()
        outcome = router.route(im, cands, anomaly=None)
        tx_b = 0
        if outcome.triage_level == "NG_CONFIDENT":
            for crop in outcome.roi_crops:
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=88)
                tx_b += len(buf.getvalue())
        elif outcome.triage_level == "UNCERTAIN":
            tx_b += fsize
        tr1 = time.perf_counter()
        triage_ms = (tr1 - tr0) * 1000.0
        total_ms = decode_ms + tim["preprocess_ms"] + tim["infer_ms"] + tim["postprocess_ms"] + triage_ms

        t_decode.append(decode_ms)
        t_pre.append(tim["preprocess_ms"])
        t_infer.append(tim["infer_ms"])
        t_post.append(tim["postprocess_ms"])
        t_triage.append(triage_ms)
        t_total.append(total_ms)

        ts = tier_stats[outcome.triage_level]
        ts["count"] += 1
        ts["gt_ok" if gt_v == "OK" else "gt_ng"] += 1
        ts["raw_bytes"] += fsize
        ts["tx_bytes"] += tx_b

        pred_v = outcome.edge_verdict
        if gt_v == "NG" and pred_v == "NG":
            tp += 1
        elif gt_v == "OK" and pred_v == "NG":
            fp += 1
        elif gt_v == "NG" and pred_v == "OK":
            fn += 1
        else:
            tn += 1

        cs = cls_stats[gt_c]
        cs["total"] += 1
        if pred_v == "NG":
            cs["edge_ng"] += 1
        if outcome.triage_level == "NG_CONFIDENT":
            cs["ng_conf"] += 1
        elif outcome.triage_level == "UNCERTAIN":
            cs["uncertain"] += 1
        else:
            cs["ok_missed"] += 1

        per_image_rows.append(
            {
                "track": track.upper(),
                "model": detector.model_path.name,
                "filename": img_p.name,
                "gt_verdict": gt_v,
                "gt_class": gt_c,
                "edge_verdict": pred_v,
                "top_pred_class": outcome.top_defect_class,
                "top_score": outcome.top_defect_score,
                "triage_level": outcome.triage_level,
                "decode_ms": round(decode_ms, 2),
                "preprocess_ms": round(tim["preprocess_ms"], 2),
                "infer_ms": round(tim["infer_ms"], 2),
                "postprocess_ms": round(tim["postprocess_ms"], 2),
                "triage_encode_ms": round(triage_ms, 2),
                "total_ms": round(total_ms, 2),
                "raw_bytes": fsize,
                "tx_bytes": tx_b,
            }
        )

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    total_raw = sum(v["raw_bytes"] for v in tier_stats.values())
    total_tx = sum(v["tx_bytes"] for v in tier_stats.values())
    tot_st = _stats(t_total)

    stage_breakdown = {
        "decode": _stats(t_decode),
        "preprocess": _stats(t_pre),
        "onnx_infer": _stats(t_infer),
        "postprocess": _stats(t_post),
        "triage_encode": _stats(t_triage),
        "end_to_end": tot_st,
    }

    tier_summary = {}
    for lvl, v in tier_stats.items():
        cnt = v["count"]
        r_kb = v["raw_bytes"] / 1024.0
        t_kb = v["tx_bytes"] / 1024.0
        tier_summary[lvl] = {
            "count": cnt,
            "share_pct": round(100.0 * cnt / max(len(items), 1), 1),
            "gt_ok": v["gt_ok"],
            "gt_ng": v["gt_ng"],
            "purity_pct": round(
                100.0 * (v["gt_ok"] if lvl == "OK" else v["gt_ng"]) / max(cnt, 1), 1
            ),
            "raw_kb": round(r_kb, 1),
            "tx_kb": round(t_kb, 1),
            "saved_pct": round(100.0 * (1.0 - t_kb / max(r_kb, 1e-6)), 1) if r_kb > 0 else 0.0,
        }

    per_class = {}
    for cname, cs in sorted(cls_stats.items(), key=lambda kv: -kv[1]["total"]):
        tot = cs["total"]
        per_class[cname] = {
            "total": tot,
            "edge_ng": cs["edge_ng"],
            "recall_or_fp_pct": round(100.0 * cs["edge_ng"] / max(tot, 1), 1),
            "ng_conf": cs["ng_conf"],
            "uncertain": cs["uncertain"],
            "ok_pass": cs["ok_missed"],
        }

    size_bytes = getattr(
        detector,
        "size_bytes",
        detector.model_path.stat().st_size if detector.model_path.is_file() else 0,
    )
    summary = {
        "track": track.upper(),
        "model": detector.model_path.name,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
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
        "fps_end_to_end": round(1000.0 / max(tot_st["mean"], 1e-3), 2),
        "fps_infer_only": round(1000.0 / max(stage_breakdown["onnx_infer"]["mean"], 1e-3), 2),
        "peak_rss_mb": _peak_rss_mb(),
        "total_raw_kb": round(total_raw / 1024.0, 1),
        "total_tx_kb": round(total_tx / 1024.0, 1),
        "bandwidth_saved_ratio": round(1.0 - (total_tx / max(total_raw, 1)), 4),
        "stages": stage_breakdown,
        "tiers": tier_summary,
        "per_class": per_class,
    }
    return summary, per_image_rows


def _render_markdown_report(results: list[dict[str, Any]], threads: int) -> str:
    lines = [
        "# 树莓派 / 边缘端 NCNN 多粒度压测报告\n",
        f"- 运行平台：`{platform.platform()}` (`{platform.machine()}`)，Threads = `{threads}`\n",
        "## 1. 模型总览（精度 + 端到端性能 + 带宽节省）\n",
        "| Track | Model | Size (MB) | Precision (95% CI) | Recall (95% CI) | F1 | E2E Mean / P95 (ms) | E2E FPS | Infer-Only FPS | Peak RSS (MB) | BW Saved |",
        "|:---|:---|---:|:---|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        pci, rci = r["precision_ci95"], r["recall_ci95"]
        e2e = r["stages"]["end_to_end"]
        lines.append(
            f"| {r['track']} | `{r['model']}` | {r['size_mb']} | "
            f"{r['precision']:.2%} `[{pci[0]:.1%},{pci[1]:.1%}]` | "
            f"{r['recall']:.2%} `[{rci[0]:.1%},{rci[1]:.1%}]` | **{r['f1']:.2%}** | "
            f"{e2e['mean']} / {e2e['p95']} | {r['fps_end_to_end']} | {r['fps_infer_only']} | "
            f"{r['peak_rss_mb']} | {r['bandwidth_saved_ratio']:.2%} |"
        )

    lines.append("\n## 2. 单帧分阶段耗时拆解（Stage-by-Stage Latency Breakdown）\n")
    lines.append(
        "| Model | Decode (ms) | Preprocess (ms) | Infer (ms) | Postprocess (ms) | Triage+Encode (ms) | E2E Total (ms) | Infer Share |"
    )
    lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        st = r["stages"]
        tot_m = max(st["end_to_end"]["mean"], 1e-6)
        inf_share = 100.0 * st["onnx_infer"]["mean"] / tot_m
        lines.append(
            f"| `{r['model']}` | "
            f"{st['decode']['mean']} (p95 {st['decode']['p95']}) | "
            f"{st['preprocess']['mean']} (p95 {st['preprocess']['p95']}) | "
            f"**{st['onnx_infer']['mean']}** (p95 {st['onnx_infer']['p95']}) | "
            f"{st['postprocess']['mean']} | "
            f"{st['triage_encode']['mean']} | "
            f"**{st['end_to_end']['mean']}** (p99 {st['end_to_end']['p99']}) | {inf_share:.1f}% |"
        )

    lines.append("\n## 3. 三级分流逐级纯度与流量明细（Tier-Level Purity & Bandwidth）\n")
    for r in results:
        lines.append(f"### `{r['model']}` (n={r['units']}, Raw={r['total_raw_kb']} KB -> Uploaded={r['total_tx_kb']} KB)")
        lines.append("| Triage Tier | Units (Share) | GT OK | GT NG | Tier Purity | Raw (KB) | Uploaded (KB) | Tier BW Saved |")
        lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|")
        for lvl in ("OK", "NG_CONFIDENT", "UNCERTAIN"):
            t = r["tiers"][lvl]
            lines.append(
                f"| `{lvl}` | {t['count']} ({t['share_pct']}%) | {t['gt_ok']} | {t['gt_ng']} | "
                f"{t['purity_pct']}% | {t['raw_kb']} | {t['tx_kb']} | {t['saved_pct']}% |"
            )
        lines.append("")

    lines.append("## 4. 按具体缺陷类别的边缘检出率与分流去向（Per-Class Breakdown）\n")
    for r in results:
        lines.append(f"### `{r['model']}`")
        lines.append("| Ground-Truth Class | Total | Edge NG | Edge Rate (%) | -> NG_CONFIDENT | -> UNCERTAIN | -> OK (Pass/Miss) |")
        lines.append("|:---|---:|---:|---:|---:|---:|---:|")
        for cname, cs in r["per_class"].items():
            lines.append(
                f"| `{cname}` | {cs['total']} | {cs['edge_ng']} | {cs['recall_or_fp_pct']}% | "
                f"{cs['ng_conf']} | {cs['uncertain']} | {cs['ok_pass']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi Multi-Granularity ONNX Benchmark.")
    parser.add_argument("--workspace", type=Path, default=Path("./pi_bundle"))
    parser.add_argument("--track", choices=["aoi", "xray", "both"], default="both")
    parser.add_argument(
        "--backend",
        choices=["ncnn", "onnx", "all"],
        default="ncnn",
        help="Edge inference backend to benchmark (default: ncnn).",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Optional suffix for report filenames (default: <track>_YYYYMMDD_HHMMSS so reports never overwrite).",
    )
    args = parser.parse_args()

    clean_root = _unpack_if_needed(args.workspace / "datasets")
    onnx_dir = args.workspace / "models" / "onnx"
    ncnn_dir = args.workspace / "models" / "ncnn"

    results: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    tracks = ["aoi", "xray"] if args.track == "both" else [args.track]

    for tr in tracks:
        model_specs: list[tuple[Any, Path]] = []
        if tr == "aoi":
            items = _load_aoi_test_items(clean_root)
            if args.backend in ("onnx", "all") and OnnxYoloEdgeDetector is not None and onnx_dir.exists():
                model_specs.extend(
                    (OnnxYoloEdgeDetector, p) for p in sorted(onnx_dir.glob("*aoi*.onnx"))
                )
            if args.backend in ("ncnn", "all") and NcnnYoloEdgeDetector is not None and ncnn_dir.exists():
                model_specs.extend(
                    (NcnnYoloEdgeDetector, d)
                    for d in sorted(ncnn_dir.glob("*aoi*"))
                    if d.is_dir()
                )
        else:
            items = _load_xray_test_items(clean_root)
            if args.backend in ("onnx", "all") and OnnxMultiLabelCamDetector is not None and onnx_dir.exists():
                model_specs.extend(
                    (OnnxMultiLabelCamDetector, p) for p in sorted(onnx_dir.glob("*xray*.onnx"))
                )
            if args.backend in ("ncnn", "all") and NcnnMultiLabelCamDetector is not None and ncnn_dir.exists():
                model_specs.extend(
                    (NcnnMultiLabelCamDetector, d)
                    for d in sorted(ncnn_dir.glob("*xray*"))
                    if d.is_dir()
                )

        print(f"\n[Pi Benchmark] Track={tr.upper()} | {len(items)} test images | models={[p.name for _, p in model_specs]}")
        for cls_factory, model_file in model_specs:
            det = cls_factory(model_file, threads=args.threads)
            res, rows = _benchmark_detector(tr, det, items)
            results.append(res)
            all_rows.extend(rows)
            st = res["stages"]
            print(
                f"  -> {res['model']} ({res['size_mb']} MB): "
                f"P={res['precision']:.2%} R={res['recall']:.2%} F1={res['f1']:.2%} | "
                f"E2E={st['end_to_end']['mean']}ms (Infer={st['onnx_infer']['mean']}ms, "
                f"Decode={st['decode']['mean']}ms, Pre={st['preprocess']['mean']}ms) | "
                f"BW Saved={res['bandwidth_saved_ratio']:.2%}"
            )

    rep_dir = args.workspace / "reports_pi"
    rep_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.tag.strip() or f"{args.track}_{time.strftime('%Y%m%d_%H%M%S')}"
    (rep_dir / f"pi_benchmark_report_{suffix}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = rep_dir / f"pi_benchmark_report_{suffix}.md"
    md_path.write_text(_render_markdown_report(results, threads=args.threads), encoding="utf-8")

    csv_path = rep_dir / f"pi_per_image_metrics_{suffix}.csv"
    if all_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\n[Pi Benchmark] Saved multi-granularity report -> {md_path}")
    print(f"[Pi Benchmark] Saved per-image CSV trace       -> {csv_path}")


if __name__ == "__main__":
    main()

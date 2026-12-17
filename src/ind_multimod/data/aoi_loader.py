"""Load public Optical AOI wire-bond reference samples and Roboflow AOI/X-Ray datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

GH_WIREBOND_SAMPLES_RAW = "https://raw.githubusercontent.com/Avishek2410/bondsight/main"

OPTICAL_AOI_SAMPLE_FILES: tuple[tuple[str, str, str], ...] = (
    ("samples/good.png", "OK", "good"),
    ("samples/broken_wire.png", "NG", "broken_wire"),
    ("samples/lifted_ball.png", "NG", "lifted_ball"),
    ("samples/lifted_stitch.png", "NG", "lifted_stitch"),
    ("samples/missing_wire.png", "NG", "missing_wire"),
    ("samples/off_center_ball.png", "NG", "off_center_ball"),
    ("samples/sagging_loop.png", "NG", "sagging_loop"),
    ("samples/wire_short.png", "NG", "wire_short"),
    ("samples/wire_sweep.png", "NG", "wire_sweep"),
)

ROBOFLOW_WIREBOND_DATASETS: dict[str, dict[str, Any]] = {
    # Phase 1A Optical AOI public datasets (CC BY 4.0)
    "ntust_aoi": {
        "stage": "1A_AOI_OPTICAL",
        "workspace": "national-taiwan-university-of-science-and-technology-l3dyy",
        "project": "wire-bonding-yaaxf",
        "version": 9,
        "images": 113,
    },
    "whu_mems_aoi": {
        "stage": "1A_AOI_OPTICAL",
        "workspace": "whurobotics",
        "project": "mems_60_onetypeonebox",
        "version": 1,
        "images": 61,
    },
    "m11_13_wirebonded_aoi": {
        "stage": "1A_AOI_OPTICAL",
        "workspace": "my-own-nggxn",
        "project": "m11-12-13-wire-bonded",
        "version": 1,
        "images": 294,
    },
    # Phase 1B Post-Molding X-Ray AXI public datasets (CC BY 4.0, 842 images total)
    "wire_xray_v1": {
        "stage": "1B_AXI_XRAY",
        "workspace": "wire-xray",
        "project": "wire-x-ray",
        "version": 1,
        "images": 500,
    },
    "wire_xray_2_v4": {
        "stage": "1B_AXI_XRAY",
        "workspace": "wire-xray-2",
        "project": "wire-x-ray-48l",
        "version": 4,
        "images": 342,
    },
}


def _download_file(url: str, target: Path, timeout: float = 120.0) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 64:
        return target
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            tmp = target.with_suffix(target.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)
            tmp.rename(target)
    return target


def ensure_optical_aoi_samples(dataset_dir: str | Path) -> list[dict[str, str]]:
    """Download curated MIT-licensed Optical AOI wire-bond reference images for instant setup."""
    raw_dir = Path(dataset_dir) / "optical_aoi_refs"
    manifest: list[dict[str, str]] = []
    for rel_path, verdict, cls_name in OPTICAL_AOI_SAMPLE_FILES:
        fname = Path(rel_path).name
        local_path = _download_file(
            f"{GH_WIREBOND_SAMPLES_RAW}/{rel_path}", raw_dir / fname
        )
        manifest.append(
            {
                "image_path": str(local_path),
                "image_name": fname,
                "ground_truth_verdict": verdict,
                "ground_truth_class": cls_name,
            }
        )
    return manifest


def download_roboflow_wirebond_dataset(
    dataset_key: str,
    api_key: str,
    target_dir: str | Path,
    export_format: str = "yolov8",
) -> Path:
    """Download any registered Optical AOI (Phase 1A) or X-Ray AXI (Phase 1B) Roboflow dataset."""
    if dataset_key not in ROBOFLOW_WIREBOND_DATASETS:
        raise KeyError(
            f"Unknown dataset_key={dataset_key!r}. Valid keys: {list(ROBOFLOW_WIREBOND_DATASETS)}"
        )
    try:
        from roboflow import Roboflow  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Install `pip install roboflow` to pull Roboflow datasets.") from exc

    spec = ROBOFLOW_WIREBOND_DATASETS[dataset_key]
    dest = Path(target_dir) / dataset_key
    dest.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(spec["workspace"]).project(spec["project"])
    project.version(spec["version"]).download(export_format, location=str(dest))
    return dest


def _inject_pad_glare(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulate realistic metallic bond-pad specular glare / epoxy highlight on a good unit."""
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    cx = int(rng.uniform(0.22, 0.78) * w)
    cy = int(rng.uniform(0.22, 0.78) * h)
    rx = max(8, int(w * rng.uniform(0.025, 0.045)))
    ry = max(5, int(h * rng.uniform(0.015, 0.030)))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(252, 250, 235))
    return ImageEnhance.Contrast(canvas).enhance(1.06)


def _inject_unseen_die_contamination(
    img: Image.Image, rng: np.random.Generator
) -> Image.Image:
    """Simulate an unseen foreign particle / die surface scratch outside the 8 wire classes."""
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    cx = int(rng.uniform(0.36, 0.64) * w)
    cy = int(rng.uniform(0.36, 0.64) * h)
    r = max(14, int(min(w, h) * 0.048))
    # High-contrast foreign particle cluster + radial die scratch
    draw.polygon(
        [
            (cx - r, cy - r // 2),
            (cx + r // 2, cy - r),
            (cx + r, cy + r // 3),
            (cx - r // 3, cy + r),
        ],
        fill=(18, 22, 28),
        outline=(235, 190, 60),
    )
    draw.line([(cx - r * 2, cy - r), (cx + r * 2, cy + r)], fill=(245, 245, 245), width=3)
    return canvas


def _apply_optical_jitter(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Mild realistic microscope illumination jitter across leadframe units."""
    out = img.convert("RGB")
    b_factor = float(rng.uniform(0.95, 1.05))
    c_factor = float(rng.uniform(0.96, 1.04))
    out = ImageEnhance.Brightness(out).enhance(b_factor)
    out = ImageEnhance.Contrast(out).enhance(c_factor)
    return out


def build_stage1a_validation_strip(
    base_samples: list[dict[str, str]],
    output_dir: str | Path,
    total_units: int = 72,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Construct a reproducible 72-unit Optical AOI production strip benchmark on Drive.

    Combines real BondSight optical wire-bond samples across 3 Wire Bonder machines:
    - BONDER-01: Nominal baseline (mostly clean OK units + occasional Pad Specular Glare)
    - BONDER-02: Capillary wear & USG drop regime (elevated `lifted_stitch` & `off_center_ball`)
    - BONDER-03: Thermal/airflow disturbance regime (elevated `wire_sweep`, `broken_wire`,
      plus a few unseen `die_contamination` foreign-particle units for PatchCore + VLM testing)
    """
    out_root = Path(output_dir) / "validation_strip_72"
    good_ref_dir = Path(output_dir) / "fewshot_good_refs"
    out_root.mkdir(parents=True, exist_ok=True)
    good_ref_dir.mkdir(parents=True, exist_ok=True)

    by_cls = {item["ground_truth_class"]: Path(item["image_path"]) for item in base_samples}
    good_img = Image.open(by_cls["good"]).convert("RGB")
    rng = np.random.default_rng(seed)

    # Save 12 few-shot good reference images (with subtle microscope lighting variation)
    good_ref_paths: list[Path] = []
    for i in range(12):
        ref_im = _apply_optical_jitter(good_img, rng)
        rp = good_ref_dir / f"good_ref_{i:02d}.png"
        ref_im.save(rp)
        good_ref_paths.append(rp)

    bonders = ("BONDER-01", "BONDER-02", "BONDER-03")
    units_manifest: list[dict[str, Any]] = []

    for idx in range(total_units):
        unit_id = f"WB-U{idx + 1:04d}"
        strip_id = f"STRIP-{(idx // 12) + 1:02d}"
        bonder_id = bonders[(idx // 4) % 3]
        regime = "nominal"
        perturbation = "clean"

        if bonder_id == "BONDER-01":
            # Healthy machine: ~83% clean good, ~12% pad specular glare (false alarm test), ~5% random defect
            roll = rng.random()
            if roll < 0.80:
                src_cls, verdict = "good", "OK"
                im = _apply_optical_jitter(good_img, rng)
            elif roll < 0.93:
                src_cls, verdict = "good", "OK"
                perturbation = "pad_specular_glare"
                im = _inject_pad_glare(good_img, rng)
            else:
                src_cls, verdict = "missing_wire", "NG"
                im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)

        elif bonder_id == "BONDER-02":
            # Capillary life exhaustion in second half of production run
            progress = idx / max(total_units - 1, 1)
            if progress >= 0.35:
                regime = "capillary_wear_usg_drop"
                roll = rng.random()
                if roll < 0.42:
                    src_cls, verdict = "lifted_stitch", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                elif roll < 0.65:
                    src_cls, verdict = "off_center_ball", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                elif roll < 0.80:
                    src_cls, verdict = "lifted_ball", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(good_img, rng)
            else:
                src_cls, verdict = "good", "OK"
                im = _apply_optical_jitter(good_img, rng)

        else:  # BONDER-03
            progress = idx / max(total_units - 1, 1)
            if progress >= 0.45:
                regime = "stage_thermal_airflow_drift"
                roll = rng.random()
                if roll < 0.32:
                    src_cls, verdict = "wire_sweep", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                elif roll < 0.52:
                    src_cls, verdict = "sagging_loop", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                elif roll < 0.68:
                    src_cls, verdict = "broken_wire", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                elif roll < 0.84:
                    # Unseen defect outside the 8 wire classes!
                    src_cls, verdict = "die_surface_contamination", "NG"
                    perturbation = "unseen_die_contamination"
                    im = _inject_unseen_die_contamination(good_img, rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(good_img, rng)
            else:
                if rng.random() < 0.12:
                    src_cls, verdict = "wire_short", "NG"
                    im = _apply_optical_jitter(Image.open(by_cls[src_cls]), rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(good_img, rng)

        unit_img_path = out_root / f"{unit_id}.png"
        im.save(unit_img_path)
        units_manifest.append(
            {
                "unit_id": unit_id,
                "strip_id": strip_id,
                "bonder_id": bonder_id,
                "regime": regime,
                "perturbation_tag": perturbation,
                "image_path": str(unit_img_path),
                "image_name": unit_img_path.name,
                "ground_truth_verdict": verdict,
                "ground_truth_class": src_cls,
            }
        )

    manifest_path = Path(output_dir) / "stage1a_strip_manifest.json"
    manifest_path.write_text(
        json.dumps(units_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return units_manifest, good_ref_paths

"""Load and persist Optical AOI wire-bond samples and Roboflow AOI/X-Ray datasets on Google Drive."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

GH_WIREBOND_SAMPLES_RAW = "https://raw.githubusercontent.com/Avishek2410/bondsight/main"

# Support set reference micrographs (MIT License)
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

# Held-out distinct variant micrographs for realistic strip evaluation (MIT License)
OPTICAL_AOI_VARIANT_FILES: tuple[tuple[str, str, str], ...] = (
    ("samples/variants/broken_wire.jpg", "NG", "broken_wire"),
    ("samples/variants/lifted_ball.jpg", "NG", "lifted_ball"),
    ("samples/variants/lifted_stitch.jpg", "NG", "lifted_stitch"),
    ("samples/variants/missing_wire.jpg", "NG", "missing_wire"),
    ("samples/variants/mould_flow_sweep.jpg", "NG", "wire_sweep"),
    ("samples/variants/off_center_ball.jpg", "NG", "off_center_ball"),
    ("samples/variants/repetitive_wire3.jpg", "OK", "good"),
    ("samples/variants/sagging_loop.jpg", "NG", "sagging_loop"),
    ("samples/variants/wire_short.jpg", "NG", "wire_short"),
    ("samples/variants/wire_sweep.jpg", "NG", "wire_sweep"),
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

BUNDLE_FILENAME = "stage1a_aoi_dataset_bundle.tar.gz"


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


def unpack_drive_dataset_bundle_if_needed(datasets_root: str | Path) -> bool:
    """If `stage1a_aoi_dataset_bundle.tar.gz` was pre-uploaded to Drive, unpack once locally on Drive."""
    root = Path(datasets_root)
    manifest_file = root / "stage1a_aoi" / "stage1a_strip_manifest.json"
    bundle_file = root / BUNDLE_FILENAME
    if manifest_file.exists():
        return True
    if bundle_file.exists():
        print(f"[DriveData] Unpacking pre-uploaded Drive dataset bundle: {bundle_file}")
        with tarfile.open(bundle_file, "r:gz") as tar:
            tar.extractall(path=root)
        return manifest_file.exists()
    return False


def resolve_manifest_image_path(dataset_dir: str | Path, item: dict[str, Any]) -> Path:
    """Resolve portable relative image path across Mac and Google Colab Drive mounts."""
    base = Path(dataset_dir)
    rel = item.get("rel_image_path")
    if rel:
        candidate = base / str(rel)
        if candidate.exists():
            return candidate
    raw_p = Path(str(item["image_path"]))
    if raw_p.exists():
        return raw_p
    return base / "validation_strip_72" / str(item["image_name"])


def ensure_optical_aoi_samples(dataset_dir: str | Path) -> list[dict[str, str]]:
    """Ensure Optical AOI support & held-out variant micrographs exist in Drive."""
    ds_root = Path(dataset_dir)
    ref_dir = ds_root / "optical_aoi_refs"
    var_dir = ds_root / "optical_aoi_variants"
    manifest: list[dict[str, str]] = []

    for rel_path, verdict, cls_name in OPTICAL_AOI_SAMPLE_FILES:
        fname = Path(rel_path).name
        local_path = _download_file(
            f"{GH_WIREBOND_SAMPLES_RAW}/{rel_path}", ref_dir / fname
        )
        manifest.append(
            {
                "split": "support",
                "rel_image_path": f"optical_aoi_refs/{fname}",
                "image_path": str(local_path),
                "image_name": fname,
                "ground_truth_verdict": verdict,
                "ground_truth_class": cls_name,
            }
        )

    for rel_path, verdict, cls_name in OPTICAL_AOI_VARIANT_FILES:
        fname = Path(rel_path).name
        local_path = _download_file(
            f"{GH_WIREBOND_SAMPLES_RAW}/{rel_path}", var_dir / fname
        )
        manifest.append(
            {
                "split": "variant",
                "rel_image_path": f"optical_aoi_variants/{fname}",
                "image_path": str(local_path),
                "image_name": fname,
                "ground_truth_verdict": verdict,
                "ground_truth_class": cls_name,
            }
        )
    return manifest


def load_cached_support_samples(dataset_dir: str | Path) -> list[dict[str, str]]:
    """Read already-persisted support samples from Drive without network access."""
    ds_root = Path(dataset_dir)
    ref_dir = ds_root / "optical_aoi_refs"
    items: list[dict[str, str]] = []
    for rel_path, verdict, cls_name in OPTICAL_AOI_SAMPLE_FILES:
        fname = Path(rel_path).name
        p = ref_dir / fname
        if p.exists():
            items.append(
                {
                    "split": "support",
                    "rel_image_path": f"optical_aoi_refs/{fname}",
                    "image_path": str(p),
                    "image_name": fname,
                    "ground_truth_verdict": verdict,
                    "ground_truth_class": cls_name,
                }
            )
    return items


CLEAN_ROBOFLOW_BUNDLE = "roboflow_clean_wirebond_bundle.tar.gz"


def unpack_clean_roboflow_bundle_if_needed(datasets_root: str | Path) -> Path | None:
    """If `roboflow_clean_wirebond_bundle.tar.gz` is in Drive `datasets/`, unpack once."""
    root = Path(datasets_root)
    clean_dir = root / "roboflow_clean"
    bundle = root / CLEAN_ROBOFLOW_BUNDLE
    if (clean_dir / "wire_xray_v1" / "data.yaml").exists():
        return clean_dir
    if bundle.exists():
        print(f"[DriveData] Unpacking pre-uploaded clean Roboflow datasets: {bundle}")
        with tarfile.open(bundle, "r:gz") as tar:
            tar.extractall(path=root)
        return clean_dir if clean_dir.exists() else None
    return None


def download_roboflow_wirebond_dataset(
    dataset_key: str,
    api_key: str,
    target_dir: str | Path,
    export_format: str = "yolov8",
    force: bool = False,
) -> Path:
    """Download Roboflow Optical AOI (1A) or X-Ray (1B) dataset via lightweight REST + zipfile."""
    import io
    import zipfile

    if dataset_key not in ROBOFLOW_WIREBOND_DATASETS:
        raise KeyError(
            f"Unknown dataset_key={dataset_key!r}. Valid keys: {list(ROBOFLOW_WIREBOND_DATASETS)}"
        )
    dest = Path(target_dir) / dataset_key
    if not force and (dest / "data.yaml").exists():
        print(f"[DriveData] Reusing persisted Roboflow dataset on Drive: {dest}")
        return dest

    spec = ROBOFLOW_WIREBOND_DATASETS[dataset_key]
    ws, proj, ver = spec["workspace"], spec["project"], spec["version"]
    meta_url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/{export_format}?api_key={api_key}"

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        r = client.get(meta_url)
        r.raise_for_status()
        link = r.json().get("export", {}).get("link")
        if not link:
            raise RuntimeError(f"Roboflow export link missing for {dataset_key}: {r.text[:240]}")
        zr = client.get(link)
        zr.raise_for_status()
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(zr.content)) as zf:
            zf.extractall(dest)
    return dest


def _inject_pad_glare(img: Image.Image, rng: np.random.Generator) -> Image.Image:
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
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)
    cx = int(rng.uniform(0.36, 0.64) * w)
    cy = int(rng.uniform(0.36, 0.64) * h)
    r = max(14, int(min(w, h) * 0.048))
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
    draw.line(
        [(cx - r * 2, cy - r), (cx + r * 2, cy + r)], fill=(245, 245, 245), width=3
    )
    return canvas


def _apply_optical_jitter(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    out = img.convert("RGB")
    b_factor = float(rng.uniform(0.95, 1.05))
    c_factor = float(rng.uniform(0.96, 1.04))
    out = ImageEnhance.Brightness(out).enhance(b_factor)
    return ImageEnhance.Contrast(out).enhance(c_factor)


def build_stage1a_validation_strip(
    base_samples: list[dict[str, str]],
    output_dir: str | Path,
    total_units: int = 72,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Construct a portable 72-unit Optical AOI production strip benchmark persisted on Drive."""
    ds_root = Path(output_dir)
    out_root = ds_root / "validation_strip_72"
    good_ref_dir = ds_root / "fewshot_good_refs"
    out_root.mkdir(parents=True, exist_ok=True)
    good_ref_dir.mkdir(parents=True, exist_ok=True)

    # Prefer held-out `variant` micrographs for evaluation queries when available, falling back to support
    support_by_cls: dict[str, Path] = {}
    query_pool_by_cls: dict[str, list[Path]] = {}
    for item in base_samples:
        cls_name = item["ground_truth_class"]
        p = Path(item["image_path"])
        if item.get("split") != "variant":
            support_by_cls[cls_name] = p
        query_pool_by_cls.setdefault(cls_name, []).append(p)

    def _pick_query_img(cls_name: str, rng_obj: np.random.Generator) -> Image.Image:
        candidates = query_pool_by_cls.get(cls_name) or [support_by_cls[cls_name]]
        # Prefer variant image if multiple exist
        variants_only = [p for p in candidates if "variants" in p.parts]
        pool = variants_only if variants_only else candidates
        chosen = pool[int(rng_obj.integers(0, len(pool)))]
        return Image.open(chosen).convert("RGB")

    good_support_img = Image.open(support_by_cls["good"]).convert("RGB")
    all_good_templates = [
        Image.open(p).convert("RGB")
        for p in query_pool_by_cls.get("good", [support_by_cls["good"]])
    ]
    rng = np.random.default_rng(seed)

    good_ref_paths: list[Path] = []
    for i in range(12):
        tmpl = all_good_templates[i % len(all_good_templates)]
        ref_im = _apply_optical_jitter(tmpl, rng)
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
            roll = rng.random()
            if roll < 0.80:
                src_cls, verdict = "good", "OK"
                im = _apply_optical_jitter(_pick_query_img("good", rng), rng)
            elif roll < 0.93:
                src_cls, verdict = "good", "OK"
                perturbation = "pad_specular_glare"
                im = _inject_pad_glare(good_support_img, rng)
            else:
                src_cls, verdict = "missing_wire", "NG"
                im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)

        elif bonder_id == "BONDER-02":
            progress = idx / max(total_units - 1, 1)
            if progress >= 0.35:
                regime = "capillary_wear_usg_drop"
                roll = rng.random()
                if roll < 0.42:
                    src_cls, verdict = "lifted_stitch", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                elif roll < 0.65:
                    src_cls, verdict = "off_center_ball", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                elif roll < 0.80:
                    src_cls, verdict = "lifted_ball", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(_pick_query_img("good", rng), rng)
            else:
                src_cls, verdict = "good", "OK"
                im = _apply_optical_jitter(_pick_query_img("good", rng), rng)

        else:  # BONDER-03
            progress = idx / max(total_units - 1, 1)
            if progress >= 0.45:
                regime = "stage_thermal_airflow_drift"
                roll = rng.random()
                if roll < 0.32:
                    src_cls, verdict = "wire_sweep", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                elif roll < 0.52:
                    src_cls, verdict = "sagging_loop", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                elif roll < 0.68:
                    src_cls, verdict = "broken_wire", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                elif roll < 0.84:
                    src_cls, verdict = "die_surface_contamination", "NG"
                    perturbation = "unseen_die_contamination"
                    im = _inject_unseen_die_contamination(good_support_img, rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(_pick_query_img("good", rng), rng)
            else:
                if rng.random() < 0.12:
                    src_cls, verdict = "wire_short", "NG"
                    im = _apply_optical_jitter(_pick_query_img(src_cls, rng), rng)
                else:
                    src_cls, verdict = "good", "OK"
                    im = _apply_optical_jitter(_pick_query_img("good", rng), rng)

        rel_img = f"validation_strip_72/{unit_id}.png"
        unit_img_path = ds_root / rel_img
        im.save(unit_img_path)
        units_manifest.append(
            {
                "unit_id": unit_id,
                "strip_id": strip_id,
                "bonder_id": bonder_id,
                "regime": regime,
                "perturbation_tag": perturbation,
                "rel_image_path": rel_img,
                "image_path": str(unit_img_path),
                "image_name": unit_img_path.name,
                "ground_truth_verdict": verdict,
                "ground_truth_class": src_cls,
            }
        )

    manifest_path = ds_root / "stage1a_strip_manifest.json"
    manifest_path.write_text(
        json.dumps(units_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return units_manifest, good_ref_paths

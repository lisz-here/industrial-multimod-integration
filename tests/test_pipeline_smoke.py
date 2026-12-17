"""End-to-end pure-PyTorch smoke test for the Semiconductor Wire Bonding pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ind_multimod.analytics import WireBondAnalyticsEngine
from ind_multimod.bus import DriveFileBus
from ind_multimod.data.aoi_loader import build_stage1a_validation_strip
from ind_multimod.data.telemetry_synth import synthesize_stage1a_telemetry
from ind_multimod.edge import (
    DebugVisualStore,
    PyTorchFewShotPrototypeDetector,
    PyTorchMultiLabelCamDetector,
    SmartTriageConfig,
    SmartTriageRouter,
    TorchvisionPatchCoreChecker,
)
from ind_multimod.schemas import InspectionEvent
from ind_multimod.vlm import HeuristicMockVLMProvider, WireBondVLMReviewer
from ind_multimod.vlm.reviewer import build_micro_roi_vlm_view


def _make_synthetic_wirebond_refs(ref_dir: Path) -> list[dict[str, str]]:
    """Create deterministic synthetic wire-bond micrographs for fast offline testing."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    classes = (
        "good",
        "broken_wire",
        "lifted_ball",
        "lifted_stitch",
        "missing_wire",
        "off_center_ball",
        "sagging_loop",
        "wire_short",
        "wire_sweep",
    )
    manifest: list[dict[str, str]] = []
    for idx, cls_name in enumerate(classes):
        im = Image.new("RGB", (320, 320), color=(48, 54, 62))
        draw = ImageDraw.Draw(im)
        # Die body + standard gold wires
        draw.rectangle([90, 90, 230, 230], fill=(72, 82, 92), outline=(140, 150, 160))
        for y in (115, 160, 205):
            draw.line([(30, y), (95, y)], fill=(218, 185, 70), width=3)
            draw.line([(225, y), (290, y)], fill=(218, 185, 70), width=3)

        if cls_name != "good":
            # Distinct visual defect signature per class
            ox = 45 + (idx * 23) % 190
            oy = 55 + (idx * 37) % 190
            draw.rectangle([ox, oy, ox + 36, oy + 26], fill=(230, 65, 55))

        out = ref_dir / f"{cls_name}.png"
        im.save(out)
        manifest.append(
            {
                "image_path": str(out),
                "image_name": out.name,
                "ground_truth_verdict": "OK" if cls_name == "good" else "NG",
                "ground_truth_class": cls_name,
            }
        )
    return manifest


def test_end_to_end_pure_pytorch_pipeline(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets" / "stage1a_aoi"
    models_dir = tmp_path / "models"
    bus_dir = tmp_path / "triage_bus"
    reports_dir = tmp_path / "reports"

    base_samples = _make_synthetic_wirebond_refs(ds_dir / "optical_aoi_refs")
    strip_manifest, good_refs = build_stage1a_validation_strip(
        base_samples=base_samples,
        output_dir=ds_dir,
        total_units=24,
        seed=42,
    )
    assert len(strip_manifest) == 24

    telem_parquet = tmp_path / "datasets" / "telemetry_stage1a.parquet"
    telem_df = synthesize_stage1a_telemetry(strip_manifest, telem_parquet, seed=42)
    assert len(telem_df) == 24

    good_imgs = [Image.open(p).convert("RGB") for p in good_refs]

    # 1. Pure PyTorch PatchCore (.pt)
    patchcore = TorchvisionPatchCoreChecker(
        pretrained_backbone=False, input_size=160, device="cpu"
    )
    thr = patchcore.fit_good_images(good_imgs, coreset_size=256)
    assert thr > 0.0
    bank_pt = patchcore.save_bank_pt(models_dir / "patchcore.pt")
    assert bank_pt.exists()

    # 2. Pure PyTorch Few-shot Prototype Detector (.pt)
    defect_examples = {
        s["ground_truth_class"]: [Image.open(s["image_path"]).convert("RGB")]
        for s in base_samples
        if s["ground_truth_class"] != "good"
    }
    detector = PyTorchFewShotPrototypeDetector(
        pretrained_backbone=False, input_size=160, device="cpu"
    )
    detector.fit_support_set(good_imgs, defect_examples)
    det_pt = detector.save_pt(models_dir / "detector.pt")
    assert det_pt.exists()

    # 3. Edge inference + pixel masks + Smart Triage + DriveFileBus + DebugVisualStore
    router = SmartTriageRouter(SmartTriageConfig(low_ratio_alpha=0.60, high_ratio_beta=1.15))
    bus = DriveFileBus(bus_dir)
    viz_store = DebugVisualStore(tmp_path)
    viz_records = []
    for item in strip_manifest:
        im = Image.open(item["image_path"]).convert("RGB")
        cands, det_mask = detector.detect_with_mask(im, candidate_floor_factor=0.55)
        anom = patchcore.check(im)
        outcome = router.route(im, cands, anom)
        saved_viz = viz_store.save_unit_visuals(
            unit_id=item["unit_id"],
            triage_level=outcome.triage_level,
            raw_img=im,
            detections=outcome.active_detections,
            detector_mask=det_mask,
            anomaly=anom,
            gt_verdict=item["ground_truth_verdict"],
            gt_class=item["ground_truth_class"],
            edge_verdict=outcome.edge_verdict,
        )
        assert saved_viz["annotated_mask"].exists()
        assert saved_viz["anomaly_mask"].exists()
        assert saved_viz["panel"].exists()
        viz_records.append(
            {
                "unit_id": item["unit_id"],
                "triage_level": outcome.triage_level,
                "panel_path": str(saved_viz["panel"]),
            }
        )
        ev = InspectionEvent(
            unit_id=item["unit_id"],
            strip_id=item["strip_id"],
            timestamp="",
            station_type="AOI_OPTICAL",
            source_image_name=item["image_name"],
            image_width=im.width,
            image_height=im.height,
            raw_image_bytes=0,
            transmitted_image_bytes=0,
            metadata_bytes=0,
            edge_latency_ms=5.0,
            edge_verdict=outcome.edge_verdict,  # type: ignore[arg-type]
            triage_level=outcome.triage_level,
            triage_reason=outcome.triage_reason,
            top_defect_class=outcome.top_defect_class,
            top_defect_score=outcome.top_defect_score,
            top_quadrant=outcome.top_quadrant,
            detection_count=len(outcome.active_detections),
            detections=outcome.active_detections,
            anomaly_score=anom.score,
            anomaly_threshold=anom.threshold,
            anomaly_flagged=anom.flagged,
            anomaly_peak_quadrant=anom.peak_quadrant,
            ground_truth_verdict=item["ground_truth_verdict"],
            ground_truth_class=item["ground_truth_class"],
            perturbation_tag=item["perturbation_tag"],
        )
        bus.publish_unit(ev, im, outcome)

    events_parquet = bus.flush_parquet()
    assert events_parquet.exists()
    edge_grid = viz_store.render_edge_summary_grid(
        viz_records, reports_dir / "edge_intermediate_masks_grid.png"
    )
    assert edge_grid.exists()
    bw = bus.summarize_bandwidth()
    assert bw.total_units == 24
    assert bw.total_raw_image_bytes > 0

    # 4. VLM Review + DuckDB SPC Analytics
    reviewer = WireBondVLMReviewer(
        provider=HeuristicMockVLMProvider(),
        cache_path=tmp_path / "vlm_cache" / "reviews.jsonl",
    )
    events_df = bus.load_events_df().merge(telem_df, on="unit_id")
    reviews = {}
    for _, row in events_df[events_df["triage_level"] == "UNCERTAIN"].iterrows():
        uid = str(row["unit_id"])
        if row["uncertain_raw_path"]:
            reviews[uid] = reviewer.review_uncertain_unit(
                uid,
                row["uncertain_raw_path"],
                {
                    "unit_id": uid,
                    "station_type": "AOI_OPTICAL",
                    "triage_reason": row["triage_reason"],
                    "top_defect_class": row["top_defect_class"],
                    "top_defect_score": float(row["top_defect_score"]),
                    "capillary_touch_count": int(row["capillary_touch_count"]),
                    "usg_power_mw": float(row["usg_power_mw"]),
                    "stage_temp_c": float(row["stage_temp_c"]),
                },
            )
    bus.apply_vlm_reviews(reviews)

    engine = WireBondAnalyticsEngine(events_parquet, telem_parquet)
    spc_df = engine.query_bonder_spc_summary()
    assert set(spc_df["bonder_id"]) == {"BONDER-01", "BONDER-02", "BONDER-03"}
    charts = engine.generate_visual_reports(reports_dir)
    assert charts["spc_chart"].exists()
    assert charts["quadrant_triage_chart"].exists()

    briefing = engine.generate_diagnostic_briefing(bw.to_dict(), reports_dir)
    assert briefing.exists()
    assert "Wire Bonding" in briefing.read_text(encoding="utf-8")

    # 5. Verify X-Ray Multi-Label Spatial CAM detector (.pt) & 22KB Micro-ROI VLM composite
    cam_det = PyTorchMultiLabelCamDetector(
        defect_classes=("wire_sweep", "wire_touch", "broken_ball_neck"),
        pretrained_backbone=False,
        input_size=160,
        device="cpu",
    )
    sample_im = Image.open(strip_manifest[0]["image_path"]).convert("RGB")
    cam_boxes, cam_mask = cam_det.detect_with_mask(sample_im, candidate_floor_factor=0.05)
    assert isinstance(cam_boxes, list)
    cam_pt = cam_det.save_pt(models_dir / "xray_cam.pt")
    assert cam_pt.exists()

    micro_bytes, micro_mime = build_micro_roi_vlm_view(sample_im, focus_norm_xy=(0.75, 0.25))
    assert micro_mime == "image/jpeg"
    assert 1000 < len(micro_bytes) < 80000

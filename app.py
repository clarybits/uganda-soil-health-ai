#!/usr/bin/env python3
"""
JEL-MAK Soil Health Computer Vision — Production Python Shiny Deployment (`app.py`)

Deploys the best-performing production model bundle:
    `jel-mak-soil-health-results-backup/region_aware_unified_model/region_aware_soil_model.joblib`
    (Region-Aware 2-Level Unified Soil Health Model with automatic unseen-district fallback
     and partial-photo Level-1 fallback).

HOW TO RUN:
    pip install shiny
    shiny run --reload app.py
    # or: python3 -m shiny run app.py --host 0.0.0.0 --port 8000
"""

import csv
import io
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shiny import App, Inputs, Outputs, Session, reactive, render, ui

# Ensure local project modules are importable regardless of launch working directory
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import train_region_aware_unified_model as reg_mod
from agronomy_advisory import (
    ALL_SUPPORTED_CROPS,
    UGANDA_DISTRICTS,
    build_all_district_advisories,
    classify_jabba_band,
    generate_sample_advisory,
    get_district_kb,
    is_coffee_crop,
)
from segment_jel_mak_rois import (
    create_overlay_visualization,
    load_bgr_exif_upright,
    propose_soil_pile_prompt,
    propose_test_tube_liquid_prompt,
)
from train_dried_soil_model import extract_dried_soil_features
from train_npk_ph_ec_model import extract_reagent_tube_features
from train_unified_soil_health_model import ALL_IMAGE_TYPES, CONTINUOUS_TARGETS

# ====================================================================================================
# CONFIGURATION & MODEL LOADING
# ====================================================================================================

DATASET_ROOT = os.path.join(APP_DIR, "jel-mak-soil-health-results-backup")
MODEL_DIR = os.path.join(DATASET_ROOT, "region_aware_unified_model")
MODEL_PATH = os.path.join(MODEL_DIR, "region_aware_soil_model.joblib")
CLEAN_DIR = os.path.join(DATASET_ROOT, "all_clean_rois")
CLEAN_MANIFEST = os.path.join(CLEAN_DIR, "clean_rois_manifest.csv")
RAW_MANIFEST = os.path.join(DATASET_ROOT, "manifest.csv")
REGION_OOF_CSV = os.path.join(MODEL_DIR, "oof_comparison.csv")

SUBREGION_COLORS = {
    "Busoga (Eastern)":         "#1f77b4",
    "Central Corridor":         "#ff7f0e",
    "Tooro / Central Corridor": "#d62728",
    "Ankole (Western)":         "#9467bd",
    "Greater Masaka (Central)": "#8c564b",
    "Bugisu / Mt. Elgon":       "#2ca02c",
    "Acholi / Lango (Northern)":"#17becf",
}

# Expected MAE benchmarks from region_generalization_report.md (exact 457-sample 18-district eval)
VALIDATION_MAE = {
    "known": {
        "phosphorus_p_mg_kg": "±9.3 mg/kg (R²=0.63)",
        "soil_ph": "±0.31 pH (R²=0.53)",
        "ec_us_cm": "±30.3 uS/cm (ρ=0.80)",
        "moisture_content_pct": "±3.7% (R²=0.34)",
        "potassium_k_mg_kg": "±52 mg/kg (ρ=0.55)",
        "organic_matter_pct": "±1.2% (District prior)",
        "nitrate_n_mg_kg": "±4.3 mg/kg (Low)",
    },
    "unseen": {
        "phosphorus_p_mg_kg": "±10.4 mg/kg (R²=0.54)",
        "soil_ph": "±0.44 pH (r=0.44)",
        "ec_us_cm": "±50.7 uS/cm (ρ=0.51)",
        "moisture_content_pct": "Unreliable unseen (R²≈0)",
        "potassium_k_mg_kg": "±56 mg/kg (ρ=0.46)",
        "organic_matter_pct": "Unreliable unseen (R²<0)",
        "nitrate_n_mg_kg": "Unreliable unseen (R²<0)",
    },
}


def _resolve_or_download_model(model_path: str) -> str:
    """
    Returns a readable local path to `region_aware_soil_model.joblib`.
    For cloud deployments (e.g. Posit Connect Cloud) where the 135 MB model is hosted
    as a GitHub Release asset or Hugging Face Model file, downloads it once on startup
    from the `MODEL_URL` environment variable into `/tmp/region_aware_soil_model.joblib`.
    """
    if os.path.exists(model_path):
        return model_path

    cache_path = os.path.join(tempfile.gettempdir(), "region_aware_soil_model.joblib")
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10_000_000:
        return cache_path

    model_url = os.environ.get("MODEL_URL", "").strip()
    if not model_url:
        raise FileNotFoundError(
            f"Production model not found at {model_path} and MODEL_URL environment variable is not set. "
            "On Posit Connect Cloud, set Advanced Settings -> Environment Variables -> MODEL_URL "
            "to your GitHub Release or model file download URL."
        )

    import urllib.request

    tmp_dl = cache_path + ".download"
    print(f"[Startup] Downloading model from MODEL_URL -> {cache_path} ...", flush=True)
    req = urllib.request.Request(model_url, headers={"User-Agent": "SoilHealthPredictor/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp_dl, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.replace(tmp_dl, cache_path)
    print(f"[Startup] Model downloaded ({os.path.getsize(cache_path) / (1024 * 1024):.1f} MB).", flush=True)
    return cache_path


def load_production_model(model_path: str):
    """
    Loads `region_aware_soil_model.joblib`, binding pickled `__main__` classes from
    `train_region_aware_unified_model` onto `sys.modules['__main__']` so `joblib.load()`
    works cleanly when launched via `shiny run app.py`, `uvicorn`, or Posit Connect Cloud.
    """
    resolved_path = _resolve_or_download_model(model_path)
    main_mod = sys.modules.get("__main__")
    for cls_name in (
        "RegionAwareUnifiedSoilModel",
        "FastSpecialistRegressor",
        "FastSpecialistTextureClassifier",
        "RegionAwareLevel2Head",
        "EmpiricalBayesRegionEncoder",
    ):
        if main_mod is not None and not hasattr(main_mod, cls_name):
            setattr(main_mod, cls_name, getattr(reg_mod, cls_name))
    return joblib.load(resolved_path)


def load_sample_catalog(manifest_path: str) -> dict:
    """Indexes complete 4-photo clean dataset samples by `lab_no` for one-click demo testing."""
    if not os.path.exists(manifest_path):
        return {}
    by_iid = defaultdict(dict)
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_iid[r["instance_id"]][r["image_type"]] = r

    catalog = {}
    for iid, d in by_iid.items():
        if all(t in d for t in ALL_IMAGE_TYPES):
            lab_no = (d["dried_sample"].get("lab_no") or iid).strip()
            key = lab_no if lab_no not in catalog else f"{lab_no} ({iid[:6]})"
            catalog[key] = d
    return dict(sorted(catalog.items()))


def load_regional_map_data(raw_manifest: str, oof_csv: str) -> list[dict]:
    """Computes per-district sample counts, mean soil properties, and validation MAE for the Uganda map."""
    stats = defaultdict(lambda: {
        "iids": set(), "p": [], "ph": [], "ec": [], "moist": [], "k": [],
        "p_err": [], "ph_err": [], "ec_err": [],
    })
    if os.path.exists(raw_manifest):
        with open(raw_manifest, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                reg = reg_mod.extract_region(r.get("lab_no", ""))
                if reg not in UGANDA_DISTRICTS:
                    continue
                iid = r.get("instance_id")
                if iid in stats[reg]["iids"]:
                    continue
                stats[reg]["iids"].add(iid)
                for key, col in [
                    ("p", "phosphorus_p_mg_kg"), ("ph", "soil_ph"), ("ec", "ec_us_cm"),
                    ("moist", "moisture_content_pct"), ("k", "potassium_k_mg_kg"),
                ]:
                    val = r.get(col)
                    if val not in (None, ""):
                        try:
                            stats[reg][key].append(float(val))
                        except ValueError:
                            pass

    if os.path.exists(oof_csv):
        with open(oof_csv, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                reg = r.get("region", "")
                if reg not in UGANDA_DISTRICTS:
                    continue
                for key, t_col, p_col in [
                    ("p_err", "true_phosphorus_p_mg_kg", "rand_region_phosphorus_p_mg_kg"),
                    ("ph_err", "true_soil_ph", "rand_region_soil_ph"),
                    ("ec_err", "true_ec_us_cm", "rand_region_ec_us_cm"),
                ]:
                    if r.get(t_col) and r.get(p_col):
                        stats[reg][key].append(abs(float(r[p_col]) - float(r[t_col])))

    out = []
    for code, meta in UGANDA_DISTRICTS.items():
        st = stats[code]
        n_total = len(st["iids"])
        if n_total == 0:
            continue
        out.append({
            "code": code,
            "name": meta["name"],
            "subregion": meta["subregion"],
            "subregion_color": SUBREGION_COLORS.get(meta["subregion"], "#2d6a4f"),
            "main_crops": ", ".join(meta.get("main_crops", [])),
            "lat": meta["lat"],
            "lon": meta["lon"],
            "n_samples": n_total,
            "n_oof": len(st["p_err"]),
            "mean_p": round(float(np.mean(st["p"])), 1) if st["p"] else 0.0,
            "mean_ph": round(float(np.mean(st["ph"])), 2) if st["ph"] else 0.0,
            "mean_ec": round(float(np.mean(st["ec"])), 1) if st["ec"] else 0.0,
            "mean_moist": round(float(np.mean(st["moist"])), 1) if st["moist"] else 0.0,
            "mean_k": round(float(np.mean(st["k"])), 1) if st["k"] else 0.0,
            "mae_p": round(float(np.mean(st["p_err"])), 2) if st["p_err"] else None,
            "mae_ph": round(float(np.mean(st["ph_err"])), 2) if st["ph_err"] else None,
            "mae_ec": round(float(np.mean(st["ec_err"])), 1) if st["ec_err"] else None,
        })
    return sorted(out, key=lambda d: d["n_samples"], reverse=True)


MODEL = load_production_model(MODEL_PATH)
SAMPLE_CATALOG = load_sample_catalog(CLEAN_MANIFEST)
REGIONAL_MAP_DATA = load_regional_map_data(RAW_MANIFEST, REGION_OOF_CSV)
DISTRICT_ADVISORIES = build_all_district_advisories(RAW_MANIFEST, REGION_OOF_CSV)
KNOWN_REGIONS = sorted(MODEL.major_regions)

REGION_CHOICES = {"__UNSEEN__": "Unseen / Other District (Region-Agnostic Fallback)"}
DISTRICT_REPORT_CHOICES = {}
for reg_code in KNOWN_REGIONS:
    d_meta = UGANDA_DISTRICTS.get(reg_code)
    lbl = f"{reg_code} — {d_meta['name']} ({d_meta['subregion']})" if d_meta else f"{reg_code} (Calibrated District)"
    REGION_CHOICES[reg_code] = lbl
    if reg_code in DISTRICT_ADVISORIES:
        DISTRICT_REPORT_CHOICES[reg_code] = f"{d_meta['name']} ({reg_code}) — {d_meta['subregion']}"


# ====================================================================================================
# IMAGE PREPROCESSING, AGRONOMIC INTERPRETATION & PARTIAL-FALLBACK INFERENCE
# ====================================================================================================

def prepare_roi_and_overlay(img_path: str, image_type: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Loads an uploaded or dataset image. If it looks like a raw full-resolution photo (>1500 px),
    automatically segments the soil pile or reagent liquid column and builds a verification overlay.
    Returns `(roi_bgr, preview_bgr, was_auto_segmented)`.
    """
    img_bgr = load_bgr_exif_upright(img_path)
    if img_bgr is None:
        raise ValueError(f"Could not decode image file for `{image_type}`.")

    h, w = img_bgr.shape[:2]
    if image_type == "dried_sample":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        black_frac = float(np.mean(hsv[:, :, 2] <= 5))
        if black_frac < 0.05 and max(h, w) > 1500:
            mask, (x1, y1, x2, y2), _, _ = propose_soil_pile_prompt(img_bgr)
            masked = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
            roi = masked[y1:y2, x1:x2]
            ov = create_overlay_visualization(img_bgr, mask, (x1, y1, x2 - x1, y2 - y1), "Auto-Segmented Soil Pile")
            return (roi if roi.size > 0 else img_bgr), ov, True
        return img_bgr, img_bgr, False
    else:
        if max(h, w) > 1500:
            mask, (x1, y1, x2, y2), _, _ = propose_test_tube_liquid_prompt(img_bgr)
            roi = img_bgr[y1:y2, x1:x2]
            ov = create_overlay_visualization(img_bgr, mask, (x1, y1, x2 - x1, y2 - y1), f"Auto-Segmented {image_type}")
            return (roi if roi.size > 0 else img_bgr), ov, True
        return img_bgr, img_bgr, False


def build_crop_choices_for_district(region_code: str = None) -> tuple[dict, str]:
    """Returns grouped crop choices prioritizing the district's regional primary crops."""
    kb = get_district_kb(region_code) if (region_code and region_code != "__UNSEEN__") else None
    if kb:
        primary = list(kb["main_crops"])
        others = [c for c in ALL_SUPPORTED_CROPS if c not in primary]
        choices = {
            f"{kb['name']} Primary Crops": {c: c for c in primary},
        }
        if others:
            choices["Other Uganda Crops"] = {c: c for c in others}
        return choices, kb["default_crop"]
    return {c: c for c in ALL_SUPPORTED_CROPS}, "Robusta Coffee"


def agronomic_band(target_col: str, val: float, crop: str = None, district_kb: dict = None) -> tuple[str, str]:
    """Returns `(band_label, bootstrap_badge_class)` using regional crop/district agronomic thresholds."""
    _, label, badge_cls = classify_jabba_band(target_col, val, crop=crop, district_kb=district_kb)
    return label, badge_cls


def deployment_tier_badge(target_col: str, is_known_region: bool, is_partial: bool) -> tuple[str, str]:
    """Maps target + deployment regime to our validated Production Output Policy badges."""
    if is_partial:
        if target_col == "phosphorus_p_mg_kg":
            return "High (Level-1)", "bg-success"
        if target_col == "potassium_k_mg_kg":
            return "Screening (Level-1)", "bg-warning text-dark"
        return "Low / Experimental", "bg-secondary"

    if is_known_region:
        if target_col in ("phosphorus_p_mg_kg", "soil_ph", "ec_us_cm"):
            return "High Confidence", "bg-success"
        if target_col in ("moisture_content_pct", "potassium_k_mg_kg"):
            return "Screening / Band", "bg-warning text-dark"
        return "Experimental", "bg-secondary"
    else:
        if target_col == "phosphorus_p_mg_kg":
            return "High Confidence", "bg-success"
        if target_col in ("soil_ph", "ec_us_cm", "potassium_k_mg_kg"):
            return "Screening / Band", "bg-warning text-dark"
        return "Not Reliable Unseen", "bg-secondary"


def run_unified_or_partial_prediction(
    rois: dict[str, np.ndarray],
    region_code: str = None,
    lab_n: float = None,
    lab_p: float = None,
    lab_k: float = None,
) -> dict:
    """
    Runs full Region-Aware Unified Level-2 prediction when all 4 photos are present,
    or gracefully falls back to Level-1 specialist heads when only 1–3 photos are uploaded.
    """
    reg_arg = None if (not region_code or region_code == "__UNSEEN__") else region_code
    has_all_4 = all(t in rois and rois[t] is not None for t in ALL_IMAGE_TYPES)

    if has_all_4:
        res = MODEL.predict(
            dried_bgr=rois["dried_sample"],
            nitrate_bgr=rois["nitrate"],
            phosphorus_bgr=rois["phosphorus"],
            potassium_bgr=rois["potassium"],
            region=reg_arg,
            lab_n=lab_n,
            lab_p=lab_p,
            lab_k=lab_k,
        )
        res["is_partial"] = False
        res["is_known_region"] = reg_arg in MODEL.major_regions
        return res

    # Partial-photo Level-1 specialist fallback
    preds = {}
    if "dried_sample" in rois:
        f_d, _ = extract_dried_soil_features(rois["dried_sample"])
        Xd = f_d.reshape(1, -1)
        preds["moisture_content_pct"] = float(MODEL.l1_heads["moisture_content_pct"].predict(Xd)[0])
        preds["organic_matter_pct"] = float(MODEL.l1_heads["organic_matter_pct"].predict(Xd)[0])
        tp = MODEL.l1_texture_head.predict_proba(Xd)[0]
        top_i = int(np.argmax(tp))
        preds["texture_class"] = MODEL.texture_classes[top_i]
        preds["texture_confidence"] = float(tp[top_i])

    for img_t, t_col in [
        ("nitrate", "nitrate_n_mg_kg"),
        ("phosphorus", "phosphorus_p_mg_kg"),
        ("potassium", "potassium_k_mg_kg"),
    ]:
        if img_t in rois:
            f_t, _ = extract_reagent_tube_features(rois[img_t], img_t)
            preds[t_col] = float(MODEL.l1_heads[t_col].predict(f_t.reshape(1, -1))[0])

    return {
        "mode": f"partial_level1_fallback ({len(rois)}/4 photos)",
        "predictions": preds,
        "confidence_tiers": MODEL.confidence_tiers,
        "is_partial": True,
        "is_known_region": False,
    }


# ====================================================================================================
# SHINY UI
# ====================================================================================================

CUSTOM_CSS = """
body { background-color: #f4f6f5; }
.navbar, .app-header {
    background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
    color: #ffffff;
    padding: 14px 22px;
    border-radius: 10px;
    margin-bottom: 16px;
}
.kpi-card {
    background: #ffffff;
    border-radius: 10px;
    border-left: 5px solid #2d6a4f;
    padding: 14px 16px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    height: 100%;
}
.kpi-card.screening { border-left-color: #e09f3e; }
.kpi-card.experimental { border-left-color: #6c757d; }
.kpi-label { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; color: #52606d; font-weight: 600; }
.kpi-value { font-size: 1.65rem; font-weight: 700; color: #1b4332; margin: 4px 0; }
.kpi-sub { font-size: 0.8rem; color: #616e7c; }
.mode-banner {
    background: #e8f5e9;
    border: 1px solid #a5d6a7;
    color: #1b5e20;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 0.92rem;
}
.mode-banner.fallback {
    background: #fff8e1;
    border-color: #ffe082;
    color: #8d6e00;
}
"""

_INIT_REGION = None
if SAMPLE_CATALOG:
    _first_key = next(iter(SAMPLE_CATALOG))
    _INIT_REGION = reg_mod.extract_region(SAMPLE_CATALOG[_first_key]["dried_sample"].get("lab_no", ""))
_INIT_CROP_CHOICES, _INIT_CROP_DEFAULT = build_crop_choices_for_district(_INIT_REGION)

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("Sample Inputs", class_="fw-bold mb-2"),
        ui.input_radio_buttons(
            "input_source",
            "Input Source",
            choices={
                "sample": "Test on Dataset Sample (with Lab Truth)",
                "upload": "Upload New Sample Photos",
            },
            selected=("sample" if SAMPLE_CATALOG else "upload"),
        ),
        ui.panel_conditional(
            "input.input_source === 'sample'",
            ui.input_select(
                "dataset_sample",
                "Select Lab Sample",
                choices=(list(SAMPLE_CATALOG.keys()) if SAMPLE_CATALOG else ["No samples found"]),
                selected=(list(SAMPLE_CATALOG.keys())[0] if SAMPLE_CATALOG else None),
            ),
            ui.input_checkbox("sample_override_region", "Test as Unseen District (ignore region)", value=False),
        ),
        ui.panel_conditional(
            "input.input_source === 'upload'",
            ui.input_select(
                "upload_region",
                "District / Region",
                choices=REGION_CHOICES,
                selected="__UNSEEN__",
            ),
            ui.input_file("file_dried", "1. Dried Soil Photo (`dried_sample`)", accept=[".jpg", ".jpeg", ".png"]),
            ui.input_file("file_nitrate", "2. Nitrate Tube Photo (`nitrate`)", accept=[".jpg", ".jpeg", ".png"]),
            ui.input_file("file_phosphorus", "3. Phosphorus Tube Photo (`phosphorus`)", accept=[".jpg", ".jpeg", ".png"]),
            ui.input_file("file_potassium", "4. Potassium Tube Photo (`potassium`)", accept=[".jpg", ".jpeg", ".png"]),
        ),
        ui.hr(),
        ui.input_select(
            "target_crop",
            "Target Crop (Auto-matched to District)",
            choices=_INIT_CROP_CHOICES,
            selected=_INIT_CROP_DEFAULT,
        ),
        ui.panel_conditional(
            "input.target_crop && input.target_crop.toLowerCase().indexOf('coffee') !== -1",
            ui.input_select(
                "coffee_stage",
                "Coffee Growth Stage (for Recommendations)",
                choices={
                    "mature": "Mature Coffee (≥ 2.5 years)",
                    "young": "Young Coffee / Transplanting",
                },
                selected="mature",
            ),
        ),
        ui.input_checkbox("use_lab_npk", "Include Lab-Scored NPK (boosts pH, EC & Moisture)", value=False),
        ui.panel_conditional(
            "input.use_lab_npk && input.input_source === 'upload'",
            ui.layout_columns(
                ui.input_numeric("lab_n", "Lab N", value=14.0, min=0.0, max=200.0, step=0.5),
                ui.input_numeric("lab_p", "Lab P", value=15.0, min=0.0, max=300.0, step=0.5),
                ui.input_numeric("lab_k", "Lab K", value=90.0, min=0.0, max=1500.0, step=1.0),
                col_widths=[4, 4, 4],
            ),
        ),
        ui.input_checkbox("show_experimental", "Show experimental outputs (OM, Nitrate-N, Texture)", value=False),
        ui.hr(),
        ui.input_action_button("run_btn", "Run Soil Health Prediction", class_="btn-success w-100 fw-bold mb-2"),
        ui.download_button("download_csv", "Download Prediction CSV", class_="btn-outline-secondary w-100 mb-2"),
        ui.download_button("download_advisory_md", "Download Advisory Report (.md)", class_="btn-outline-success w-100"),
        width=340,
    ),
    ui.tags.head(
        ui.tags.link(
            rel="stylesheet",
            href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css",
        ),
        ui.tags.script(
            src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
        ),
        ui.tags.style(CUSTOM_CSS),
    ),
    ui.div(
        ui.h4("AI-Based Soil Health Region-Aware Predictor", class_="mb-1 fw-bold"),
        ui.div(
            f"Deployed Model: region_aware_soil_model.joblib  |  {len(KNOWN_REGIONS)} Calibrated Districts",
            style="font-size: 0.88rem; opacity: 0.9;",
        ),
        class_="app-header",
    ),
    ui.navset_card_tab(
        ui.nav_panel(
            "Predictions & Agronomic Profile",
            ui.output_ui("prediction_dashboard"),
        ),
        ui.nav_panel(
            "District Interpretations & Recommendations",
            ui.layout_columns(
                ui.input_select(
                    "advisory_district",
                    "Select District (All 18 Calibrated Districts)",
                    choices=DISTRICT_REPORT_CHOICES,
                    selected=("KLG" if "KLG" in DISTRICT_REPORT_CHOICES else next(iter(DISTRICT_REPORT_CHOICES), None)),
                ),
                ui.div(
                    ui.tags.small(
                        "District-level soil health interpretations and crop-specific fertilizer/liming recommendations "
                        "calibrated across all 6 Ugandan agricultural regions and 18 districts.",
                        class_="text-muted d-block mt-4",
                    )
                ),
                col_widths=[5, 7],
            ),
            ui.output_ui("district_advisory_panel"),
        ),
        ui.nav_panel(
            "Sample Origins Map (Uganda)",
            ui.layout_columns(
                ui.input_select(
                    "map_color_by",
                    "Color Districts By",
                    choices={
                        "subregion": "Sampling Sub-Region (Geographic Cluster)",
                        "n_samples": "Sample Count (N)",
                        "mean_p": "Mean Phosphorus-P (mg/kg)",
                        "mean_ph": "Mean Soil pH",
                        "mean_ec": "Mean EC (uS/cm)",
                        "mean_k": "Mean Potassium-K (mg/kg)",
                        "mean_moist": "Mean Soil Moisture (%)",
                    },
                    selected="subregion",
                ),
                ui.div(
                    ui.tags.small(
                        "Circle size reflects number of lab samples collected in each district. "
                        "Gold ring highlights the active sample's district. Click any marker for soil chemistry & model accuracy.",
                        class_="text-muted d-block mt-4",
                    )
                ),
                col_widths=[4, 8],
            ),
            ui.output_ui("uganda_map_ui"),
            ui.card(
                ui.card_header("District Sampling Coverage & Soil Chemistry Profile (18 Calibrated Districts)"),
                ui.output_ui("district_summary_table"),
                class_="mt-3",
            ),
        ),
        ui.nav_panel(
            "Segmented ROI Preview",
            ui.p(
                "Verify that the segmented soil pile and liquid test-tube columns match the physical sample (auto-segmentation runs automatically on raw camera uploads).",
                class_="text-muted mb-2",
            ),
            ui.output_image("roi_preview_img", height="auto"),
        ),
        ui.nav_panel(
            "Model Benchmarks & Regional Validation",
            ui.h5("Three-Regime Validation: Unseen District (LORO) vs. Random 5-Fold vs. Region-Aware", class_="fw-bold mt-2"),
            ui.output_image("bench_chart_1", height="auto"),
            ui.hr(),
            ui.h5("Regional Prediction Bias Reduction (Before vs. After Adding District)", class_="fw-bold"),
            ui.output_image("bench_chart_2", height="auto"),
            ui.hr(),
            ui.h5("Unseen-District (LORO) Error by Held-Out District", class_="fw-bold"),
            ui.output_image("bench_chart_3", height="auto"),
        ),
    ),
    title="AI-Based Soil Health Predictor",
)


# ====================================================================================================
# SHINY SERVER
# ====================================================================================================

def server(input: Inputs, output: Outputs, session: Session):
    last_result = reactive.Value(None)

    def _execute_inference():
        source = input.input_source()
        rois = {}
        previews = {}
        ground_truth = None
        sample_label = "Uploaded Sample"
        region_code = "__UNSEEN__"
        lab_n = lab_p = lab_k = None

        if source == "sample":
            sel = input.dataset_sample()
            if not sel or sel not in SAMPLE_CATALOG:
                return {"error": "No valid dataset sample selected."}
            sample_dict = SAMPLE_CATALOG[sel]
            sample_label = sel
            ref = sample_dict["dried_sample"]
            ground_truth = ref
            region_code = "__UNSEEN__" if input.sample_override_region() else reg_mod.extract_region(ref.get("lab_no", ""))

            for t in ALL_IMAGE_TYPES:
                p = os.path.join(CLEAN_DIR, sample_dict[t]["clean_roi_path"].replace("/", os.sep))
                roi_bgr, prev_bgr, _ = prepare_roi_and_overlay(p, t)
                rois[t] = roi_bgr
                previews[t] = prev_bgr

            if input.use_lab_npk():
                lab_n = float(ref["nitrate_n_mg_kg"])
                lab_p = float(ref["phosphorus_p_mg_kg"])
                lab_k = float(ref["potassium_k_mg_kg"])
        else:
            region_code = input.upload_region()
            file_map = {
                "dried_sample": input.file_dried(),
                "nitrate": input.file_nitrate(),
                "phosphorus": input.file_phosphorus(),
                "potassium": input.file_potassium(),
            }
            for t, finfo in file_map.items():
                if finfo and len(finfo) > 0:
                    fpath = finfo[0]["datapath"]
                    roi_bgr, prev_bgr, _ = prepare_roi_and_overlay(fpath, t)
                    rois[t] = roi_bgr
                    previews[t] = prev_bgr

            if not rois:
                return {"error": "Please upload at least 1 soil or test-tube image (upload all 4 for full unified prediction)."}

            if input.use_lab_npk():
                lab_n = float(input.lab_n()) if input.lab_n() is not None else None
                lab_p = float(input.lab_p()) if input.lab_p() is not None else None
                lab_k = float(input.lab_k()) if input.lab_k() is not None else None

        res = run_unified_or_partial_prediction(
            rois=rois, region_code=region_code, lab_n=lab_n, lab_p=lab_p, lab_k=lab_k
        )
        return {
            "error": None,
            "sample_label": sample_label,
            "region_code": region_code,
            "result": res,
            "previews": previews,
            "ground_truth": ground_truth,
        }

    # Dynamically sync Target Crop dropdown to the active sample's / selected district's main crops
    @reactive.effect
    def _sync_target_crop_to_district():
        src = input.input_source()
        active_rc = "__UNSEEN__"
        if src == "sample":
            sel = input.dataset_sample()
            if sel and sel in SAMPLE_CATALOG and not input.sample_override_region():
                active_rc = reg_mod.extract_region(SAMPLE_CATALOG[sel]["dried_sample"].get("lab_no", ""))
        else:
            active_rc = input.upload_region()
        choices, default_crop = build_crop_choices_for_district(active_rc)
        ui.update_select("target_crop", choices=choices, selected=default_crop, session=session)

    # Auto-run once on startup (when dataset samples exist) and whenever Run button is clicked
    @reactive.effect
    def _initial_load():
        if last_result.get() is None and SAMPLE_CATALOG and input.input_source() == "sample":
            try:
                st = _execute_inference()
                last_result.set(st)
                rc = st.get("region_code") if isinstance(st, dict) else None
                if rc and rc in DISTRICT_REPORT_CHOICES:
                    ui.update_select("advisory_district", selected=rc, session=session)
            except Exception as exc:
                last_result.set({"error": str(exc)})

    @reactive.effect
    @reactive.event(input.run_btn)
    def _on_run():
        try:
            st = _execute_inference()
            last_result.set(st)
            rc = st.get("region_code") if isinstance(st, dict) else None
            if rc and rc in DISTRICT_REPORT_CHOICES:
                ui.update_select("advisory_district", selected=rc, session=session)
        except Exception as exc:
            last_result.set({"error": str(exc)})

    @render.ui
    def prediction_dashboard():
        state = last_result.get()
        if state is None:
            return ui.div("Upload sample photos or select a dataset sample and click 'Run Soil Health Prediction'.", class_="alert alert-info")
        if state.get("error"):
            return ui.div(state["error"], class_="alert alert-danger")

        res = state["result"]
        preds = res["predictions"]
        gt = state.get("ground_truth")
        is_known = res["is_known_region"]
        is_partial = res["is_partial"]
        show_exp = bool(input.show_experimental())

        reg_code = state.get("region_code")
        dist_kb = get_district_kb(reg_code) if (reg_code and reg_code != "__UNSEEN__") else None
        dist_prof = DISTRICT_ADVISORIES.get(reg_code) if reg_code in DISTRICT_ADVISORIES else None
        active_crop = input.target_crop() or (dist_kb["default_crop"] if dist_kb else "Robusta Coffee")
        district_tag = f"  |  District: {dist_kb['name']}" if dist_kb else ""

        banner_cls = "mode-banner" if (is_known and not is_partial) else "mode-banner fallback"
        banner_txt = (
            f"Sample: {state['sample_label']}  |  Target Crop: {active_crop}{district_tag}  |  Active Inference Mode: {res['mode']}  |  "
            + ("Using calibrated regional priors & bias correction." if is_known and not is_partial
               else "Using unseen-district / partial-photo fallback (conservative output policy active).")
        )

        # Build KPI cards for primary production targets
        primary_cols = ["phosphorus_p_mg_kg", "soil_ph", "ec_us_cm", "potassium_k_mg_kg"]
        if is_known and not is_partial:
            primary_cols.append("moisture_content_pct")

        target_meta = {t[0]: t for t in CONTINUOUS_TARGETS}
        kpi_cards = []
        for t_col in primary_cols:
            if t_col not in preds:
                continue
            _, label, unit, *_ = target_meta[t_col]
            val = preds[t_col]
            band_lbl, band_cls = agronomic_band(t_col, val, crop=active_crop, district_kb=dist_kb)
            tier_lbl, tier_cls = deployment_tier_badge(t_col, is_known, is_partial)
            card_cls = "kpi-card" if "High" in tier_lbl else "kpi-card screening"
            gt_line = (
                f"Lab Truth: {gt.get(t_col)} {unit}" if (gt and gt.get(t_col) not in (None, "")) else
                VALIDATION_MAE["known" if is_known else "unseen"][t_col]
            )
            kpi_cards.append(
                ui.div(
                    ui.div(label, class_="kpi-label"),
                    ui.div(f"{val:.2f} {unit}", class_="kpi-value"),
                    ui.div(
                        ui.span(band_lbl, class_=f"badge {band_cls} me-1"),
                        ui.span(tier_lbl, class_=f"badge {tier_cls}"),
                        class_="mb-1",
                    ),
                    ui.div(gt_line, class_="kpi-sub"),
                    class_=card_cls,
                )
            )

        # Build full structured results table
        table_rows = []
        regime_key = "known" if is_known else "unseen"
        for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
            if t_col not in preds:
                continue
            is_exp_target = (t_col in ("organic_matter_pct", "nitrate_n_mg_kg")) or (
                t_col == "moisture_content_pct" and (not is_known or is_partial)
            )
            if is_exp_target and not show_exp:
                continue

            val = preds[t_col]
            band_lbl, band_cls = agronomic_band(t_col, val, crop=active_crop, district_kb=dist_kb)
            tier_lbl, tier_cls = deployment_tier_badge(t_col, is_known, is_partial)
            gt_cell = f"{gt.get(t_col)} {unit}" if (gt and gt.get(t_col) not in (None, "")) else "—"
            err_cell = "—"
            if gt and gt.get(t_col) not in (None, ""):
                try:
                    diff = val - float(gt[t_col])
                    err_cell = f"{diff:+.2f} {unit}"
                except ValueError:
                    pass

            table_rows.append(
                ui.tags.tr(
                    ui.tags.td(ui.tags.strong(label)),
                    ui.tags.td(f"{val:.2f} {unit}"),
                    ui.tags.td(ui.span(band_lbl, class_=f"badge {band_cls}")),
                    ui.tags.td(ui.span(tier_lbl, class_=f"badge {tier_cls}")),
                    ui.tags.td(VALIDATION_MAE[regime_key][t_col]),
                    ui.tags.td(gt_cell),
                    ui.tags.td(err_cell),
                )
            )

        if show_exp and "texture_class" in preds:
            gt_tex = gt.get("texture_class", "—") if gt else "—"
            table_rows.append(
                ui.tags.tr(
                    ui.tags.td(ui.tags.strong("Soil Texture")),
                    ui.tags.td(f"{preds['texture_class']} ({preds.get('texture_confidence', 0)*100:.0f}%)"),
                    ui.tags.td(ui.span("5-Class", class_="badge bg-light text-dark")),
                    ui.tags.td(ui.span("Experimental", class_="badge bg-secondary")),
                    ui.tags.td("Acc ~36–39% (Top-2 ~62%)"),
                    ui.tags.td(str(gt_tex)),
                    ui.tags.td("Match" if str(gt_tex) == preds["texture_class"] else ("—" if gt_tex == "—" else "Mismatch")),
                )
            )

        tbl = ui.tags.table(
            ui.tags.thead(
                ui.tags.tr(
                    ui.tags.th("Soil Property"),
                    ui.tags.th("Predicted"),
                    ui.tags.th("Agronomic Band"),
                    ui.tags.th("Confidence Tier"),
                    ui.tags.th("Expected Error (CV)"),
                    ui.tags.th("Lab Truth"),
                    ui.tags.th("Diff (Pred − Truth)"),
                )
            ),
            ui.tags.tbody(*table_rows),
            class_="table table-striped table-hover align-middle mt-2",
        )

        # Generate district- & crop-specific Interpretation & Fertilizer Recommendations
        advisory = generate_sample_advisory(
            preds=preds,
            district_code=reg_code,
            target_crop=active_crop,
            coffee_stage=input.coffee_stage(),
            district_profile=dist_prof,
            is_known_region=is_known,
        )

        interp_items = [
            ui.tags.li(
                ui.span(item["parameter"], class_="fw-bold me-1"),
                ui.span(item["status"], class_=f"badge {item['badge']} me-2"),
                ui.span(item["text"]),
                class_="list-group-item",
            )
            for item in advisory["interpretations"]
        ]
        rec_items = [
            ui.tags.li(
                ui.span(item["priority"], class_=f"badge {item['badge']} me-2"),
                ui.tags.strong(item["action"] + ": "),
                ui.span(item["detail"]),
                class_="list-group-item",
            )
            for item in advisory["recommendations"]
        ]

        stage_suffix = (
            f" — {'Mature ≥2.5 yrs' if input.coffee_stage() == 'mature' else 'Young / Transplanting'}"
            if is_coffee_crop(active_crop) else ""
        )
        rep_badge = (
            ui.span(f"Regional Advisory: {advisory['district_name']}", class_="badge bg-success ms-2")
            if dist_kb else ui.span("General Uganda Thresholds", class_="badge bg-secondary ms-2")
        )
        context_block = (
            ui.div(
                ui.tags.strong(f"District Agronomic Context — {advisory['district_name']}: "),
                advisory["district_lab_context"],
                class_="alert alert-light border mt-3 mb-0 py-2 px-3",
                style="font-size: 0.9rem;",
            )
            if advisory.get("district_lab_context") else ui.div()
        )

        advisory_section = ui.div(
            ui.div(
                ui.tags.strong("Agronomic Summary: "),
                advisory["headline"],
                class_="alert alert-warning py-2 px-3 mb-3" if advisory["priority_flags"] else "alert alert-success py-2 px-3 mb-3",
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header(
                        ui.span(f"Sample Interpretation ({active_crop}, Ideal pH {advisory['ideal_ph_range'][0]:.1f}–{advisory['ideal_ph_range'][1]:.1f})"),
                        rep_badge,
                    ),
                    ui.tags.ul(*interp_items, class_="list-group list-group-flush"),
                ),
                ui.card(
                    ui.card_header(
                        f"Recommended Fertilizer & Liming Plan ({active_crop}{stage_suffix})"
                    ),
                    ui.tags.ul(*rec_items, class_="list-group list-group-flush"),
                ),
                col_widths=[6, 6],
            ),
            context_block,
            class_="mt-3",
        )

        return ui.div(
            ui.div(banner_txt, class_=banner_cls),
            ui.layout_columns(*kpi_cards, class_="mb-3"),
            ui.card(
                ui.card_header(f"Detailed Soil Health Summary (Agronomic Thresholds — {active_crop})"),
                tbl,
            ),
            advisory_section,
        )

    @render.ui
    def district_advisory_panel():
        code = input.advisory_district()
        if not code or code not in DISTRICT_ADVISORIES:
            return ui.div("Select a district to view its interpretation and recommendations.", class_="alert alert-info")

        d = DISTRICT_ADVISORIES[code]
        om_ok = d["pct_opt"]["organic_matter_pct"] + d["pct_high_exc"]["organic_matter_pct"]
        crops_str = ", ".join(d["main_crops"])
        ph_pills = [
            ui.span(f"{c}: pH {lo:.1f}–{hi:.1f}", class_="badge bg-light text-dark border me-1")
            for c, (lo, hi) in d["ideal_ph_by_crop"].items()
        ]

        report_badge_bar = ui.div(
            ui.div(
                ui.span(f"Region: {d['region_report_name']}", class_="badge bg-success me-2"),
                ui.span(f"Main Crops: {crops_str}", class_="badge bg-primary me-2"),
                ui.span(f"Lime Cutoff: pH < {d['lime_ph_threshold']:.1f}", class_="badge bg-warning text-dark"),
                class_="mb-1",
            ),
            ui.div(
                ui.tags.small("Ideal Crop pH Bands: ", class_="text-muted me-1"),
                *ph_pills,
            ),
            class_="alert alert-light border py-2 px-3 mb-3",
        )

        kpi_strip = ui.layout_columns(
            ui.div(ui.div("Samples Analyzed", class_="kpi-label"), ui.div(str(d["n_samples"]), class_="kpi-value"), ui.div(d["subregion"], class_="kpi-sub"), class_="kpi-card"),
            ui.div(ui.div(f"Below Lime pH (<{d['lime_ph_threshold']:.1f})", class_="kpi-label"), ui.div(f"{d['pct_below_lime']:.0f}%", class_="kpi-value"), ui.div(f"Mean pH {d['stats']['soil_ph']['mean']:.2f}", class_="kpi-sub"), class_="kpi-card screening" if d["pct_below_lime"] >= 25 else "kpi-card"),
            ui.div(ui.div("Low Phosphorus (<20)", class_="kpi-label"), ui.div(f"{d['pct_low']['phosphorus_p_mg_kg']:.0f}%", class_="kpi-value"), ui.div(f"Mean P {d['stats']['phosphorus_p_mg_kg']['mean']:.1f} mg/kg", class_="kpi-sub"), class_="kpi-card screening" if d["pct_low"]["phosphorus_p_mg_kg"] >= 40 else "kpi-card"),
            ui.div(ui.div("Low Potassium (<100)", class_="kpi-label"), ui.div(f"{d['pct_low']['potassium_k_mg_kg']:.0f}%", class_="kpi-value"), ui.div(f"Mean K {d['stats']['potassium_k_mg_kg']['mean']:.1f} mg/kg", class_="kpi-sub"), class_="kpi-card screening" if d["pct_low"]["potassium_k_mg_kg"] >= 40 else "kpi-card"),
            ui.div(ui.div("Low Nitrogen (<20)", class_="kpi-label"), ui.div(f"{d['pct_low']['nitrate_n_mg_kg']:.0f}%", class_="kpi-value"), ui.div(f"Safe EC (<300): {d['pct_opt']['ec_us_cm']:.0f}%", class_="kpi-sub"), class_="kpi-card screening"),
            ui.div(ui.div("Opt/High OM (≥3%)", class_="kpi-label"), ui.div(f"{om_ok:.0f}%", class_="kpi-value"), ui.div(f"Mean OM {d['stats']['organic_matter_pct']['mean']:.2f}%", class_="kpi-sub"), class_="kpi-card"),
            class_="mb-3",
        )

        def _md_bold_to_ui(text: str):
            parts = text.split("**")
            nodes = []
            for idx, part in enumerate(parts):
                if idx % 2 == 1:
                    nodes.append(ui.tags.strong(part))
                else:
                    nodes.append(part)
            return ui.tags.li(*nodes, class_="list-group-item")

        interp_ul = ui.tags.ul(*[_md_bold_to_ui(b) for b in d["lab_interpretations"]], class_="list-group list-group-flush")
        rec_ul = ui.tags.ul(*[_md_bold_to_ui(r) for r in d["lab_recommendations"]], class_="list-group list-group-flush")

        # Distribution table across Jabba Low / Optimum / High / Excess bands
        dist_rows = []
        param_labels = [
            ("soil_ph", f"Soil pH ({d['default_crop']} ideal)", "pH"),
            ("ec_us_cm", "Electrical Conductivity", "uS/cm"),
            ("moisture_content_pct", "Moisture Content", "%"),
            ("nitrate_n_mg_kg", "Nitrate Nitrogen (N)", "mg/kg"),
            ("phosphorus_p_mg_kg", "Phosphorus (P)", "mg/kg"),
            ("potassium_k_mg_kg", "Potassium (K)", "mg/kg"),
            ("organic_matter_pct", "Organic Matter (OM)", "%"),
        ]
        for col, lbl, unit in param_labels:
            st = d["stats"][col]
            tc = d["tier_counts"][col]
            mae_v = d["model_mae"].get(col)
            mae_s = f"±{mae_v:.2f} {unit}" if mae_v is not None else "—"
            dist_rows.append(
                ui.tags.tr(
                    ui.tags.td(ui.tags.strong(lbl)),
                    ui.tags.td(f"{st['min']:.2f} – {st['max']:.2f}"),
                    ui.tags.td(f"{st['mean']:.2f} {unit}"),
                    ui.tags.td(ui.span(str(tc["low"]), class_="badge bg-danger" if tc["low"] > 0 else "badge bg-light text-dark")),
                    ui.tags.td(ui.span(str(tc["optimum"]), class_="badge bg-success" if tc["optimum"] > 0 else "badge bg-light text-dark")),
                    ui.tags.td(ui.span(str(tc["high"]), class_="badge bg-primary" if tc["high"] > 0 else "badge bg-light text-dark")),
                    ui.tags.td(ui.span(str(tc["excess"]), class_="badge bg-warning text-dark" if tc["excess"] > 0 else "badge bg-light text-dark")),
                    ui.tags.td(mae_s),
                )
            )

        dist_tbl = ui.tags.table(
            ui.tags.thead(
                ui.tags.tr(
                    ui.tags.th("Parameter"),
                    ui.tags.th("Range (Min – Max)"),
                    ui.tags.th("District Mean"),
                    ui.tags.th("Low"),
                    ui.tags.th("Optimum"),
                    ui.tags.th("High"),
                    ui.tags.th("Excess"),
                    ui.tags.th("Region-Aware Model MAE"),
                )
            ),
            ui.tags.tbody(*dist_rows),
            class_="table table-sm table-striped align-middle mb-0",
        )

        return ui.div(
            report_badge_bar,
            kpi_strip,
            ui.div(
                ui.tags.strong(f"Regional Soil Health Conclusion — {d['name']} ({d['code']}): "),
                d["lab_conclusion"],
                class_="mode-banner mb-3",
            ),
            ui.layout_columns(
                ui.card(
                    ui.card_header(f"District Soil Health Interpretation — {d['name']} District"),
                    interp_ul,
                ),
                ui.card(
                    ui.card_header(f"Crop- & District-Specific Recommendations ({crops_str}) — {d['name']}"),
                    rec_ul,
                ),
                col_widths=[6, 6],
                class_="mb-3",
            ),
            ui.card(
                ui.card_header(f"District Soil Chemistry Breakdown — {d['name']} (n={d['n_samples']}, Default Crop: {d['default_crop']})"),
                dist_tbl,
            ),
        )

    @render.ui
    def uganda_map_ui():
        color_by = input.map_color_by()
        state = last_result.get()
        active_region = None
        if state and not state.get("error"):
            rc = state.get("region_code")
            if rc and rc in UGANDA_DISTRICTS:
                active_region = rc

        data_json = json.dumps(REGIONAL_MAP_DATA)
        active_json = json.dumps(active_region)
        color_by_json = json.dumps(color_by)

        js_code = f"""
        (function() {{
            const containerId = "uganda_leaflet_map";
            const el = document.getElementById(containerId);
            if (!el) return;
            if (typeof L === "undefined") {{
                el.innerHTML = '<div class="alert alert-warning m-3">Leaflet map library requires internet access to load OpenStreetMap tiles. District data table is shown below.</div>';
                return;
            }}
            if (el._leaflet_map_instance) {{
                el._leaflet_map_instance.remove();
            }}

            const districts = {data_json};
            const activeReg = {active_json};
            const colorBy = {color_by_json};

            const map = L.map(containerId, {{ scrollWheelZoom: true }}).setView([1.05, 32.35], 7);
            el._leaflet_map_instance = map;

            L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
                maxZoom: 18,
                attribution: "&copy; OpenStreetMap contributors"
            }}).addTo(map);

            // Continuous Viridis-inspired color ramp for numeric soil metrics
            function interpColor(t) {{
                const stops = [
                    [49, 130, 189],
                    [44, 162, 95],
                    [254, 178, 76],
                    [227, 26, 28]
                ];
                const clamped = Math.max(0, Math.min(1, t));
                const scaled = clamped * (stops.length - 1);
                const idx = Math.min(stops.length - 2, Math.floor(scaled));
                const frac = scaled - idx;
                const c0 = stops[idx], c1 = stops[idx + 1];
                const r = Math.round(c0[0] + frac * (c1[0] - c0[0]));
                const g = Math.round(c0[1] + frac * (c1[1] - c0[1]));
                const b = Math.round(c0[2] + frac * (c1[2] - c0[2]));
                return `rgb(${{r}},${{g}},${{b}})`;
            }}

            let minV = Infinity, maxV = -Infinity;
            if (colorBy !== "subregion") {{
                districts.forEach(d => {{
                    const v = Number(d[colorBy]);
                    if (v < minV) minV = v;
                    if (v > maxV) maxV = v;
                }});
            }}

            const metricLabels = {{
                n_samples: "Samples (N)",
                mean_p: "Mean P (mg/kg)",
                mean_ph: "Mean pH",
                mean_ec: "Mean EC (uS/cm)",
                mean_k: "Mean K (mg/kg)",
                mean_moist: "Mean Moisture (%)"
            }};

            districts.forEach(d => {{
                const isActive = (activeReg && d.code === activeReg);
                let fillCol = d.subregion_color;
                if (colorBy !== "subregion") {{
                    const t = (maxV > minV) ? (Number(d[colorBy]) - minV) / (maxV - minV) : 0.5;
                    fillCol = interpColor(t);
                }}
                const radius = 8 + Math.sqrt(d.n_samples) * 2.2;

                const marker = L.circleMarker([d.lat, d.lon], {{
                    radius: isActive ? radius + 4 : radius,
                    fillColor: fillCol,
                    color: isActive ? "#ffb703" : "#1b4332",
                    weight: isActive ? 4 : 1.6,
                    opacity: 1.0,
                    fillOpacity: isActive ? 0.92 : 0.78
                }}).addTo(map);

                const activeTag = isActive ? '<span style="background:#ffb703;color:#000;padding:1px 6px;border-radius:4px;font-weight:700;font-size:11px;margin-left:6px;">ACTIVE SAMPLE</span>' : '';
                const maeLine = (d.mae_p !== null)
                    ? `<hr style="margin:6px 0;"/><b>Region-Aware Model MAE:</b><br/>P: ±${{d.mae_p}} mg/kg &nbsp;|&nbsp; pH: ±${{d.mae_ph}} &nbsp;|&nbsp; EC: ±${{d.mae_ec}} uS/cm`
                    : '';
                const popupHtml = `
                    <div style="min-width:225px;font-size:12.5px;line-height:1.45;">
                        <div style="font-size:14px;font-weight:700;color:#1b4332;">${{d.name}} (${{d.code}})${{activeTag}}</div>
                        <div style="color:#52606d;margin-bottom:4px;">${{d.subregion}}</div>
                        <div style="color:#1b4332;font-size:11.5px;margin-bottom:5px;"><b>Main Crops:</b> ${{d.main_crops}}</div>
                        <b>Samples Collected:</b> ${{d.n_samples}} (${{d.n_oof}} clean 4-photo OOF)<br/>
                        <b>Mean Phosphorus-P:</b> ${{d.mean_p}} mg/kg<br/>
                        <b>Mean Soil pH:</b> ${{d.mean_ph}}<br/>
                        <b>Mean EC:</b> ${{d.mean_ec}} uS/cm<br/>
                        <b>Mean Potassium-K:</b> ${{d.mean_k}} mg/kg<br/>
                        <b>Mean Moisture:</b> ${{d.mean_moist}}%
                        ${{maeLine}}
                    </div>
                `;
                marker.bindPopup(popupHtml);
                marker.bindTooltip(`${{d.name}} (${{d.code}}) — n=${{d.n_samples}}`, {{ direction: "top" }});
                if (isActive) {{
                    marker.bringToFront();
                }}
            }});

            // Legend control
            const legend = L.control({{ position: "bottomright" }});
            legend.onAdd = function() {{
                const div = L.DomUtil.create("div");
                div.style.background = "rgba(255,255,255,0.94)";
                div.style.padding = "8px 11px";
                div.style.borderRadius = "8px";
                div.style.boxShadow = "0 1px 6px rgba(0,0,0,0.2)";
                div.style.fontSize = "11.5px";
                if (colorBy === "subregion") {{
                    const seen = {{}};
                    let html = "<b>Sub-Regions</b><br/>";
                    districts.forEach(d => {{
                        if (!seen[d.subregion]) {{
                            seen[d.subregion] = true;
                            html += `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${{d.subregion_color}};margin-right:6px;"></span>${{d.subregion}}<br/>`;
                        }}
                    }});
                    div.innerHTML = html;
                }} else {{
                    div.innerHTML = `
                        <b>${{metricLabels[colorBy]}}</b><br/>
                        <div style="width:130px;height:10px;margin:4px 0;border-radius:4px;background:linear-gradient(to right, rgb(49,130,189), rgb(44,162,95), rgb(254,178,76), rgb(227,26,28));"></div>
                        <div style="display:flex;justify-content:space-between;"><span>${{minV.toFixed(1)}}</span><span>${{maxV.toFixed(1)}}</span></div>
                    `;
                }}
                return div;
            }};
            legend.addTo(map);

            // Auto-fix tile sizing whenever the Bootstrap tab becomes visible or window resizes
            if (typeof ResizeObserver !== "undefined") {{
                const ro = new ResizeObserver(() => map.invalidateSize());
                ro.observe(el);
            }}
            setTimeout(() => map.invalidateSize(), 250);
        }})();
        """

        return ui.div(
            ui.div(
                id="uganda_leaflet_map",
                style="height: 520px; width: 100%; border-radius: 10px; border: 1px solid #d0d7de; z-index: 1;",
            ),
            ui.tags.script(js_code),
        )

    @render.ui
    def district_summary_table():
        state = last_result.get()
        active_region = state.get("region_code") if (state and not state.get("error")) else None
        rows = []
        for d in REGIONAL_MAP_DATA:
            is_act = (active_region == d["code"])
            tr_cls = "table-warning fw-semibold" if is_act else ""
            rows.append(
                ui.tags.tr(
                    ui.tags.td(ui.tags.strong(f"{d['name']} ({d['code']})")),
                    ui.tags.td(d["subregion"]),
                    ui.tags.td(str(d["n_samples"])),
                    ui.tags.td(f"{d['mean_p']:.1f}"),
                    ui.tags.td(f"{d['mean_ph']:.2f}"),
                    ui.tags.td(f"{d['mean_ec']:.1f}"),
                    ui.tags.td(f"{d['mean_k']:.1f}"),
                    ui.tags.td(f"{d['mean_moist']:.1f}%"),
                    ui.tags.td(f"±{d['mae_p']:.1f} / ±{d['mae_ph']:.2f} / ±{d['mae_ec']:.0f}" if d["mae_p"] is not None else "—"),
                    class_=tr_cls,
                )
            )
        return ui.tags.table(
            ui.tags.thead(
                ui.tags.tr(
                    ui.tags.th("District (Code)"),
                    ui.tags.th("Sub-Region"),
                    ui.tags.th("Samples"),
                    ui.tags.th("Mean P (mg/kg)"),
                    ui.tags.th("Mean pH"),
                    ui.tags.th("Mean EC (uS/cm)"),
                    ui.tags.th("Mean K (mg/kg)"),
                    ui.tags.th("Mean Moist"),
                    ui.tags.th("Model MAE (P / pH / EC)"),
                )
            ),
            ui.tags.tbody(*rows),
            class_="table table-sm table-striped table-hover align-middle mb-0",
        )

    @render.image(delete_file=True)
    def roi_preview_img():
        state = last_result.get()
        if not state or state.get("error") or not state.get("previews"):
            return None

        previews = state["previews"]
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
        titles = {
            "dried_sample": "1. Dried Soil ROI",
            "nitrate": "2. Nitrate Tube ROI",
            "phosphorus": "3. Phosphorus Tube ROI",
            "potassium": "4. Potassium Tube ROI",
        }
        for ax, t in zip(axes, ALL_IMAGE_TYPES):
            if t in previews and previews[t] is not None:
                im = previews[t]
                h, w = im.shape[:2]
                sc = 480.0 / max(h, w)
                if sc < 1.0:
                    im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ax.set_title(titles[t], fontsize=10, fontweight="bold")
            else:
                ax.text(0.5, 0.5, f"{titles[t]}\n(Not provided)", ha="center", va="center", color="#666")
            ax.axis("off")

        plt.tight_layout()
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_path = tmp.name
        tmp.close()
        plt.savefig(tmp_path, dpi=130)
        plt.close(fig)
        return {"src": tmp_path, "width": "100%", "alt": "Segmented ROI Preview"}

    @render.image(delete_file=False)
    def bench_chart_1():
        p = os.path.join(MODEL_DIR, "01_loro_vs_random_vs_region_aware.png")
        return {"src": p, "width": "100%", "alt": "Three-Regime Benchmark"} if os.path.exists(p) else None

    @render.image(delete_file=False)
    def bench_chart_2():
        p = os.path.join(MODEL_DIR, "02_regional_bias_before_after.png")
        return {"src": p, "width": "100%", "alt": "Regional Bias Reduction"} if os.path.exists(p) else None

    @render.image(delete_file=False)
    def bench_chart_3():
        p = os.path.join(MODEL_DIR, "03_loro_per_region_mae.png")
        return {"src": p, "width": "100%", "alt": "LORO Per-Region MAE"} if os.path.exists(p) else None

    @render.download(filename="soil_health_prediction.csv")
    def download_csv():
        state = last_result.get()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["sample", "district", "target_crop", "mode", "property", "predicted", "unit", "agronomic_band", "confidence_tier", "lab_truth"])
        if state and not state.get("error"):
            res = state["result"]
            preds = res["predictions"]
            gt = state.get("ground_truth") or {}
            reg_code = state.get("region_code")
            dist_kb = get_district_kb(reg_code) if (reg_code and reg_code != "__UNSEEN__") else None
            active_crop = input.target_crop() or (dist_kb["default_crop"] if dist_kb else "Robusta Coffee")
            dist_name = dist_kb["name"] if dist_kb else "Unseen"
            for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
                if t_col in preds:
                    band, _ = agronomic_band(t_col, preds[t_col], crop=active_crop, district_kb=dist_kb)
                    tier, _ = deployment_tier_badge(t_col, res["is_known_region"], res["is_partial"])
                    w.writerow([
                        state["sample_label"], dist_name, active_crop, res["mode"], label,
                        round(preds[t_col], 2), unit, band, tier, gt.get(t_col, ""),
                    ])
            if "texture_class" in preds:
                w.writerow([
                    state["sample_label"], dist_name, active_crop, res["mode"], "Soil Texture",
                    preds["texture_class"], "", "", "Experimental", gt.get("texture_class", ""),
                ])
        yield buf.getvalue()

    @render.download(filename="soil_health_advisory_report.md")
    def download_advisory_md():
        state = last_result.get()
        if not state or state.get("error"):
            yield "# Soil Health Advisory Report\n\nNo prediction available yet.\n"
            return
        res = state["result"]
        preds = res["predictions"]
        reg_code = state.get("region_code")
        dist_kb = get_district_kb(reg_code) if (reg_code and reg_code != "__UNSEEN__") else None
        dist_prof = DISTRICT_ADVISORIES.get(reg_code) if reg_code in DISTRICT_ADVISORIES else None
        active_crop = input.target_crop() or (dist_kb["default_crop"] if dist_kb else "Robusta Coffee")
        advisory = generate_sample_advisory(
            preds=preds,
            district_code=reg_code,
            target_crop=active_crop,
            coffee_stage=input.coffee_stage(),
            district_profile=dist_prof,
            is_known_region=res["is_known_region"],
        )
        lines = [
            f"# Soil Health Advisory Report — {state['sample_label']}",
            f"- **District:** `{advisory['district_name']}`",
            f"- **Target Crop:** `{active_crop}` (Ideal pH `{advisory['ideal_ph_range'][0]:.1f}–{advisory['ideal_ph_range'][1]:.1f}`)",
            f"- **Inference Mode:** `{res['mode']}`",
        ]
        if is_coffee_crop(active_crop):
            lines.append(f"- **Coffee Stage:** `{'Mature Coffee (>=2.5 yrs)' if input.coffee_stage() == 'mature' else 'Young Coffee / Transplanting'}`")
        lines.extend([
            f"- **Summary:** {advisory['headline']}",
            "",
            f"## Predicted Values (Agronomic Thresholds — {active_crop})",
            "| Parameter | Predicted | Agronomic Band | Confidence Tier |",
            "| :--- | ---: | :--- | :--- |",
        ])
        for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
            if t_col in preds:
                band, _ = agronomic_band(t_col, preds[t_col], crop=active_crop, district_kb=dist_kb)
                tier, _ = deployment_tier_badge(t_col, res["is_known_region"], res["is_partial"])
                lines.append(f"| **{label}** | `{preds[t_col]:.2f} {unit}` | {band} | {tier} |")

        lines.extend(["", "## Sample Interpretation"])
        for it in advisory["interpretations"]:
            lines.append(f"- **{it['parameter']} ({it['status']}):** {it['text']}")

        lines.extend(["", f"## Recommended Fertilizer & Liming Plan ({active_crop})"])
        for rc in advisory["recommendations"]:
            lines.append(f"- **[{rc['priority']}] {rc['action']}:** {rc['detail']}")

        if dist_prof:
            lines.extend([
                "",
                f"## District Agronomic Context — {dist_prof['name']} ({dist_prof['code']}, n={dist_prof['n_samples']})",
                dist_prof["lab_conclusion"],
            ])
        yield "\n".join(lines) + "\n"


app = App(app_ui, server)

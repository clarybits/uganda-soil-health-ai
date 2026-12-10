#!/usr/bin/env python3
"""
Agronomic Interpretation & Fertilizer Recommendation Engine (`agronomy_advisory.py`)
Powered by all 6 official Jabba Soil Laboratories Regional Soil Health Reports:
  1. Masaka Region   (JEL/MAK_AI/26/001-100): Kalungu, Kyotera, Lwengo
  2. Mbale Region    (JEL/MAK_AI/26/101-200): Bulambuli, Mbale, Namisindwa
  3. Iganga Region   (JEL/MAK_AI/26/201-300): Iganga, Luuka, Bugweri
  4. Gulu Region     (JEL/MAK_AI/26/302-400): Oyam, Amuru, Nwoya
  5. Mubende Region  (JEL/MAK_AI/26/402-501): Mubende, Kyegegwa, Kassanda
  6. Bushenyi Region (JEL/MAK_AI/26/502-601): Bushenyi, Mitooma, Rubirizi

Provides:
  1. Official Jabba Soil Laboratories crop- and district-specific thresholds (`Low / Optimum / High / Excess`)
     for Soil pH (tailored to target crop & district), EC, Moisture Content, Nitrate-N, Available P,
     Available K, and Soil Organic Matter.
  2. Sample-level Interpretation & Actionable Fertilizer/Liming Prescriptions tailored to
     predicted soil chemistry, district origin, target crop (Robusta/Arabica Coffee, Bananas,
     Maize, Beans, Soybeans, Groundnuts, Cassava), coffee growth stage, and soil texture leaching risk.
  3. Verified District-Level Soil Health Profiles combining all 6 Jabba regional reports
     (`regional_reports_kb.json`) with live `manifest.csv` statistics and model OOF MAE.

Run standalone to regenerate the complete 18-district Markdown advisory report:
    python3 agronomy_advisory.py
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")
KB_PATH = os.path.join(SCRIPT_DIR, "regional_reports_kb.json")

# Known lab_no prefix typo / abbreviation normalizations
REGION_ALIASES = {
    "AMU": "AMURU",
    "LG": "IG",
    "MDB": "MBD",
}

ALL_SUPPORTED_CROPS = [
    "Robusta Coffee",
    "Arabica Coffee",
    "Coffee",
    "Bananas",
    "Maize",
    "Beans",
    "Soybeans",
    "Groundnuts",
    "Cassava",
]

DEFAULT_IDEAL_PH_BY_CROP = {
    "Robusta Coffee": (5.0, 6.0),
    "Coffee":         (5.0, 6.0),
    "Arabica Coffee": (5.4, 6.0),
    "Bananas":        (5.6, 7.2),
    "Maize":          (5.5, 7.2),
    "Beans":          (5.5, 7.0),
    "Soybeans":       (5.5, 7.0),
    "Groundnuts":     (6.0, 6.8),
    "Cassava":        (5.5, 6.5),
}

TEXTURE_READABLE = {
    "sandy_clay": "Sandy Clay (SC)",
    "sandy_clay_loam": "Sandy Clay Loam (SCL)",
    "clay_loam": "Clay Loam (CL)",
    "sandy_loam_soil": "Sandy Loam (SL)",
    "sandy_soil": "Sand (S)",
    "loamy_sand_soil": "Loamy Sand (LS)",
    "silty_clay": "Silty Clay (SiC)",
    "silty_clay_loam": "Silty Clay Loam (SiCL)",
    "loam_soil": "Loam (L)",
}


def load_regional_kb(kb_path: str = KB_PATH) -> dict:
    """Loads the structured 6-report Jabba Soil Laboratories knowledge base JSON."""
    if not os.path.exists(kb_path):
        raise FileNotFoundError(
            f"Regional reports knowledge base not found at {kb_path}. "
            "Ensure `regional_reports_kb.json` is present alongside `agronomy_advisory.py`."
        )
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)


REGIONAL_KB = load_regional_kb()

# Single source of truth for all 18 districts (including BG = Bugweri, 0.6167, 33.6167)
UGANDA_DISTRICTS = {
    code: {
        "name": entry["name"],
        "subregion": entry["subregion"],
        "lat": entry["lat"],
        "lon": entry["lon"],
        "region_report_name": entry["region_report_name"],
        "report_ref": entry["report_ref"],
        "issue_no": entry["issue_no"],
        "issued_date": entry["issued_date"],
        "main_crops": list(entry["main_crops"]),
        "default_crop": entry["default_crop"],
        "lime_ph_threshold": float(entry["lime_ph_threshold"]),
    }
    for code, entry in REGIONAL_KB["districts"].items()
}


def extract_region_code(lab_no: str) -> str:
    s = (lab_no or "").strip()
    m = re.match(r"^([A-Za-z]+)", s)
    if not m:
        return "OTHER"
    code = m.group(1).upper()
    code = REGION_ALIASES.get(code, code)
    if code in ("UNMARKED", "RUTH", "BY"):
        return "OTHER"
    return code


def get_district_kb(district_code: str = None) -> dict:
    """Returns the verified Jabba regional report entry for a normalized district code, or None."""
    if not district_code:
        return None
    norm = REGION_ALIASES.get(district_code.upper().strip(), district_code.upper().strip())
    return REGIONAL_KB["districts"].get(norm)


def is_coffee_crop(crop: str) -> bool:
    return "coffee" in (crop or "").lower()


def get_crop_ph_bounds(crop: str = None, district_kb: dict = None) -> tuple[float, float]:
    """Resolves `(ideal_low, ideal_high)` Soil pH bounds for the selected crop and district."""
    eff_crop = crop or (district_kb["default_crop"] if district_kb else "Robusta Coffee")
    if district_kb and eff_crop in district_kb.get("ideal_ph_by_crop", {}):
        lo, hi = district_kb["ideal_ph_by_crop"][eff_crop]
        return float(lo), float(hi)
    return DEFAULT_IDEAL_PH_BY_CROP.get(eff_crop, (5.0, 6.0))


def get_crop_lime_cutoff(crop: str = None, district_kb: dict = None) -> float:
    """Returns the pH cutoff below which agricultural liming is triggered for this crop & district."""
    eff_crop = crop or (district_kb["default_crop"] if district_kb else "Robusta Coffee")
    lo, _ = get_crop_ph_bounds(eff_crop, district_kb)
    if eff_crop in ("Robusta Coffee", "Coffee"):
        return 5.0
    if eff_crop == "Arabica Coffee":
        return 5.4
    if eff_crop in ("Groundnuts", "Bananas", "Maize", "Beans", "Soybeans", "Cassava"):
        return 5.5
    return lo


# ====================================================================================================
# 1. OFFICIAL JABBA SOIL LABORATORIES THRESHOLDS (CROP- & DISTRICT-AWARE)
# ====================================================================================================

def classify_jabba_band(
    target_col: str,
    val: float,
    crop: str = None,
    district_kb: dict = None,
) -> tuple[str, str, str]:
    """
    Classifies a soil parameter according to Jabba Soil Laboratories' official standards
    across all 6 regional reports.
    Returns `(tier_key, display_label, bootstrap_badge_class)` where `tier_key` is one of
    `'low'`, `'optimum'`, `'high'`, `'excess'`.
    """
    if target_col == "soil_ph":
        lo, hi = get_crop_ph_bounds(crop, district_kb)
        if val < lo:
            return "low", f"Acidic / Low (<{lo:.1f})", "bg-danger"
        if val <= hi:
            return "optimum", f"Optimum ({lo:.1f}–{hi:.1f})", "bg-success"
        return "high", f"High / Alkaline (>{hi:.1f})", "bg-warning text-dark"

    if target_col == "ec_us_cm":
        if val < 300.0:
            return "optimum", "Optimum (<300, Safe)", "bg-success"
        if val <= 3000.0:
            return "high", "High (300–3000)", "bg-warning text-dark"
        return "excess", "Excess (>3000)", "bg-danger"

    if target_col == "moisture_content_pct":
        if val < 9.0:
            return "low", "Low / Dry (<9%)", "bg-danger"
        if val <= 20.0:
            return "optimum", "Optimum (9–20%)", "bg-success"
        if val <= 30.0:
            return "high", "High (20–30%)", "bg-info text-dark"
        return "excess", "Excess (>30%)", "bg-warning text-dark"

    if target_col == "nitrate_n_mg_kg":
        if val < 20.0:
            return "low", "Low (0–19)", "bg-danger"
        if val <= 40.0:
            return "optimum", "Optimum (20–40)", "bg-success"
        if val <= 60.0:
            return "high", "High (41–60)", "bg-primary"
        return "excess", "Very High / Excess (60+)", "bg-warning text-dark"

    if target_col == "phosphorus_p_mg_kg":
        if val < 20.0:
            return "low", "Low (0–19)", "bg-danger"
        if val <= 40.0:
            return "optimum", "Optimum (20–40)", "bg-success"
        if val <= 60.0:
            return "high", "High (41–60)", "bg-primary"
        return "excess", "Very High / Excess (60+)", "bg-warning text-dark"

    if target_col == "potassium_k_mg_kg":
        if val < 100.0:
            return "low", "Low (0–99)", "bg-danger"
        if val <= 150.0:
            return "optimum", "Optimum (100–150)", "bg-success"
        if val <= 200.0:
            return "high", "High (150–200)", "bg-primary"
        return "excess", "Very High / Excess (200+)", "bg-warning text-dark"

    if target_col == "organic_matter_pct":
        if val < 3.0:
            return "low", "Low (0–3.0%)", "bg-danger"
        if val <= 4.5:
            return "optimum", "Optimum (3.0–4.5%)", "bg-success"
        if val <= 6.0:
            return "high", "High (4.6–6.0%)", "bg-primary"
        return "excess", "Very High (6.0%+)", "bg-info text-dark"

    return "optimum", "-", "bg-secondary"


# ====================================================================================================
# 2. SAMPLE-LEVEL DISTRICT- & CROP-SPECIFIC INTERPRETATION & PRESCRIPTIVE ENGINE
# ====================================================================================================

def generate_sample_advisory(
    preds: dict,
    district_code: str = None,
    target_crop: str = None,
    coffee_stage: str = "mature",
    district_profile: dict = None,
    is_known_region: bool = True,
) -> dict:
    """
    Generates farmer-ready Soil Test Interpretation bullets and Actionable Crop-Specific
    Fertilizer & Liming Prescriptions calibrated to Jabba Soil Laboratories' 6 regional reports.

    Args:
        preds: dict of predicted soil properties (keys matching CONTINUOUS_TARGETS + optional texture_class)
        district_code: normalized district code (e.g. 'KLG', 'OYAM', 'RUB', 'BUL', 'BG') or None
        target_crop: target crop name (defaults to the district's primary crop in `regional_reports_kb.json`)
        coffee_stage: 'mature' (>= 2.5 years) or 'young' (transplanting / young coffee) — used for coffee crops
        district_profile: optional district statistics dict from `build_all_district_advisories`
        is_known_region: whether the district is calibrated in the model

    Returns:
        dict with keys:
          `headline`, `target_crop`, `district_name`, `report_ref`, `region_report_name`,
          `ideal_ph_range`, `priority_flags`, `interpretations`, `recommendations`, `district_lab_context`
    """
    district_kb = get_district_kb(district_code)
    norm_code = (
        REGION_ALIASES.get(district_code.upper().strip(), district_code.upper().strip())
        if district_code else None
    )
    crop = target_crop or (district_kb["default_crop"] if district_kb else "Robusta Coffee")
    ph_lo, ph_hi = get_crop_ph_bounds(crop, district_kb)
    lime_cutoff = get_crop_lime_cutoff(crop, district_kb)
    is_legume = crop in ("Beans", "Soybeans", "Groundnuts")
    is_coffee = is_coffee_crop(crop)

    interpretations = []
    recommendations = []
    priority_flags = []

    ph = preds.get("soil_ph")
    ec = preds.get("ec_us_cm")
    mc = preds.get("moisture_content_pct")
    n_val = preds.get("nitrate_n_mg_kg")
    p_val = preds.get("phosphorus_p_mg_kg")
    k_val = preds.get("potassium_k_mg_kg")
    om = preds.get("organic_matter_pct")
    tex = preds.get("texture_class")

    # Effective Nitrogen deficit logic with Kyegegwa (`KYG`) high-contrast safeguard:
    # Only trigger district-prior N deficit when >=70% of that district's fields are N-deficient
    # (prevents false blanket N alerts in Kyegegwa where many plots are optimum/excess N).
    n_is_low = False
    n_is_high_excess = (n_val is not None and n_val > 40.0)
    n_note_source = ""
    if n_val is not None and n_val < 20.0:
        n_is_low = True
        n_note_source = f"predicted {n_val:.1f} mg/kg (<20)"
    if (
        norm_code != "KYG"
        and not n_is_high_excess
        and district_profile
        and district_profile["pct_low"]["nitrate_n_mg_kg"] >= 70.0
    ):
        n_is_low = True
        pct_n = district_profile["pct_low"]["nitrate_n_mg_kg"]
        n_note_source = f"{pct_n:.0f}% of {district_profile['name']} soils are N-deficient (<20 mg/kg)"

    k_is_low = (k_val is not None and k_val < 100.0)
    k_is_excess = (k_val is not None and k_val > 200.0)
    p_is_low = (p_val is not None and p_val < 20.0)
    p_is_high = (p_val is not None and 40.0 < p_val <= 60.0)
    p_is_excess = (p_val is not None and p_val > 60.0)
    ph_needs_lime = (ph is not None and ph < lime_cutoff)
    ph_slightly_low = (ph is not None and lime_cutoff <= ph < ph_lo)
    ph_is_high = (ph is not None and ph > ph_hi)
    ph_no_lime_zone = (ph is not None and ph > 6.5)

    is_pure_sand = tex in ("sandy_soil", "loamy_sand_soil")
    is_heavy_clay = tex in ("clay_loam", "sandy_clay", "silty_clay")

    # --- 1. Soil pH (Crop- & District-Specific) ---
    if ph is not None:
        if ph_needs_lime:
            priority_flags.append(f"Liming Required (pH {ph:.2f} < {lime_cutoff:.1f} for {crop})")
            legume_extra = (
                " Legumes and Rhizobium nitrogen-fixing bacteria are especially sensitive to acidity, causing poor nodulation."
                if is_legume else ""
            )
            interpretations.append({
                "parameter": "Soil pH",
                "status": f"Acidic (<{lime_cutoff:.1f})",
                "badge": "bg-danger",
                "text": (
                    f"Predicted pH is {ph:.2f}, below the {ph_lo:.1f}–{ph_hi:.1f} optimum for {crop}. "
                    "Acidic soils lock up available phosphorus, increase Aluminium toxicity, suppress microbial "
                    f"mineralization of organic matter, and reduce N, K, Ca, and Mg uptake.{legume_extra}"
                ),
            })
            # District-calibrated liming prescription
            if norm_code in ("BUS", "MT"):
                rate_note = (
                    "Apply 2.0–2.5+ tons/ha agricultural lime (severe acidity <4.2) "
                    if ph < 4.2 else "Apply 1.5–2.5 tons/ha agricultural lime (or Calcigrow >200–300 g/tree) "
                )
                lime_detail = (
                    f"{rate_note}incorporated 2–4 weeks before planting or mineral fertilizing. "
                    "Ankole soils (Bushenyi/Mitooma) experience widespread severe acidity where fertilizer alone gives poor returns without liming first."
                )
            elif is_coffee:
                lime_detail = (
                    f"Apply agricultural lime such as Calcigrow (granules) at >200 g per {crop.lower()} tree "
                    f"(mixed with fertilizer at transplanting or during top-dressing) to raise pH into the {ph_lo:.1f}–{ph_hi:.1f} range and unlock phosphorus."
                )
            elif crop == "Bananas":
                lime_detail = (
                    "Apply agricultural lime (1–2 tons/ha broadcast and incorporated, or 200–300 g Calcigrow/mat) "
                    "before mineral fertilizing to raise pH toward the 5.6–7.5 banana optimum."
                )
            elif crop == "Groundnuts":
                lime_detail = (
                    "Apply agricultural lime (400–800 kg/acre or 1–2 tons/ha) 2–4 weeks before planting — "
                    "neutralizing acidity and supplying Calcium prevents empty pods ('pops') in groundnuts."
                )
            else:
                lime_detail = (
                    f"Apply agricultural lime at 1–2 tons/ha (400–800 kg/acre) 2–4 weeks before planting {crop} "
                    f"to raise pH into {ph_lo:.1f}–{ph_hi:.1f}, prevent P lock-up, and support healthy root/microbial activity."
                )
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": f"Correct Soil Acidity with Agricultural Lime ({crop})",
                "detail": lime_detail,
            })
        elif ph_slightly_low:
            interpretations.append({
                "parameter": "Soil pH",
                "status": f"Slightly Below {crop} Ideal",
                "badge": "bg-warning text-dark",
                "text": (
                    f"Predicted pH is {ph:.2f} (slightly below the {ph_lo:.1f}–{ph_hi:.1f} ideal for {crop}, though above the {lime_cutoff:.1f} severe-acidity cutoff). "
                    "Use non-acidifying fertilizers (CAN, TSP) and organic manure/compost to gently buffer pH."
                ),
            })
            if crop == "Groundnuts":
                recommendations.append({
                    "priority": "Moderate",
                    "badge": "bg-warning text-dark",
                    "action": "Light Calcium / Lime Buffering for Groundnuts",
                    "detail": "Apply light agricultural lime or gypsum at pegging plus compost to keep pH close to 6.0–6.8 and support pod filling.",
                })
        elif ph_is_high or ph_no_lime_zone:
            interpretations.append({
                "parameter": "Soil pH",
                "status": f"High / Alkaline (>{ph_hi:.1f})",
                "badge": "bg-warning text-dark",
                "text": (
                    f"Predicted pH is {ph:.2f} (above the {ph_lo:.1f}–{ph_hi:.1f} ideal band for {crop}). "
                    "Do NOT apply agricultural lime or wood ash, which would raise pH further and risk micronutrient lock-up."
                ),
            })
            recommendations.append({
                "priority": "Info",
                "badge": "bg-info text-dark",
                "action": "Do Not Apply Lime or Wood Ash",
                "detail": "Soil pH is already high/near-neutral; skip agricultural lime and wood ash, and maintain organic mulch/compost to naturally buffer pH.",
            })
        else:
            interpretations.append({
                "parameter": "Soil pH",
                "status": "Optimum",
                "badge": "bg-success",
                "text": f"Predicted pH is {ph:.2f}, well within the {ph_lo:.1f}–{ph_hi:.1f} optimum range for {crop} nutrient availability.",
            })

    # --- 2. Phosphorus (P) — Including Volcanic Excess-P Protection (Bulambuli / Rubirizi) ---
    if p_val is not None:
        if p_is_low:
            priority_flags.append("Low Phosphorus (<20 mg/kg)")
            interpretations.append({
                "parameter": "Phosphorus (P)",
                "status": "Low",
                "badge": "bg-danger",
                "text": (
                    f"Predicted available Phosphorus is {p_val:.1f} mg/kg (Low; optimum 20–40 mg/kg). "
                    + (
                        f"Low phosphorus severely limits root nodulation, flowering, and pod set in {crop}."
                        if is_legume
                        else f"Low phosphorus restricts early root development, energy transfer, flowering, and yield in {crop}."
                    )
                ),
            })
            lime_combo = " Combine with agricultural lime so acidic soil does not fix the applied P." if ph_needs_lime else ""
            if is_coffee:
                if coffee_stage == "young":
                    recommendations.append({
                        "priority": "High",
                        "badge": "bg-danger",
                        "action": f"Phosphorus Build-Up (Priority for Young / Transplanting {crop})",
                        "detail": (
                            "Apply a high-phosphorus, low-acidifying fertilizer such as TSP (46% P), Yara Microp (29% P), "
                            f"NPK Panda Power (25% P), SSP (20% P), or Rock Phosphate (20% P) in the planting hole or root zone.{lime_combo}"
                        ),
                    })
                else:
                    recommendations.append({
                        "priority": "Moderate",
                        "badge": "bg-warning text-dark",
                        "action": f"Targeted Phosphorus Supplement (Mature {crop})",
                        "detail": (
                            "Phosphorus is most critical at transplanting and in young trees; for mature coffee (≥2.5 yrs), "
                            f"prioritize N & K and supply moderate P via NPK Expresso (22:6:12), NPK 17:17:17, or a light TSP/Yara Microp build-up.{lime_combo}"
                        ),
                    })
            elif crop == "Bananas":
                recommendations.append({
                    "priority": "Moderate",
                    "badge": "bg-warning text-dark",
                    "action": "Phosphorus Starter for Bananas",
                    "detail": f"Apply TSP (46% P), Yara Microp (29% P), or SSP (20% P) at planting/sucker establishment (100–150 g/mat) alongside compost.{lime_combo}",
                })
            elif is_legume:
                recommendations.append({
                    "priority": "High",
                    "badge": "bg-danger",
                    "action": f"Phosphorus Application for {crop} Nodulation & Pod Set",
                    "detail": f"Apply 40–50 kg/acre of TSP (46% P) or SSP (20% P) (or NPK Panda Power) in the furrow at planting to boost root nodulation and pod filling.{lime_combo}",
                })
            elif crop == "Maize":
                if not (n_is_low and k_is_low):
                    recommendations.append({
                        "priority": "High",
                        "badge": "bg-danger",
                        "action": "Basal Phosphorus at Maize Planting",
                        "detail": f"Apply 40–50 kg/acre of TSP (46% P), Yara Microp (29% P), or NPK Panda Power (25% P) in the planting hole/furrow (avoid DAP on acidic fields).{lime_combo}",
                    })
            elif crop == "Cassava":
                recommendations.append({
                    "priority": "Moderate",
                    "badge": "bg-warning text-dark",
                    "action": "Early Root Phosphorus for Cassava",
                    "detail": f"Include moderate P at planting (40–50 kg/acre NPK 17:17:17 or 30–40 kg/acre TSP) for strong early root establishment.{lime_combo}",
                })
        elif p_is_excess or (p_is_high and norm_code in ("BUL", "RUB")):
            zn_warn = (
                " Applying extra P fertilizers (DAP/TSP/NPK 17:17:17) wastes money and can lock up Zinc (Zn) and Iron (Fe) in volcanic soils."
                if norm_code in ("BUL", "RUB") or p_is_excess
                else " No additional phosphorus fertilizer is needed."
            )
            interpretations.append({
                "parameter": "Phosphorus (P)",
                "status": "Very High / Excess" if p_is_excess else "High (Volcanic P-Rich)",
                "badge": "bg-warning text-dark",
                "text": f"Predicted available Phosphorus is {p_val:.1f} mg/kg ({'>60 excess' if p_is_excess else '41–60 high'}).{zn_warn}",
            })
            recommendations.append({
                "priority": "Info",
                "badge": "bg-success",
                "action": "SKIP Phosphorus Fertilizers (Prevent Zinc/Iron Lock-Up)",
                "detail": (
                    "Available phosphorus is already high/excess — DO NOT apply DAP, TSP, SSP, or high-P NPK blends. "
                    "Save cost and prevent Zinc/Iron lock-up by focusing strictly on N, K, and pH management."
                ),
            })
        else:
            _, lbl, bdg = classify_jabba_band("phosphorus_p_mg_kg", p_val)
            interpretations.append({
                "parameter": "Phosphorus (P)",
                "status": lbl,
                "badge": bdg,
                "text": f"Predicted available Phosphorus is {p_val:.1f} mg/kg ({lbl}), adequate for {crop} root growth and yield.",
            })

    # --- 3. Potassium (K) & Nitrogen (N) — District- & Crop-Specific Nutrition Logic ---
    if k_val is not None:
        if k_is_low:
            priority_flags.append("Low Potassium (<100 mg/kg)")
            k_role = {
                "Bananas": "Bananas are extremely heavy potassium feeders — low K directly cuts bunch weight, finger size, and drought tolerance.",
                "Cassava": "Cassava relies heavily on potassium for starch synthesis and tuber bulking.",
                "Maize": "Low potassium weakens maize stalk strength (lodging risk), cob filling, and drought tolerance.",
            }.get(
                crop,
                f"Potassium is critical for {crop.lower()} fruit/grain quality, drought tolerance, and disease resistance.",
            )
            interpretations.append({
                "parameter": "Potassium (K)",
                "status": "Low",
                "badge": "bg-danger",
                "text": f"Predicted Potassium is {k_val:.1f} mg/kg (Low; optimum 100–150 mg/kg). {k_role}",
            })
        elif k_is_excess:
            k_extra = " (Kyegegwa shows extreme plot-to-plot K contrast — do NOT apply blanket MOP/SOP.)" if norm_code == "KYG" else ""
            interpretations.append({
                "parameter": "Potassium (K)",
                "status": "Very High / Excess",
                "badge": "bg-warning text-dark",
                "text": f"Predicted Potassium is {k_val:.1f} mg/kg (Excess >200 mg/kg). Additional MOP/SOP is not required this season.{k_extra}",
            })
        else:
            _, lbl, bdg = classify_jabba_band("potassium_k_mg_kg", k_val)
            interpretations.append({
                "parameter": "Potassium (K)",
                "status": lbl,
                "badge": bdg,
                "text": f"Predicted Potassium is {k_val:.1f} mg/kg ({lbl}), adequate for {crop} quality and resilience.",
            })

    if norm_code == "KYG" and (n_is_high_excess or k_is_excess):
        recommendations.append({
            "priority": "Info",
            "badge": "bg-info text-dark",
            "action": "Kyegegwa Safeguard — Avoid Blanket N or K Fertilization",
            "detail": (
                "Kyegegwa fields exhibit wide N and K variability (some gardens are severely depleted while neighbors are in excess). "
                "Skip N or K where values are already high/excess to avoid fertilizer waste and nutrient imbalance."
            ),
        })

    if n_is_low:
        if is_legume:
            interpretations.append({
                "parameter": "Nitrate-N (Legume Note)",
                "status": "Low (Fix Biologically)",
                "badge": "bg-info text-dark",
                "text": (
                    f"Low soil Nitrate-N ({n_note_source}). Because {crop} is a nitrogen-fixing legume, "
                    "do NOT apply heavy mineral nitrogen — instead support biological fixation with Rhizobium inoculant, adequate P, and optimum pH."
                ),
            })
        else:
            priority_flags.append("Nitrogen Deficit Risk (<20 mg/kg)")
            interpretations.append({
                "parameter": "Nitrate-N (Advisory)",
                "status": "Deficiency Risk",
                "badge": "bg-warning text-dark",
                "text": (
                    f"Nitrogen deficiency flag ({n_note_source}). {crop} responds strongly to nitrogen; low N causes leaf yellowing, "
                    "weak vegetative growth, and reduced yield. (Visual N prediction has low precision — confirm with leaf color/regional history.)"
                ),
            })

    split_note = (
        "Because this soil is sandy (high leaching risk), split mineral fertilizers into 3 small doses per season and apply heavy mulch."
        if is_pure_sand
        else "Apply in 2 split doses during the rainy season to minimize nutrient leaching."
    )
    ash_clause = " or clean wood ash" if not (ph_is_high or ph_no_lime_zone) else ""

    # Crop-specific N + K fertilizer prescriptions
    if is_legume:
        inoc_target = "Soybeans (essential in Northern Uganda)" if crop == "Soybeans" else crop
        recommendations.append({
            "priority": "High",
            "badge": "bg-success",
            "action": f"Biological Nitrogen Fixation for {crop} (Skip Heavy Mineral N)",
            "detail": (
                f"Inoculate {inoc_target} seeds with Rhizobium inoculant before planting and avoid heavy mineral N (CAN/Urea), "
                "which suppresses root nodules. Combine with adequate Phosphorus and pH ≥ 5.5 for maximum pod yield."
            ),
        })
        if k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": f"Potassium Supplementation for {crop}",
                "detail": f"Apply 20 kg/acre of MOP (60% K) or SOP (50% K){ash_clause} at planting to improve pod filling and drought tolerance.",
            })

    elif crop == "Bananas":
        if n_is_low and k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "High-Potassium + Nitrogen Program for Bananas",
                "detail": (
                    "Bananas demand heavy Potassium alongside Nitrogen: apply MOP (60% K) at 250–300 g/mat (150–200 kg K₂O/ha/year) "
                    f"plus CAN (26% N) at 150–200 g/mat, OR use Potassium Nitrate (13:0:46) / NPK Expresso (22:6:12){ash_clause}. {split_note}"
                ),
            })
        elif k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "Priority Potassium Build-Up for Bananas",
                "detail": f"Apply MOP (60% K) at 250–300 g/mat (or SOP 50% K){ash_clause} to maximize bunch weight and finger size. {split_note}",
            })
        elif n_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": "Nitrogen Top-Dressing for Bananas",
                "detail": f"Apply CAN (26% N) at 150–200 g/mat in 2 splits during the rains to sustain vigorous pseudostem and leaf growth. {split_note}",
            })

    elif crop == "Maize":
        if n_is_low and p_is_low and k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "Complete Maize Basal + Top-Dressing Program (N, P & K Low)",
                "detail": (
                    "At planting: apply 50 kg/acre NPK 17:17:17 (plus 20–25 kg/acre MOP if K is severely low). "
                    f"At knee height (4–6 weeks): top-dress with 50 kg/acre CAN (26% N) or NPK 25:5:5. {split_note}"
                ),
            })
        elif n_is_low and k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "Maize Nitrogen + Potassium Program (Skip P if Adequate/High)",
                "detail": (
                    "At planting: apply 20–25 kg/acre MOP (60% K) (plus 40–50 kg/acre TSP only if P < 20). "
                    f"At knee height: top-dress with 50 kg/acre CAN (26% N) or NPK 25:5:5. {split_note}"
                ),
            })
        elif k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": "Potassium Supplement for Maize",
                "detail": f"Apply 20–25 kg/acre MOP (60% K) at planting{ash_clause} to strengthen stalks and improve cob filling.",
            })
        elif n_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": "Maize Nitrogen Top-Dressing",
                "detail": f"Top-dress with 50 kg/acre CAN (26% N) or NPK 25:5:5 at knee height (4–6 weeks after emergence). {split_note}",
            })

    elif crop == "Cassava":
        if k_is_low and n_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "High-Potassium + Balanced Nutrition for Cassava Tuber Bulking",
                "detail": (
                    "Apply 50 kg/acre NPK 17:17:17 at planting (if P is not high) followed by 25–40 kg/acre MOP (60% K) "
                    f"to maximize starch accumulation and tuber size. {split_note}"
                ),
            })
        elif k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": "Priority Potassium (MOP) for Cassava",
                "detail": f"Apply 25–40 kg/acre MOP (60% K){ash_clause} — potassium is the primary driver of cassava tuber bulking and dry matter.",
            })
        elif n_is_low:
            recommendations.append({
                "priority": "Moderate",
                "badge": "bg-warning text-dark",
                "action": "Moderate Nitrogen Starter for Cassava",
                "detail": "Apply a light nitrogen starter (25–40 kg/acre CAN or 50 kg/acre NPK 17:17:17) early in the season; avoid excess N which favors leaves over tubers.",
            })
        if norm_code == "AMURU" or is_heavy_clay:
            recommendations.append({
                "priority": "Moderate",
                "badge": "bg-info text-dark",
                "action": "Plant Cassava on Ridges (Heavy Clay / Loam Drainage)",
                "detail": "On heavier clay loam soils (e.g., Amuru), plant cassava on ridges to improve drainage, aerate roots, and prevent tuber rot.",
            })

    else:
        # Robusta Coffee / Arabica Coffee / Coffee
        if n_is_low and k_is_low:
            npk17_clause = " (or NPK 17:17:17 if P is also deficient)" if (p_is_low and norm_code in ("MT", "BUS")) else ""
            recommendations.append({
                "priority": "High",
                "badge": "bg-danger",
                "action": f"Compound Nitrogen + Potassium Program ({crop}, N & K Both Deficient)",
                "detail": (
                    f"For fields deficient in both N and K (especially mature {crop.lower()} ≥2.5 yrs), apply a compound N+K fertilizer such as "
                    f"NPK Expresso (22:6:12), Potassium Nitrate (13:0:46), or NPK 15:9:20{npk17_clause}. {split_note}"
                ),
            })
        elif k_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": f"Potassium Supplementation ({crop}, K-Only Deficient)",
                "detail": f"Supplement potassium with MOP (60% K), SOP (50% K){ash_clause} to boost berry size, bean quality, and disease tolerance. {split_note}",
            })
        elif n_is_low:
            recommendations.append({
                "priority": "High",
                "badge": "bg-warning text-dark",
                "action": f"Nitrogen Top-Dressing ({crop}, N-Only Deficient)",
                "detail": f"Apply CAN (26% N) or NPK 25:5:5 at 150–200 g per tree per split to restore leaf growth and flowering. {split_note}",
            })

    # --- 4. Electrical Conductivity (EC) ---
    if ec is not None:
        if ec < 300.0:
            interpretations.append({
                "parameter": "Electrical Conductivity (EC)",
                "status": "Optimum (No Salinity)",
                "badge": "bg-success",
                "text": (
                    f"Predicted EC is {ec:.1f} uS/cm (<300 uS/cm optimum). "
                    "No salinity or salt accumulation risk — safe for fertilizer and manure application without risk of salt burn."
                ),
            })
        else:
            priority_flags.append("Elevated EC (>=300 uS/cm)")
            interpretations.append({
                "parameter": "Electrical Conductivity (EC)",
                "status": "High / Elevated",
                "badge": "bg-warning text-dark",
                "text": (
                    f"Predicted EC is {ec:.1f} uS/cm (≥300 uS/cm). Elevated EC typically reflects recent heavy fertilizer/manure "
                    "application or irrigation salt buildup. Avoid concentrated high-salt fertilizers near young roots."
                ),
            })
            recommendations.append({
                "priority": "Moderate",
                "badge": "bg-warning text-dark",
                "action": "Manage Salt Load (Elevated EC)",
                "detail": "Prefer lower-salt fertilizers (e.g., SOP 50% K instead of MOP 60% K) and apply in smaller splits well away from the stem/seed.",
            })

    # --- 5. Moisture Content (Dry Soil / Waterlogging Safeguards) ---
    if mc is not None and is_known_region:
        _, m_lbl, m_bdg = classify_jabba_band("moisture_content_pct", mc)
        if mc < 9.0:
            priority_flags.append("Low Soil Moisture (<9%)")
            interpretations.append({
                "parameter": "Soil Moisture",
                "status": m_lbl,
                "badge": m_bdg,
                "text": f"Estimated moisture is {mc:.1f}% (<9% dry). Conserve soil moisture with heavy mulching or tied ridges before applying mineral fertilizers.",
            })
            if norm_code in ("NWOYA", "OYAM", "AMURU"):
                recommendations.append({
                    "priority": "Moderate",
                    "badge": "bg-warning text-dark",
                    "action": "Moisture Conservation (Tied Ridges & Mulching)",
                    "detail": "Use tied ridges, contour bunds, and crop-residue mulching to trap rainfall before top-dressing — dry Northern soils limit fertilizer uptake.",
                })
        elif mc > 25.0 and (norm_code == "RUB" or mc > 30.0):
            priority_flags.append("High / Excess Moisture (>25–30%)")
            interpretations.append({
                "parameter": "Soil Moisture",
                "status": m_lbl,
                "badge": m_bdg,
                "text": f"Estimated moisture is {mc:.1f}% (very wet). Poor drainage increases root-rot risk and accelerates nutrient leaching.",
            })
            recommendations.append({
                "priority": "Moderate",
                "badge": "bg-info text-dark",
                "action": "Drainage Channels & Raised Beds",
                "detail": "Improve surface drainage (dig drainage trenches or plant on raised beds/ridges) before applying soluble fertilizers, especially on wet Rubirizi/volcanic plots.",
            })
        else:
            interpretations.append({
                "parameter": "Soil Moisture",
                "status": m_lbl,
                "badge": m_bdg,
                "text": f"Estimated moisture is {mc:.1f}% ({m_lbl}), indicating adequate field moisture for root activity and nutrient uptake.",
            })

    # --- 6. Organic Matter, Severe Depletion Safeguard (Mitooma), & Mulching ---
    om_is_severe = (om is not None and om < 1.5 and is_known_region) or (
        norm_code == "MT" and om is not None and om < 2.5
    )
    if om_is_severe and norm_code == "MT":
        priority_flags.append("Severe Organic Matter Depletion (Mitooma)")
        om_detail = (
            "Severe organic matter depletion flagged (common in Mitooma): apply 15–20 tons/ha of well-decomposed farmyard manure "
            "and consider a season of Mucuna or Lablab green-manure cover crop before heavy mineral fertilizer investment."
        )
    elif is_coffee:
        om_detail = (
            "Sandy soil detected — apply heavy mulch (coffee husks or dry grass) plus 10–15 kg/tree well-decomposed manure/compost "
            "and split mineral fertilizers into 3 small doses to prevent N & K leaching."
            if is_pure_sand else
            "Maintain soil organic matter with 10–15 kg/tree of well-decomposed manure or compost and mulch with coffee husks or dry grasses "
            "to buffer acidity, retain moisture, and slow-release N, P, and K."
        )
    elif crop == "Bananas":
        om_detail = (
            "Apply 10–15 kg/mat of well-decomposed manure/compost and maintain thick banana-leaf/trash mulch "
            "to retain moisture, recycle potassium, and suppress nematodes/weeds."
        )
    else:
        om_detail = (
            f"Apply 2–4 tons/acre of well-decomposed farmyard manure or compost and retain crop residues as mulch for {crop} "
            "to boost organic matter, buffer pH, and reduce leaching on sandy plots."
        )

    recommendations.append({
        "priority": "High" if (om_is_severe and norm_code == "MT") else "Maintenance",
        "badge": "bg-warning text-dark" if (om_is_severe and norm_code == "MT") else "bg-success",
        "action": "Organic Matter, Mulching & Soil Structure",
        "detail": om_detail,
    })

    if priority_flags:
        headline = f"[{crop}] Primary Constraints: " + "  |  ".join(priority_flags)
    else:
        headline = f"Soil profile is broadly within {crop} optimum ranges ({ph_lo:.1f}–{ph_hi:.1f} pH) — maintain organic matter and routine split nutrition."

    return {
        "headline": headline,
        "target_crop": crop,
        "district_name": district_kb["name"] if district_kb else "Unseen / Other District",
        "report_ref": district_kb["report_ref"] if district_kb else None,
        "region_report_name": district_kb["region_report_name"] if district_kb else None,
        "ideal_ph_range": (ph_lo, ph_hi),
        "priority_flags": priority_flags,
        "interpretations": interpretations,
        "recommendations": recommendations,
        "district_lab_context": district_kb["regional_conclusion"] if district_kb else None,
    }


# ====================================================================================================
# 3. VERIFIED 18-DISTRICT INTERPRETATION & RECOMMENDATION ENGINE (ALL 6 REGIONAL REPORTS + DATA)
# ====================================================================================================

def build_all_district_advisories(
    manifest_csv: str,
    oof_comparison_csv: str = None,
) -> dict[str, dict]:
    """
    Merges all 6 official Jabba Soil Laboratories regional PDF reports (`regional_reports_kb.json`)
    with live `manifest.csv` chemistry statistics and Region-Aware model OOF MAE for all 18 districts.
    """
    if not os.path.exists(manifest_csv):
        return {}

    samples_by_reg = defaultdict(dict)
    with open(manifest_csv, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            reg = extract_region_code(r.get("lab_no", ""))
            if reg not in UGANDA_DISTRICTS:
                continue
            iid = r.get("instance_id")
            if iid and iid not in samples_by_reg[reg]:
                samples_by_reg[reg][iid] = r

    # Optional Region-Aware model OOF MAE per district
    mae_by_reg = defaultdict(lambda: defaultdict(list))
    if oof_comparison_csv and os.path.exists(oof_comparison_csv):
        with open(oof_comparison_csv, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                reg = r.get("region", "")
                if reg not in UGANDA_DISTRICTS:
                    continue
                for key, t_c, p_c in [
                    ("phosphorus_p_mg_kg", "true_phosphorus_p_mg_kg", "rand_region_phosphorus_p_mg_kg"),
                    ("soil_ph", "true_soil_ph", "rand_region_soil_ph"),
                    ("ec_us_cm", "true_ec_us_cm", "rand_region_ec_us_cm"),
                    ("moisture_content_pct", "true_moisture_content_pct", "rand_region_moisture_content_pct"),
                    ("potassium_k_mg_kg", "true_potassium_k_mg_kg", "rand_region_potassium_k_mg_kg"),
                ]:
                    if r.get(t_c) and r.get(p_c):
                        mae_by_reg[reg][key].append(abs(float(r[p_c]) - float(r[t_c])))

    num_cols = [
        "soil_ph", "ec_us_cm", "moisture_content_pct",
        "nitrate_n_mg_kg", "phosphorus_p_mg_kg", "potassium_k_mg_kg", "organic_matter_pct",
    ]

    profiles = {}
    for code, meta in UGANDA_DISTRICTS.items():
        kb_entry = REGIONAL_KB["districts"][code]
        rows = list(samples_by_reg[code].values())
        if not rows:
            continue
        n = len(rows)
        dates = sorted({r.get("analysis_date", "") for r in rows if r.get("analysis_date")})
        default_crop = kb_entry["default_crop"]
        lime_cutoff = float(kb_entry["lime_ph_threshold"])

        stats = {}
        tier_counts = {}
        pct_low = {}
        pct_opt = {}
        pct_high_exc = {}

        for col in num_cols:
            vals = []
            for r in rows:
                try:
                    v = float(r.get(col, ""))
                    if np.isfinite(v):
                        vals.append(v)
                except ValueError:
                    pass
            arr = np.array(vals, dtype=np.float64)
            tc = Counter(
                classify_jabba_band(col, float(v), crop=default_crop, district_kb=kb_entry)[0]
                for v in arr
            )
            cnt_n = max(1, len(arr))
            stats[col] = {
                "n": len(arr),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "std": float(np.std(arr)),
            }
            tier_counts[col] = {k: int(tc.get(k, 0)) for k in ("low", "optimum", "high", "excess")}
            pct_low[col] = 100.0 * tc.get("low", 0) / cnt_n
            pct_opt[col] = 100.0 * tc.get("optimum", 0) / cnt_n
            pct_high_exc[col] = 100.0 * (tc.get("high", 0) + tc.get("excess", 0)) / cnt_n

        # Also track percentage below the district's official lime pH threshold (5.0 or 5.5)
        ph_vals = []
        for r in rows:
            try:
                v = float(r.get("soil_ph", ""))
                if np.isfinite(v):
                    ph_vals.append(v)
            except ValueError:
                pass
        pct_below_lime = 100.0 * sum(1 for v in ph_vals if v < lime_cutoff) / max(1, len(ph_vals))

        tex_counter = Counter((r.get("texture_class") or "unknown").strip() for r in rows)
        top_textures = [
            f"{TEXTURE_READABLE.get(t, t)} ({c}/{n})"
            for t, c in tex_counter.most_common(4)
        ]
        sandy_cnt = tex_counter.get("sandy_soil", 0) + tex_counter.get("loamy_sand_soil", 0)

        model_mae = {
            k: round(float(np.mean(v)), 2) for k, v in mae_by_reg[code].items() if v
        }

        profiles[code] = {
            "code": code,
            "name": kb_entry["name"],
            "subregion": kb_entry["subregion"],
            "lat": kb_entry["lat"],
            "lon": kb_entry["lon"],
            "region_report_name": kb_entry["region_report_name"],
            "report_ref": kb_entry["report_ref"],
            "issue_no": kb_entry["issue_no"],
            "issued_date": kb_entry["issued_date"],
            "main_crops": list(kb_entry["main_crops"]),
            "default_crop": default_crop,
            "lime_ph_threshold": lime_cutoff,
            "pct_below_lime": pct_below_lime,
            "ideal_ph_by_crop": dict(kb_entry["ideal_ph_by_crop"]),
            "n_samples": n,
            "dates": dates,
            "stats": stats,
            "tier_counts": tier_counts,
            "pct_low": pct_low,
            "pct_opt": pct_opt,
            "pct_high_exc": pct_high_exc,
            "top_textures": top_textures,
            "sandy_count": sandy_cnt,
            # Official verified Jabba lab interpretations, recommendations, and regional conclusion
            "lab_interpretations": list(kb_entry["lab_interpretations"]),
            "lab_recommendations": list(kb_entry["lab_recommendations"]),
            "lab_conclusion": kb_entry["regional_conclusion"],
            # Backwards-compatible aliases pointing to the verified Jabba report bullets
            "interpretations": list(kb_entry["lab_interpretations"]),
            "recommendations": list(kb_entry["lab_recommendations"]),
            "conclusion": kb_entry["regional_conclusion"],
            "model_mae": model_mae,
        }

    return profiles


def export_district_advisory_markdown(profiles: dict[str, dict], out_path: str):
    lines = [
        "# District Soil Health Interpretations & Crop Recommendations (All 18 Districts)",
        "",
        "Synthesized directly from all **6 official Jabba Soil Laboratories Regional Soil Health Reports** (`regional_reports_kb.json`) combined with live `manifest.csv` sample chemistry:",
        "- **Masaka Region (`JEL/MAK_AI/26/001-100`):** Kalungu, Kyotera, Lwengo — *Robusta Coffee*",
        "- **Mbale / Mt. Elgon (`JEL/MAK_AI/26/101-200`):** Bulambuli, Mbale, Namisindwa — *Bananas, Arabica Coffee, Beans, Maize*",
        "- **Iganga / Busoga (`JEL/MAK_AI/26/201-300`):** Iganga, Luuka, Bugweri — *Maize, Groundnuts, Coffee*",
        "- **Gulu / Northern (`JEL/MAK_AI/26/302-400`):** Oyam, Amuru, Nwoya — *Maize, Beans, Soybeans, Cassava*",
        "- **Mubende / Central-West (`JEL/MAK_AI/26/402-501`):** Mubende, Kyegegwa, Kassanda — *Coffee, Maize, Beans*",
        "- **Bushenyi / Ankole (`JEL/MAK_AI/26/502-601`):** Bushenyi, Mitooma, Rubirizi — *Bananas, Coffee*",
        "",
        "## Overview Table Across All 18 Districts",
        "| District (Code) | Jabba Report Ref | Main Crops | N | % Below Lime pH | % Low N (<20) | % Low P (<20) | % Low K (<100) | % Safe EC (<300) | % Opt/High OM (≥3%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered = sorted(profiles.values(), key=lambda d: (d["report_ref"], d["name"]))
    for d in ordered:
        crops_str = ", ".join(d["main_crops"])
        lines.append(
            f"| **{d['name']}** (`{d['code']}`) | `{d['report_ref']}` | {crops_str} | {d['n_samples']} | "
            f"`{d['pct_below_lime']:.0f}%` (<{d['lime_ph_threshold']:.1f}) | `{d['pct_low']['nitrate_n_mg_kg']:.0f}%` | "
            f"`{d['pct_low']['phosphorus_p_mg_kg']:.0f}%` | `{d['pct_low']['potassium_k_mg_kg']:.0f}%` | "
            f"`{d['pct_opt']['ec_us_cm']:.0f}%` | `{d['pct_opt']['organic_matter_pct'] + d['pct_high_exc']['organic_matter_pct']:.0f}%` |"
        )

    for d in ordered:
        ph_bands = " | ".join(
            f"{c}: `{lo:.1f}–{hi:.1f}`" for c, (lo, hi) in d["ideal_ph_by_crop"].items()
        )
        lines.extend([
            "",
            "---",
            f"## {d['name']} District (`{d['code']}`) — {d['region_report_name']} (n = {d['n_samples']})",
            f"- **Official Report:** `{d['report_ref']}` (Issue `{d['issue_no']}`, Issued `{d['issued_date']}`)",
            f"- **Main Crops:** {', '.join(d['main_crops'])}  |  **Ideal pH Bands:** {ph_bands}  |  **Lime Cutoff:** `< {d['lime_ph_threshold']:.1f}`",
            f"- **Dominant Textures (Dataset):** {', '.join(d['top_textures'])}",
            "",
            "### Verified Jabba Lab Interpretation / Comments",
        ])
        for b in d["lab_interpretations"]:
            lines.append(f"- {b}")
        lines.extend(["", "### Verified Crop- & District-Specific Recommendations"])
        for r in d["lab_recommendations"]:
            lines.append(f"- {r}")
        lines.extend(["", f"**Regional Conclusion:** {d['lab_conclusion']}"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    manifest_p = os.path.join(DEFAULT_DATASET_ROOT, "manifest.csv")
    oof_p = os.path.join(DEFAULT_DATASET_ROOT, "region_aware_unified_model", "oof_comparison.csv")
    out_md = os.path.join(DEFAULT_DATASET_ROOT, "region_aware_unified_model", "district_agronomy_advisory_report.md")
    profs = build_all_district_advisories(manifest_p, oof_p)
    export_district_advisory_markdown(profs, out_md)
    print(f"Generated verified 6-report 18-district advisory report for {len(profs)} districts -> {out_md}")

#!/usr/bin/env python3
"""
Two-Stage Multimodal Soil Chemistry Model: Clean N, P, K Images + Lab NPK -> NPK, pH & EC
(`train_npk_ph_ec_model.py`)

====================================================================================================
 GOAL & LEAKAGE-FREE ARCHITECTURE
====================================================================================================
Inputs:
  - Verified clean test-tube ROI images for `nitrate`, `phosphorus`, and `potassium`
    (from `all_clean_rois/clean_rois_manifest.csv` -> `all_clean_rois/images/<type>/`)
  - Actual lab-scored NPK values (`nitrate_n_mg_kg`, `phosphorus_p_mg_kg`, `potassium_k_mg_kg`)

Targets:
  - Stage 1 — Pure Visual Reagent-Tube Models (zero target leakage):
      * `nitrate` clean ROI     ---> `nitrate_n_mg_kg`    (mg/kg)
      * `phosphorus` clean ROI  ---> `phosphorus_p_mg_kg` (mg/kg)
      * `potassium` clean ROI   ---> `potassium_k_mg_kg`  (mg/kg)
  - Stage 2a — Multimodal Fusion Models (Clean N, P, K Images + Actual Lab NPK):
      * `[nitrate_img, phosphorus_img, potassium_img] + [lab N, lab P, lab K]`
            ---> `soil_ph` (pH) and `ec_us_cm` (uS/cm)
  - Stage 2b — End-to-End Image-Only Cascaded Models (when lab NPK is not supplied at inference):
      * `[nitrate_img, phosphorus_img, potassium_img] + [OOF-predicted N, P, K]`
            ---> `soil_ph` (pH) and `ec_us_cm` (uS/cm)

Why This Two-Stage Design?
  1. Predicting N, P, K strictly from their respective clean reagent-tube photos ensures zero
     target leakage (lab NPK is never fed as an input to predict NPK itself).
  2. Predicting pH and EC fuses:
       - Calibrated optical/colorimetric & turbidity descriptors from all 3 clean chemical tubes
         (orientation-standardized, specular-glare-suppressed liquid core, Beer-Lambert absorbance,
         axial meniscus-to-tip & radial optical-depth gradients), AND
       - 14 chemically engineered NPK ionic features (`N, P, K`, `log1p(N/P/K)`, total ionic load
         `N+P+K`, stoichiometric log-ratios `N/P, N/K, P/K`, and proportional ionic shares).
  3. A modality-balanced fusion head prevents the ~290 visual features from drowning out the 14
     high-signal NPK tabular features by compressing the 3-tube visual block with PCA inside each
     CV fold and combining Tabular-NPK, Visual-3Tube, and Joint-Fusion branches via learned
     non-negative simplex weights.
  4. All splits (80/20 hold-out & 5-fold CV) are strictly grouped by `instance_id` (soil sample)
     and shared across Stage 1 and Stage 2 so no sample ever leaks across folds.

====================================================================================================
 HOW TO RUN IT
====================================================================================================
1. Train & evaluate all Stage 1 (NPK) and Stage 2 (pH, EC) models:
       python3 train_npk_ph_ec_model.py

2. Predict NPK, pH, and EC from 3 reagent-tube images + actual lab NPK values:
       python3 train_npk_ph_ec_model.py \\
           --nitrate-img path/to/n.jpg --phosphorus-img path/to/p.jpg --potassium-img path/to/k.jpg \\
           --lab-n 14.5 --lab-p 18.0 --lab-k 120.0

3. Predict NPK, pH, and EC from 3 reagent-tube images ONLY (cascaded mode, no lab NPK required):
       python3 train_npk_ph_ec_model.py \\
           --nitrate-img path/to/n.jpg --phosphorus-img path/to/p.jpg --potassium-img path/to/k.jpg

4. Predict on an existing sample from `clean_rois_manifest.csv` and compare with lab truth:
       python3 train_npk_ph_ec_model.py --predict-sample "MBL 001"
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from segment_jel_mak_rois import load_bgr_exif_upright, propose_test_tube_liquid_prompt


# ====================================================================================================
# CONFIGURATION
# ====================================================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")
FEATURE_SCHEMA_VERSION = "npk_tube_v1"

TUBE_TYPES = ["nitrate", "phosphorus", "potassium"]

# (tube_type, target_col, display_label, use_log, lower_bound, upper_cap)
NPK_TARGETS = [
    ("nitrate", "nitrate_n_mg_kg", "Nitrate-N (mg/kg)", True, 0.0, 96.0),
    ("phosphorus", "phosphorus_p_mg_kg", "Phosphorus-P (mg/kg)", True, 0.0, 175.0),
    ("potassium", "potassium_k_mg_kg", "Potassium-K (mg/kg)", True, 0.0, 450.0),
]

# (target_col, display_label, use_log, lower_bound, upper_cap)
CHEM_TARGETS = [
    ("soil_ph", "Soil pH", False, 2.0, 10.0),
    ("ec_us_cm", "EC (uS/cm)", True, 0.0, 500.0),
]


# ====================================================================================================
# REAGENT-TUBE COLORIMETRIC, ABSORBANCE & TURBIDITY FEATURE EXTRACTOR
# ====================================================================================================

def _liquid_zone_stats(patch_bgr: np.ndarray, prefix: str) -> tuple[list[float], list[str]]:
    """
    Computes specular-glare-suppressed colorimetric, Beer-Lambert absorbance, and chromophore
    statistics on a liquid reagent zone inside a glass test tube.
    """
    rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] /= 180.0
    hsv[:, :, 1] /= 255.0
    hsv[:, :, 2] /= 255.0

    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    A = (lab[:, :, 1] - 128.0) / 128.0
    B_lab = (lab[:, :, 2] - 128.0) / 128.0

    # Suppress bright white glass specular glare (V > 0.93 & S < 0.08) and pure black border pixels
    valid = (hsv[:, :, 2] > 0.03) & (~((hsv[:, :, 2] > 0.93) & (hsv[:, :, 1] < 0.08)))
    if np.count_nonzero(valid) < 25:
        valid = np.ones(hsv.shape[:2], dtype=bool)

    r, g, b = rgb[:, :, 0][valid], rgb[:, :, 1][valid], rgb[:, :, 2][valid]
    h, s, v = hsv[:, :, 0][valid], hsv[:, :, 1][valid], hsv[:, :, 2][valid]
    L_v, A_v, B_v = L[valid], A[valid], B_lab[valid]

    r_m, g_m, b_m = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    r_s, g_s, b_s = float(np.std(r)), float(np.std(g)), float(np.std(b))

    h_m, s_m, v_m = float(np.mean(h)), float(np.mean(s)), float(np.mean(v))
    s_s, v_s = float(np.std(s)), float(np.std(v))
    s_q25, s_q50, s_q75 = [float(x) for x in np.percentile(s, [25, 50, 75])]
    v_q25, v_q50, v_q75 = [float(x) for x in np.percentile(v, [25, 50, 75])]

    l_m, a_m, bl_m = float(np.mean(L_v)), float(np.mean(A_v)), float(np.mean(B_v))
    l_s, a_s, bl_s = float(np.std(L_v)), float(np.std(A_v)), float(np.std(B_v))
    l_q10, l_q50, l_q90 = [float(x) for x in np.percentile(L_v, [10, 50, 90])]
    a_q25, a_q50, a_q75 = [float(x) for x in np.percentile(A_v, [25, 50, 75])]
    bl_q25, bl_q50, bl_q75 = [float(x) for x in np.percentile(B_v, [25, 50, 75])]

    # Illumination-invariant chromaticity
    rgb_sum = r_m + g_m + b_m + 1e-4
    r_chr, g_chr, b_chr = r_m / rgb_sum, g_m / rgb_sum, b_m / rgb_sum

    # Beer-Lambert log absorbance proxies & reagent chromophore indices
    eps = 1e-3
    abs_r = -math.log10(max(eps, r_m))
    abs_g = -math.log10(max(eps, g_m))
    abs_b = -math.log10(max(eps, b_m))
    rg_log = math.log((r_m + eps) / (g_m + eps))
    rb_log = math.log((r_m + eps) / (b_m + eps))
    gb_log = math.log((g_m + eps) / (b_m + eps))

    # Reagent-specific physical color indices:
    # - pink_idx (Nitrate diazonium pink/magenta)
    # - blue_idx (Phosphorus molybdenum blue)
    # - milky_idx (Potassium tetraphenylborate white turbidity: high L*, low chroma)
    chroma = math.hypot(a_m, bl_m)
    pink_idx = a_m / (l_m + 0.1)
    blue_idx = (-bl_m) / (l_m + 0.1)
    milky_idx = l_m / (chroma + 0.08)

    vals = [
        r_m, g_m, b_m, r_s, g_s, b_s,
        h_m, s_m, v_m, s_s, v_s,
        s_q25, s_q50, s_q75, v_q25, v_q50, v_q75,
        l_m, a_m, bl_m, l_s, a_s, bl_s,
        l_q10, l_q50, l_q90,
        a_q25, a_q50, a_q75,
        bl_q25, bl_q50, bl_q75,
        r_chr, g_chr, b_chr,
        abs_r, abs_g, abs_b, rg_log, rb_log, gb_log,
        chroma, pink_idx, blue_idx, milky_idx,
    ]
    names = [
        f"{prefix}_R_mean", f"{prefix}_G_mean", f"{prefix}_B_mean",
        f"{prefix}_R_std", f"{prefix}_G_std", f"{prefix}_B_std",
        f"{prefix}_H_mean", f"{prefix}_S_mean", f"{prefix}_V_mean",
        f"{prefix}_S_std", f"{prefix}_V_std",
        f"{prefix}_S_q25", f"{prefix}_S_q50", f"{prefix}_S_q75",
        f"{prefix}_V_q25", f"{prefix}_V_q50", f"{prefix}_V_q75",
        f"{prefix}_L_mean", f"{prefix}_A_mean", f"{prefix}_B_lab_mean",
        f"{prefix}_L_std", f"{prefix}_A_std", f"{prefix}_B_lab_std",
        f"{prefix}_L_q10", f"{prefix}_L_q50", f"{prefix}_L_q90",
        f"{prefix}_A_q25", f"{prefix}_A_q50", f"{prefix}_A_q75",
        f"{prefix}_B_lab_q25", f"{prefix}_B_lab_q50", f"{prefix}_B_lab_q75",
        f"{prefix}_r_chrom", f"{prefix}_g_chrom", f"{prefix}_b_chrom",
        f"{prefix}_abs_R", f"{prefix}_abs_G", f"{prefix}_abs_B",
        f"{prefix}_log_RG", f"{prefix}_log_RB", f"{prefix}_log_GB",
        f"{prefix}_chroma", f"{prefix}_pink_idx", f"{prefix}_blue_idx", f"{prefix}_milky_idx",
    ]
    return vals, names


def extract_reagent_tube_features(roi_bgr: np.ndarray, tube_prefix: str = "tube") -> tuple[np.ndarray, list[str]]:
    """
    Extracts a 108-D colorimetric, Beer-Lambert absorbance, spatial-gradient, and turbidity
    feature vector from a clean chemical test-tube ROI (`nitrate`, `phosphorus`, or `potassium`).
    """
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("Empty ROI passed to extract_reagent_tube_features")

    oh, ow = roi_bgr.shape[:2]
    # Standardize tube orientation so the liquid column axis always runs horizontally (W >= H)
    oriented = cv2.rotate(roi_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE) if oh > ow else roi_bgr

    # Standardize to 128(H) x 224(W) preserving typical liquid column aspect ratio (~1.75)
    std = cv2.resize(oriented, (224, 128), interpolation=cv2.INTER_AREA)

    # 1. Pure Liquid Core (inner 50% height x inner 60% width — minimal wall/meniscus artifacts)
    core = std[32:96, 45:179]
    core_vals, core_names = _liquid_zone_stats(core, f"{tube_prefix}_core")  # 45 dims

    # 2. Full Liquid Body (inner 80% height x inner 86% width)
    body = std[13:115, 16:208]
    body_vals, body_names = _liquid_zone_stats(body, f"{tube_prefix}_body")  # 45 dims

    # 3. Axial (left half vs right half) & Radial (center axis vs outer wall) optical gradients
    lab_body = cv2.cvtColor(body, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_b = lab_body[:, :, 0] / 255.0
    A_b = (lab_body[:, :, 1] - 128.0) / 128.0
    B_b = (lab_body[:, :, 2] - 128.0) / 128.0

    bh, bw = L_b.shape
    mid_x = bw // 2
    axial_dL = float(np.mean(L_b[:, mid_x:]) - np.mean(L_b[:, :mid_x]))
    axial_dA = float(np.mean(A_b[:, mid_x:]) - np.mean(A_b[:, :mid_x]))
    axial_dB = float(np.mean(B_b[:, mid_x:]) - np.mean(B_b[:, :mid_x]))

    # Center strip vs outer top/bottom strips (Beer-Lambert cylindrical path-length depth)
    c_y1, c_y2 = int(bh * 0.30), int(bh * 0.70)
    center_L = float(np.mean(L_b[c_y1:c_y2, :]))
    outer_L = float(0.5 * (np.mean(L_b[:c_y1, :]) + np.mean(L_b[c_y2:, :])))
    radial_dL = center_L - outer_L
    radial_dA = float(np.mean(A_b[c_y1:c_y2, :]) - 0.5 * (np.mean(A_b[:c_y1, :]) + np.mean(A_b[c_y2:, :])))
    radial_dB = float(np.mean(B_b[c_y1:c_y2, :]) - 0.5 * (np.mean(B_b[:c_y1, :]) + np.mean(B_b[c_y2:, :])))

    # 4. Turbidity, clarity, glare & texture descriptors inside the liquid core
    gray_u8 = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    gray_f = gray_u8.astype(np.float32) / 255.0
    lap1 = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=1)
    gray_s = cv2.GaussianBlur(gray_f, (7, 7), 1.5)
    lap2 = cv2.Laplacian(gray_s, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    high_pass = np.abs(gray_f - gray_s)

    hist_g = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    hist_g /= max(1.0, float(hist_g.sum()))
    entropy = float(-np.sum(hist_g[hist_g > 0] * np.log2(hist_g[hist_g > 0])))

    hsv_body = cv2.cvtColor(body, cv2.COLOR_BGR2HSV).astype(np.float32)
    glare_frac = float(np.mean((hsv_body[:, :, 2] > 235) & (hsv_body[:, :, 1] < 25)))
    dark_frac = float(np.mean(gray_f < 0.25))

    aspect = float(max(oh, ow)) / float(max(1, min(oh, ow)))
    log_area = math.log10(max(1.0, float(oh * ow))) / 7.0

    extra_vals = [
        axial_dL, axial_dA, axial_dB,
        radial_dL, radial_dA, radial_dB,
        float(np.mean(np.abs(lap1))), float(np.std(lap1)),
        float(np.mean(np.abs(lap2))), float(np.std(lap2)),
        float(np.mean(gmag)), float(np.percentile(gmag, 90)),
        float(np.mean(high_pass)), float(np.std(high_pass)),
        entropy, glare_frac, dark_frac,
        aspect, log_area,
    ]  # 19 dims -> total 45 + 45 + 19 = 109 dims
    extra_names = [
        f"{tube_prefix}_axial_dL", f"{tube_prefix}_axial_dA", f"{tube_prefix}_axial_dB",
        f"{tube_prefix}_radial_dL", f"{tube_prefix}_radial_dA", f"{tube_prefix}_radial_dB",
        f"{tube_prefix}_lap1_abs_mean", f"{tube_prefix}_lap1_std",
        f"{tube_prefix}_lap2_abs_mean", f"{tube_prefix}_lap2_std",
        f"{tube_prefix}_sobel_mean", f"{tube_prefix}_sobel_q90",
        f"{tube_prefix}_highpass_mean", f"{tube_prefix}_highpass_std",
        f"{tube_prefix}_gray_entropy", f"{tube_prefix}_glare_frac", f"{tube_prefix}_dark_frac",
        f"{tube_prefix}_aspect", f"{tube_prefix}_log_area",
    ]

    vec = np.array(core_vals + body_vals + extra_vals, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, core_names + body_names + extra_names


def encode_npk_tabular_features(n_val: float, p_val: float, k_val: float) -> tuple[np.ndarray, list[str]]:
    """
    Converts (N, P, K) concentrations into a 14-D chemically informed tabular vector:
    raw values, log1p values, total ionic load, stoichiometric log-ratios, and ionic shares.
    """
    n = float(np.clip(n_val, 0.0, 200.0))
    p = float(np.clip(p_val, 0.0, 300.0))
    k = float(np.clip(k_val, 0.0, 1500.0))

    ln, lp, lk = math.log1p(n), math.log1p(p), math.log1p(k)
    total = n + p + k
    l_total = math.log1p(total)
    denom = total + 1.0

    vals = [
        n, p, k,
        ln, lp, lk,
        total, l_total,
        math.log((n + 1.0) / (p + 1.0)),
        math.log((n + 1.0) / (k + 1.0)),
        math.log((p + 1.0) / (k + 1.0)),
        n / denom, p / denom, k / denom,
    ]
    names = [
        "npk_N", "npk_P", "npk_K",
        "npk_log1p_N", "npk_log1p_P", "npk_log1p_K",
        "npk_total_sum", "npk_log1p_total",
        "npk_log_N_over_P", "npk_log_N_over_K", "npk_log_P_over_K",
        "npk_share_N", "npk_share_P", "npk_share_K",
    ]
    return np.array(vals, dtype=np.float32), names


# ====================================================================================================
# ENSEMBLE REGRESSOR HEADS (STAGE 1 VISUAL NPK + STAGE 2 MULTIMODAL FUSION pH & EC)
# ====================================================================================================

def _fit_simplex_weights(pred_matrix: np.ndarray, y_true: np.ndarray, n_steps: int = 300) -> np.ndarray:
    """
    Finds non-negative weights summing to 1 minimizing MSE via projected gradient descent.
    Zero extra dependencies and works identically on all numpy/sklearn versions.
    """
    k = pred_matrix.shape[1]
    w = np.full(k, 1.0 / k, dtype=np.float64)
    # Normalize step size by Lipschitz constant
    gram = (pred_matrix.T @ pred_matrix) / max(1, len(y_true))
    lip = float(np.linalg.norm(gram, ord=2)) + 1e-6
    lr = 0.5 / lip

    for _ in range(n_steps):
        grad = (pred_matrix.T @ (pred_matrix @ w - y_true)) / max(1, len(y_true))
        w = w - lr * grad
        # Project onto probability simplex (w >= 0, sum(w) == 1)
        u = np.sort(w)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, k + 1)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        w = np.maximum(w - theta, 0.0)
    return w


class TubeNutrientRegressorHead:
    """Stage 1: Predicts a single nutrient (N, P, or K) purely from its clean reagent-tube ROI."""

    def __init__(self, target_name: str, use_log: bool = True, lo: float = 0.0, hi: float = 450.0, seed: int = 42):
        self.target_name = target_name
        self.use_log = use_log
        self.lo = lo
        self.hi = hi
        self.seed = seed
        self.models = {}
        self.weights = {"et": 0.28, "rf": 0.22, "hgb": 0.22, "mlp": 0.16, "ridge": 0.12}

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        yc = np.clip(y, self.lo, self.hi)
        return np.log1p(yc) if self.use_log else yc

    def _inv(self, z: np.ndarray) -> np.ndarray:
        y = np.expm1(np.clip(z, -2.0, 10.0)) if self.use_log else z
        return np.clip(y, self.lo, self.hi)

    def fit(self, X: np.ndarray, y: np.ndarray):
        yt = self._fwd(y)
        self.models = {
            "et": ExtraTreesRegressor(
                n_estimators=400, max_depth=16, min_samples_leaf=2,
                max_features=0.6, random_state=self.seed, n_jobs=-1,
            ),
            "rf": RandomForestRegressor(
                n_estimators=400, max_depth=14, min_samples_leaf=2,
                max_features=0.5, random_state=self.seed + 1, n_jobs=-1,
            ),
            "hgb": HistGradientBoostingRegressor(
                max_iter=250, learning_rate=0.04, max_depth=5,
                min_samples_leaf=10, l2_regularization=1.0,
                random_state=self.seed + 2,
            ),
            "mlp": Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPRegressor(
                    hidden_layer_sizes=(128, 64), activation="relu", alpha=0.5,
                    learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=20,
                    random_state=self.seed + 3,
                )),
            ]),
            "ridge": Pipeline([
                ("scaler", RobustScaler()),
                ("ridge", RidgeCV(alphas=np.logspace(-1, 4, 25))),
            ]),
        }
        for m in self.models.values():
            m.fit(X, yt)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = np.zeros(len(X), dtype=np.float64)
        for name, m in self.models.items():
            z += self.weights[name] * m.predict(X)
        return self._inv(z)


class MultimodalChemistryFusionHead:
    """
    Stage 2: Modality-Balanced Multimodal Fusion Head for Soil pH and EC.
    Combines three complementary branches via inner-CV learned simplex weights:
      1. Tabular NPK branch (learns direct ionic/stoichiometric relationship from the 14 NPK features)
      2. Visual 3-tube branch (learns colorimetric/turbidity cues from PCA-compressed N+P+K tubes)
      3. Joint Fusion branch (learns cross-modal interactions between compressed 3-tube visuals + NPK)
    """

    def __init__(self, target_name: str, use_log: bool = False, lo: float = 0.0, hi: float = 500.0,
                 pca_dim: int = 24, seed: int = 42):
        self.target_name = target_name
        self.use_log = use_log
        self.lo = lo
        self.hi = hi
        self.pca_dim = pca_dim
        self.seed = seed
        self.vis_pipe = None
        self.branch_models = {}
        self.branch_weights = None

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        yc = np.clip(y, self.lo, self.hi)
        return np.log1p(yc) if self.use_log else yc

    def _inv(self, z: np.ndarray) -> np.ndarray:
        y = np.expm1(np.clip(z, -2.0, 10.0)) if self.use_log else z
        return np.clip(y, self.lo, self.hi)

    def _build_branches(self, seed_offset: int = 0):
        s = self.seed + seed_offset
        return {
            # Branch 1: Pure NPK tabular
            "npk_et": ExtraTreesRegressor(n_estimators=350, max_depth=12, min_samples_leaf=3, random_state=s, n_jobs=-1),
            "npk_hgb": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.04, max_depth=4, min_samples_leaf=12, l2_regularization=1.5, random_state=s + 1),
            "npk_ridge": Pipeline([("sc", RobustScaler()), ("rg", RidgeCV(alphas=np.logspace(-1, 4, 25)))]),
            # Branch 2: Pure 3-tube visual (on PCA-compressed tube descriptors)
            "vis_et": ExtraTreesRegressor(n_estimators=350, max_depth=14, min_samples_leaf=3, random_state=s + 2, n_jobs=-1),
            "vis_ridge": Pipeline([("sc", StandardScaler()), ("rg", RidgeCV(alphas=np.logspace(-1, 4, 25)))]),
            # Branch 3: Joint multimodal [PCA(3-tube visual) || 14 NPK features]
            "joint_et": ExtraTreesRegressor(n_estimators=400, max_depth=16, min_samples_leaf=2, max_features=0.65, random_state=s + 3, n_jobs=-1),
            "joint_rf": RandomForestRegressor(n_estimators=400, max_depth=14, min_samples_leaf=2, max_features=0.6, random_state=s + 4, n_jobs=-1),
            "joint_hgb": HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_depth=5, min_samples_leaf=10, l2_regularization=1.0, random_state=s + 5),
            "joint_mlp": Pipeline([
                ("sc", StandardScaler()),
                ("mlp", MLPRegressor(
                    hidden_layer_sizes=(96, 48), activation="relu", alpha=0.8,
                    learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=20, random_state=s + 6,
                )),
            ]),
        }

    def _fit_and_predict_branches(self, X_vis_tr, X_npk_tr, y_tr, X_vis_va, X_npk_va, seed_offset=0):
        n_comp = min(self.pca_dim, X_vis_tr.shape[1], max(2, len(X_vis_tr) - 2))
        vis_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_comp, random_state=self.seed)),
        ])
        Z_tr = vis_pipe.fit_transform(X_vis_tr)
        Z_va = vis_pipe.transform(X_vis_va)

        J_tr = np.hstack([Z_tr, X_npk_tr])
        J_va = np.hstack([Z_va, X_npk_va])

        branches = self._build_branches(seed_offset=seed_offset)
        preds = {}
        for name, m in branches.items():
            if name.startswith("npk_"):
                m.fit(X_npk_tr, y_tr)
                preds[name] = m.predict(X_npk_va)
            elif name.startswith("vis_"):
                m.fit(Z_tr, y_tr)
                preds[name] = m.predict(Z_va)
            else:
                m.fit(J_tr, y_tr)
                preds[name] = m.predict(J_va)
        return vis_pipe, branches, preds

    def fit(self, X_vis: np.ndarray, X_npk: np.ndarray, y: np.ndarray):
        yt = self._fwd(y)
        branch_names = list(self._build_branches().keys())

        # Learn optimal non-negative modality-fusion weights via 4-fold inner CV (prevents overfitting weights)
        inner_k = min(4, max(2, len(yt) // 15))
        oof_mat = np.zeros((len(yt), len(branch_names)), dtype=np.float64)
        kf = KFold(n_splits=inner_k, shuffle=True, random_state=self.seed + 100)
        for f_i, (tr_i, va_i) in enumerate(kf.split(X_vis)):
            _, _, va_preds = self._fit_and_predict_branches(
                X_vis[tr_i], X_npk[tr_i], yt[tr_i], X_vis[va_i], X_npk[va_i], seed_offset=f_i * 10
            )
            for b_idx, b_name in enumerate(branch_names):
                oof_mat[va_i, b_idx] = va_preds[b_name]

        w_vec = _fit_simplex_weights(oof_mat, yt)
        self.branch_weights = {name: float(w) for name, w in zip(branch_names, w_vec)}

        # Fit final branches on 100% of training data
        n_comp = min(self.pca_dim, X_vis.shape[1], max(2, len(X_vis) - 2))
        self.vis_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_comp, random_state=self.seed)),
        ])
        Z_all = self.vis_pipe.fit_transform(X_vis)
        J_all = np.hstack([Z_all, X_npk])
        self.branch_models = self._build_branches(seed_offset=0)
        for name, m in self.branch_models.items():
            if name.startswith("npk_"):
                m.fit(X_npk, yt)
            elif name.startswith("vis_"):
                m.fit(Z_all, yt)
            else:
                m.fit(J_all, yt)
        return self

    def predict(self, X_vis: np.ndarray, X_npk: np.ndarray) -> np.ndarray:
        Z = self.vis_pipe.transform(X_vis)
        J = np.hstack([Z, X_npk])
        pred_t = np.zeros(len(X_vis), dtype=np.float64)
        for name, m in self.branch_models.items():
            w = self.branch_weights[name]
            if w <= 1e-6:
                continue
            if name.startswith("npk_"):
                pred_t += w * m.predict(X_npk)
            elif name.startswith("vis_"):
                pred_t += w * m.predict(Z)
            else:
                pred_t += w * m.predict(J)
        return self._inv(pred_t)

    def modality_weight_summary(self) -> dict:
        if not self.branch_weights:
            return {}
        return {
            "tabular_npk": sum(v for k, v in self.branch_weights.items() if k.startswith("npk_")),
            "visual_3tubes": sum(v for k, v in self.branch_weights.items() if k.startswith("vis_")),
            "joint_fusion": sum(v for k, v in self.branch_weights.items() if k.startswith("joint_")),
        }


class NPKChemistryMultiTaskModel:
    """
    Production bundle combining:
      - Stage 1: `npk_heads` (nitrate / phosphorus / potassium ROI -> N, P, K)
      - Stage 2a: `chem_heads_lab_npk` (3 clean tube ROIs + actual lab NPK -> pH, EC)
      - Stage 2b: `chem_heads_cascaded` (3 clean tube ROIs + Stage-1 predicted NPK -> pH, EC)
    """

    def __init__(self, tube_feature_names: dict, npk_feature_names: list[str], seed: int = 42):
        self.feature_schema = FEATURE_SCHEMA_VERSION
        self.tube_feature_names = tube_feature_names
        self.npk_feature_names = npk_feature_names
        self.seed = seed
        self.npk_heads = {}
        self.chem_heads_lab_npk = {}
        self.chem_heads_cascaded = {}

    def predict_from_tubes(
        self,
        nitrate_bgr: np.ndarray,
        phosphorus_bgr: np.ndarray,
        potassium_bgr: np.ndarray,
        lab_n: float = None,
        lab_p: float = None,
        lab_k: float = None,
    ) -> dict:
        fn, _ = extract_reagent_tube_features(nitrate_bgr, "nitrate")
        fp, _ = extract_reagent_tube_features(phosphorus_bgr, "phosphorus")
        fk, _ = extract_reagent_tube_features(potassium_bgr, "potassium")

        pred_n = float(self.npk_heads["nitrate_n_mg_kg"].predict(fn.reshape(1, -1))[0])
        pred_p = float(self.npk_heads["phosphorus_p_mg_kg"].predict(fp.reshape(1, -1))[0])
        pred_k = float(self.npk_heads["potassium_k_mg_kg"].predict(fk.reshape(1, -1))[0])

        X_vis = np.concatenate([fn, fp, fk]).reshape(1, -1)

        out = {
            "pred_nitrate_n_mg_kg": pred_n,
            "pred_phosphorus_p_mg_kg": pred_p,
            "pred_potassium_k_mg_kg": pred_k,
        }

        if lab_n is not None and lab_p is not None and lab_k is not None:
            X_npk_lab, _ = encode_npk_tabular_features(lab_n, lab_p, lab_k)
            X_npk_lab = X_npk_lab.reshape(1, -1)
            out["ph_ec_mode"] = "images_plus_lab_npk"
            out["pred_soil_ph"] = float(self.chem_heads_lab_npk["soil_ph"].predict(X_vis, X_npk_lab)[0])
            out["pred_ec_us_cm"] = float(self.chem_heads_lab_npk["ec_us_cm"].predict(X_vis, X_npk_lab)[0])
        else:
            X_npk_pred, _ = encode_npk_tabular_features(pred_n, pred_p, pred_k)
            X_npk_pred = X_npk_pred.reshape(1, -1)
            out["ph_ec_mode"] = "images_only_cascaded"
            out["pred_soil_ph"] = float(self.chem_heads_cascaded["soil_ph"].predict(X_vis, X_npk_pred)[0])
            out["pred_ec_us_cm"] = float(self.chem_heads_cascaded["ec_us_cm"].predict(X_vis, X_npk_pred)[0])

        return out


# ====================================================================================================
# METRICS & PLOTTING
# ====================================================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    med_ae = float(median_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
        rx = np.argsort(np.argsort(y_true)).astype(np.float64)
        ry = np.argsort(np.argsort(y_pred)).astype(np.float64)
        rho = float(np.corrcoef(rx, ry)[0, 1])
    else:
        r, rho = 0.0, 0.0
    return {"n": int(len(y_true)), "mae": mae, "med_ae": med_ae, "rmse": rmse, "r2": r2, "pearson_r": r, "spearman_rho": rho}


def plot_npk_parity(oof_npk: dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    fig.suptitle("Stage 1: Clean N, P, K Tube Images -> Predicted N, P, K (5-Fold OOF)", fontsize=14, fontweight="bold")
    colors = ["#d95f02", "#2b5c8f", "#7570b3"]

    for ax, ((_, t_col, label, _, _, _), col) in zip(axes, zip(NPK_TARGETS, colors)):
        res = oof_npk[t_col]
        yt, yp, m = res["y_true"], res["y_pred"], res["metrics"]
        ax.scatter(yt, yp, alpha=0.55, s=26, color=col, edgecolors="white", linewidth=0.35)
        lo = min(float(np.min(yt)), float(np.min(yp)))
        hi = max(float(np.max(yt)), float(np.max(yp)))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="Ideal (y = x)")
        ax.set_title(
            f"{label} (n={m['n']})\n"
            f"MAE={m['mae']:.2f} | MedAE={m['med_ae']:.2f} | RMSE={m['rmse']:.2f}\n"
            f"r={m['pearson_r']:+.3f} | ρ={m['spearman_rho']:+.3f} | R²={m['r2']:+.3f}",
            fontsize=9.8, fontweight="bold",
        )
        ax.set_xlabel(f"Lab Ground Truth — {label}")
        ax.set_ylabel(f"Image-Predicted — {label}")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_ph_ec_parity(oof_lab_fusion: dict, oof_cascaded: dict, out_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    fig.suptitle(
        "Stage 2: Predicting Soil pH & EC — (Top) Clean NPK Images + Actual Lab NPK | (Bottom) Clean NPK Images Only (Cascaded)",
        fontsize=13, fontweight="bold",
    )

    rows_cfg = [
        ("Clean NPK Images + Actual Lab NPK", oof_lab_fusion, ["#1b5e20", "#00695c"]),
        ("Clean NPK Images + Predicted NPK (Cascaded)", oof_cascaded, ["#558b2f", "#00838f"]),
    ]

    for r_i, (row_title, res_map, cols) in enumerate(rows_cfg):
        for c_i, ((t_col, label, _, _, _), col) in enumerate(zip(CHEM_TARGETS, cols)):
            ax = axes[r_i, c_i]
            res = res_map[t_col]
            yt, yp, m = res["y_true"], res["y_pred"], res["metrics"]
            ax.scatter(yt, yp, alpha=0.55, s=26, color=col, edgecolors="white", linewidth=0.35)
            lo = min(float(np.min(yt)), float(np.min(yp)))
            hi = max(float(np.max(yt)), float(np.max(yp)))
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="Ideal (y = x)")
            ax.set_title(
                f"{label} — {row_title} (n={m['n']})\n"
                f"MAE={m['mae']:.2f} | MedAE={m['med_ae']:.2f} | RMSE={m['rmse']:.2f} | "
                f"r={m['pearson_r']:+.3f} | ρ={m['spearman_rho']:+.3f} | R²={m['r2']:+.3f}",
                fontsize=9.3, fontweight="bold",
            )
            ax.set_xlabel(f"Lab Ground Truth — {label}")
            ax.set_ylabel(f"Predicted — {label}")
            ax.legend(loc="upper left", fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


# ====================================================================================================
# DATA LOADING & FEATURE CACHING
# ====================================================================================================

def _to_float(val):
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_clean_npk_tubes(clean_dir: str, refresh_cache: bool = False):
    manifest_path = os.path.join(clean_dir, "clean_rois_manifest.csv")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Could not find {manifest_path}. Run `python3 sample_100_clean_rois.py` first."
        )

    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("image_type") in TUBE_TYPES]

    cache_path = os.path.join(clean_dir, "npk_tube_features_cache.json")
    cache_data = {}
    if not refresh_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                raw = json.load(cf)
            if raw.get("schema") == FEATURE_SCHEMA_VERSION:
                cache_data = raw
        except Exception:
            cache_data = {}

    feat_map = cache_data.get("features", {})
    tube_feature_names = cache_data.get("feature_names", {})
    cache_updated = False

    records_by_type = defaultdict(list)
    by_iid = defaultdict(dict)

    t0 = time.time()
    print(f"=== Loading {len(rows)} clean N, P, K reagent-tube ROIs from {clean_dir} ===")

    for idx, row in enumerate(rows, 1):
        itype = row["image_type"]
        rel_roi = row.get("clean_roi_path", "")
        roi_path = os.path.join(clean_dir, rel_roi.replace("/", os.sep))
        if not os.path.exists(roi_path) or os.path.getsize(roi_path) == 0:
            continue

        cache_key = rel_roi.replace("\\", "/")
        expected_names = tube_feature_names.get(itype)
        if cache_key in feat_map and expected_names is not None and len(feat_map[cache_key]) == len(expected_names):
            feats = np.array(feat_map[cache_key], dtype=np.float32)
        else:
            roi_bgr = cv2.imread(roi_path)
            if roi_bgr is None:
                continue
            feats, names = extract_reagent_tube_features(roi_bgr, tube_prefix=itype)
            tube_feature_names[itype] = names
            feat_map[cache_key] = [float(x) for x in feats]
            cache_updated = True

        rec = {
            "instance_id": row.get("instance_id", ""),
            "lab_no": row.get("lab_no", ""),
            "image_type": itype,
            "clean_roi_path": roi_path,
            "clean_roi_rel": rel_roi,
            "nitrate_n_mg_kg": _to_float(row.get("nitrate_n_mg_kg")),
            "phosphorus_p_mg_kg": _to_float(row.get("phosphorus_p_mg_kg")),
            "potassium_k_mg_kg": _to_float(row.get("potassium_k_mg_kg")),
            "soil_ph": _to_float(row.get("soil_ph")),
            "ec_us_cm": _to_float(row.get("ec_us_cm")),
            "features": feats,
        }
        records_by_type[itype].append(rec)
        by_iid[rec["instance_id"]][itype] = rec

        if idx % 200 == 0 or idx == len(rows):
            print(f"  Processed {idx}/{len(rows)} tube ROIs [{time.time() - t0:.1f}s]")

    if cache_updated:
        with open(cache_path, "w", encoding="utf-8") as cf:
            json.dump({"schema": FEATURE_SCHEMA_VERSION, "feature_names": tube_feature_names, "features": feat_map}, cf)
        print(f"  Saved feature cache: {cache_path}")

    return records_by_type, by_iid, tube_feature_names


# ====================================================================================================
# TRAINING & EVALUATION PIPELINE
# ====================================================================================================

def run_training(
    clean_dir: str,
    out_dir: str,
    val_ratio: float = 0.20,
    n_folds: int = 5,
    pca_dim: int = 24,
    seed: int = 42,
    refresh_cache: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    records_by_type, by_iid, tube_feature_names = load_clean_npk_tubes(clean_dir, refresh_cache=refresh_cache)

    # Consistent sample-level (instance_id) hold-out split and K-fold assignment shared across ALL heads!
    all_iids = sorted(by_iid.keys())
    rng = random.Random(seed)
    shuffled_iids = list(all_iids)
    rng.shuffle(shuffled_iids)

    n_val = max(1, int(len(shuffled_iids) * val_ratio))
    val_iid_set = set(shuffled_iids[:n_val])

    # Assign every instance_id deterministically to one of `n_folds` folds
    iid_to_fold = {iid: idx % n_folds for idx, iid in enumerate(shuffled_iids)}

    complete_iids = [
        iid for iid in all_iids
        if len(by_iid[iid]) == 3
        and all(
            by_iid[iid]["nitrate"][col] is not None
            for col in ("nitrate_n_mg_kg", "phosphorus_p_mg_kg", "potassium_k_mg_kg", "soil_ph", "ec_us_cm")
        )
    ]

    print(f"\n=== Dataset Summary ===")
    for t in TUBE_TYPES:
        print(f"  Clean `{t}` tube ROIs : {len(records_by_type[t])}")
    print(f"  Unique samples (>=1 NPK tube)    : {len(all_iids)}")
    print(f"  Complete 3-tube samples (N+P+K)  : {len(complete_iids)}")

    # ------------------------------------------------------------------------------------------------
    # STAGE 1: Clean N, P, K Tube Images -> N, P, K (Zero Target Leakage)
    # ------------------------------------------------------------------------------------------------
    print(f"\n=== STAGE 1: Training Image-Only NPK Heads ({n_folds}-Fold Sample-Level CV + 20% Hold-Out) ===")
    holdout_npk = {}
    oof_npk = {}
    oof_npk_by_iid = defaultdict(dict)   # iid -> {target_col: oof_pred}
    ho_npk_by_iid = defaultdict(dict)    # val_iid -> {target_col: ho_pred}

    for tube_type, t_col, label, use_log, lo, hi in NPK_TARGETS:
        recs = [r for r in records_by_type[tube_type] if r[t_col] is not None]

        # Hold-out 80/20
        tr_recs = [r for r in recs if r["instance_id"] not in val_iid_set]
        va_recs = [r for r in recs if r["instance_id"] in val_iid_set]

        X_tr = np.stack([r["features"] for r in tr_recs], axis=0)
        y_tr = np.array([np.clip(r[t_col], lo, hi) for r in tr_recs], dtype=np.float64)
        X_va = np.stack([r["features"] for r in va_recs], axis=0)
        y_va = np.array([np.clip(r[t_col], lo, hi) for r in va_recs], dtype=np.float64)

        head_ho = TubeNutrientRegressorHead(t_col, use_log=use_log, lo=lo, hi=hi, seed=seed)
        head_ho.fit(X_tr, y_tr)
        y_va_pred = head_ho.predict(X_va)
        holdout_npk[t_col] = {"y_true": y_va, "y_pred": y_va_pred, "metrics": regression_metrics(y_va, y_va_pred)}
        for r_obj, yp in zip(va_recs, y_va_pred):
            ho_npk_by_iid[r_obj["instance_id"]][t_col] = float(yp)

        # Sample-level K-fold OOF
        X_all = np.stack([r["features"] for r in recs], axis=0)
        y_all = np.array([np.clip(r[t_col], lo, hi) for r in recs], dtype=np.float64)
        folds = np.array([iid_to_fold[r["instance_id"]] for r in recs], dtype=int)
        oof_preds = np.zeros(len(recs), dtype=np.float64)

        for f in range(n_folds):
            tr_m = folds != f
            va_m = folds == f
            f_head = TubeNutrientRegressorHead(t_col, use_log=use_log, lo=lo, hi=hi, seed=seed)
            f_head.fit(X_all[tr_m], y_all[tr_m])
            oof_preds[va_m] = f_head.predict(X_all[va_m])

        oof_npk[t_col] = {"y_true": y_all, "y_pred": oof_preds, "metrics": regression_metrics(y_all, oof_preds)}
        for r_obj, yp in zip(recs, oof_preds):
            oof_npk_by_iid[r_obj["instance_id"]][t_col] = float(yp)

    # ------------------------------------------------------------------------------------------------
    # STAGE 2: Clean N, P, K Tube Images + NPK -> Soil pH & EC
    #   - Stage 2a: Images + ACTUAL Lab NPK
    #   - Stage 2b: Images + STAGE-1 OOF Predicted NPK (end-to-end image-only cascade)
    # ------------------------------------------------------------------------------------------------
    print(f"=== STAGE 2: Training Multimodal Fusion Heads for Soil pH & EC ({len(complete_iids)} complete 3-tube samples) ===")

    _, npk_feat_names = encode_npk_tabular_features(10.0, 10.0, 100.0)
    X_vis_comp = np.stack([
        np.concatenate([
            by_iid[iid]["nitrate"]["features"],
            by_iid[iid]["phosphorus"]["features"],
            by_iid[iid]["potassium"]["features"],
        ])
        for iid in complete_iids
    ], axis=0)

    X_npk_lab_comp = np.stack([
        encode_npk_tabular_features(
            by_iid[iid]["nitrate"]["nitrate_n_mg_kg"],
            by_iid[iid]["nitrate"]["phosphorus_p_mg_kg"],
            by_iid[iid]["nitrate"]["potassium_k_mg_kg"],
        )[0]
        for iid in complete_iids
    ], axis=0)

    X_npk_oof_comp = np.stack([
        encode_npk_tabular_features(
            oof_npk_by_iid[iid]["nitrate_n_mg_kg"],
            oof_npk_by_iid[iid]["phosphorus_p_mg_kg"],
            oof_npk_by_iid[iid]["potassium_k_mg_kg"],
        )[0]
        for iid in complete_iids
    ], axis=0)

    comp_folds = np.array([iid_to_fold[iid] for iid in complete_iids], dtype=int)
    comp_val_mask = np.array([iid in val_iid_set for iid in complete_iids], dtype=bool)
    comp_tr_mask = ~comp_val_mask

    # For hold-out evaluation of Stage 2b, use hold-out Stage-1 NPK predictions on validation samples (strictly no leakage!)
    X_npk_ho_val = np.stack([
        encode_npk_tabular_features(
            ho_npk_by_iid[iid]["nitrate_n_mg_kg"],
            ho_npk_by_iid[iid]["phosphorus_p_mg_kg"],
            ho_npk_by_iid[iid]["potassium_k_mg_kg"],
        )[0]
        for iid in np.array(complete_iids)[comp_val_mask]
    ], axis=0)

    holdout_chem_lab, oof_chem_lab = {}, {}
    holdout_chem_casc, oof_chem_casc = {}, {}
    oof_chem_lab_by_iid = defaultdict(dict)
    oof_chem_casc_by_iid = defaultdict(dict)

    for t_col, label, use_log, lo, hi in CHEM_TARGETS:
        y_comp = np.array([np.clip(by_iid[iid]["nitrate"][t_col], lo, hi) for iid in complete_iids], dtype=np.float64)

        # --- Stage 2a: Images + Actual Lab NPK ---
        ho_head_lab = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
        ho_head_lab.fit(X_vis_comp[comp_tr_mask], X_npk_lab_comp[comp_tr_mask], y_comp[comp_tr_mask])
        yp_va_lab = ho_head_lab.predict(X_vis_comp[comp_val_mask], X_npk_lab_comp[comp_val_mask])
        holdout_chem_lab[t_col] = {
            "y_true": y_comp[comp_val_mask],
            "y_pred": yp_va_lab,
            "metrics": regression_metrics(y_comp[comp_val_mask], yp_va_lab),
        }

        oof_lab = np.zeros(len(complete_iids), dtype=np.float64)
        for f in range(n_folds):
            tr_m = comp_folds != f
            va_m = comp_folds == f
            f_head = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
            f_head.fit(X_vis_comp[tr_m], X_npk_lab_comp[tr_m], y_comp[tr_m])
            oof_lab[va_m] = f_head.predict(X_vis_comp[va_m], X_npk_lab_comp[va_m])
        oof_chem_lab[t_col] = {"y_true": y_comp, "y_pred": oof_lab, "metrics": regression_metrics(y_comp, oof_lab)}
        for iid, yp in zip(complete_iids, oof_lab):
            oof_chem_lab_by_iid[iid][t_col] = float(yp)

        # --- Stage 2b: Images + Predicted NPK (Cascaded End-to-End) ---
        ho_head_casc = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
        ho_head_casc.fit(X_vis_comp[comp_tr_mask], X_npk_oof_comp[comp_tr_mask], y_comp[comp_tr_mask])
        yp_va_casc = ho_head_casc.predict(X_vis_comp[comp_val_mask], X_npk_ho_val)
        holdout_chem_casc[t_col] = {
            "y_true": y_comp[comp_val_mask],
            "y_pred": yp_va_casc,
            "metrics": regression_metrics(y_comp[comp_val_mask], yp_va_casc),
        }

        oof_casc = np.zeros(len(complete_iids), dtype=np.float64)
        for f in range(n_folds):
            tr_m = comp_folds != f
            va_m = comp_folds == f
            f_head = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
            f_head.fit(X_vis_comp[tr_m], X_npk_oof_comp[tr_m], y_comp[tr_m])
            oof_casc[va_m] = f_head.predict(X_vis_comp[va_m], X_npk_oof_comp[va_m])
        oof_chem_casc[t_col] = {"y_true": y_comp, "y_pred": oof_casc, "metrics": regression_metrics(y_comp, oof_casc)}
        for iid, yp in zip(complete_iids, oof_casc):
            oof_chem_casc_by_iid[iid][t_col] = float(yp)

    # ------------------------------------------------------------------------------------------------
    # FIT FINAL PRODUCTION BUNDLE ON 100% OF AVAILABLE CLEAN DATA
    # ------------------------------------------------------------------------------------------------
    print("=== Fitting Final Production NPKChemistryMultiTaskModel on 100% of Clean Data ===")
    prod_model = NPKChemistryMultiTaskModel(
        tube_feature_names=tube_feature_names,
        npk_feature_names=npk_feat_names,
        seed=seed,
    )

    for tube_type, t_col, _, use_log, lo, hi in NPK_TARGETS:
        recs = [r for r in records_by_type[tube_type] if r[t_col] is not None]
        X_full = np.stack([r["features"] for r in recs], axis=0)
        y_full = np.array([np.clip(r[t_col], lo, hi) for r in recs], dtype=np.float64)
        head = TubeNutrientRegressorHead(t_col, use_log=use_log, lo=lo, hi=hi, seed=seed)
        head.fit(X_full, y_full)
        prod_model.npk_heads[t_col] = head

    modality_weights = {}
    for t_col, _, use_log, lo, hi in CHEM_TARGETS:
        y_comp = np.array([np.clip(by_iid[iid]["nitrate"][t_col], lo, hi) for iid in complete_iids], dtype=np.float64)
        h_lab = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
        h_lab.fit(X_vis_comp, X_npk_lab_comp, y_comp)
        prod_model.chem_heads_lab_npk[t_col] = h_lab
        modality_weights[t_col] = h_lab.modality_weight_summary()

        h_casc = MultimodalChemistryFusionHead(t_col, use_log=use_log, lo=lo, hi=hi, pca_dim=pca_dim, seed=seed)
        h_casc.fit(X_vis_comp, X_npk_oof_comp, y_comp)
        prod_model.chem_heads_cascaded[t_col] = h_casc

    model_path = os.path.join(out_dir, "npk_ph_ec_model.joblib")
    joblib.dump(prod_model, model_path)

    # ------------------------------------------------------------------------------------------------
    # SAVE OOF PREDICTIONS CSV, PARITY PLOTS & MARKDOWN REPORT
    # ------------------------------------------------------------------------------------------------
    oof_csv = os.path.join(out_dir, "oof_predictions.csv")
    csv_rows = []
    for iid in all_iids:
        any_rec = next(iter(by_iid[iid].values()))
        csv_rows.append({
            "lab_no": any_rec["lab_no"],
            "instance_id": iid,
            "has_all_3_tubes": iid in oof_chem_lab_by_iid,
            "true_nitrate_n_mg_kg": any_rec["nitrate_n_mg_kg"],
            "pred_nitrate_n_mg_kg": round(oof_npk_by_iid[iid]["nitrate_n_mg_kg"], 2) if "nitrate_n_mg_kg" in oof_npk_by_iid[iid] else "",
            "true_phosphorus_p_mg_kg": any_rec["phosphorus_p_mg_kg"],
            "pred_phosphorus_p_mg_kg": round(oof_npk_by_iid[iid]["phosphorus_p_mg_kg"], 2) if "phosphorus_p_mg_kg" in oof_npk_by_iid[iid] else "",
            "true_potassium_k_mg_kg": any_rec["potassium_k_mg_kg"],
            "pred_potassium_k_mg_kg": round(oof_npk_by_iid[iid]["potassium_k_mg_kg"], 2) if "potassium_k_mg_kg" in oof_npk_by_iid[iid] else "",
            "true_soil_ph": any_rec["soil_ph"],
            "pred_soil_ph_lab_npk_fusion": round(oof_chem_lab_by_iid[iid]["soil_ph"], 2) if "soil_ph" in oof_chem_lab_by_iid[iid] else "",
            "pred_soil_ph_cascaded": round(oof_chem_casc_by_iid[iid]["soil_ph"], 2) if "soil_ph" in oof_chem_casc_by_iid[iid] else "",
            "true_ec_us_cm": any_rec["ec_us_cm"],
            "pred_ec_us_cm_lab_npk_fusion": round(oof_chem_lab_by_iid[iid]["ec_us_cm"], 2) if "ec_us_cm" in oof_chem_lab_by_iid[iid] else "",
            "pred_ec_us_cm_cascaded": round(oof_chem_casc_by_iid[iid]["ec_us_cm"], 2) if "ec_us_cm" in oof_chem_casc_by_iid[iid] else "",
        })
    with open(oof_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    npk_png = os.path.join(out_dir, "01_npk_parity_plots.png")
    chem_png = os.path.join(out_dir, "02_ph_ec_parity_plots.png")
    plot_npk_parity(oof_npk, npk_png)
    plot_ph_ec_parity(oof_chem_lab, oof_chem_casc, chem_png)

    # Console Summary
    print("\n" + "=" * 112)
    print(" STAGE 1: CLEAN N, P, K TUBE IMAGES -> PREDICTED N, P, K")
    print("=" * 112)
    print(f"{'Evaluation':<14} | {'Target':<22} | {'N':>4} | {'MAE':>7} | {'MedAE':>7} | {'RMSE':>7} | {'Pearson r':>9} | {'Spearman':>9} | {'R2':>7}")
    print("-" * 112)
    for split_name, res_map in [("Hold-Out 20%", holdout_npk), (f"{n_folds}-Fold OOF", oof_npk)]:
        for _, t_col, label, _, _, _ in NPK_TARGETS:
            m = res_map[t_col]["metrics"]
            print(
                f"{split_name:<14} | {label:<22} | {m['n']:>4d} | {m['mae']:>7.2f} | {m['med_ae']:>7.2f} | "
                f"{m['rmse']:>7.2f} | {m['pearson_r']:>+9.3f} | {m['spearman_rho']:>+9.3f} | {m['r2']:>+7.3f}"
            )

    print("\n" + "=" * 112)
    print(" STAGE 2: PREDICTING SOIL pH & EC (Images + Actual Lab NPK vs. Images-Only Cascaded)")
    print("=" * 112)
    print(f"{'Mode & Split':<34} | {'Target':<12} | {'N':>4} | {'MAE':>7} | {'MedAE':>7} | {'RMSE':>7} | {'Pearson r':>9} | {'Spearman':>9} | {'R2':>7}")
    print("-" * 112)
    for mode_split, res_map in [
        ("Lab-NPK+Images (Hold-Out 20%)", holdout_chem_lab),
        (f"Lab-NPK+Images ({n_folds}-Fold OOF)", oof_chem_lab),
        ("Images-Only Casc (Hold-Out 20%)", holdout_chem_casc),
        (f"Images-Only Casc ({n_folds}-Fold OOF)", oof_chem_casc),
    ]:
        for t_col, label, _, _, _ in CHEM_TARGETS:
            m = res_map[t_col]["metrics"]
            print(
                f"{mode_split:<34} | {label:<12} | {m['n']:>4d} | {m['mae']:>7.2f} | {m['med_ae']:>7.2f} | "
                f"{m['rmse']:>7.2f} | {m['pearson_r']:>+9.3f} | {m['spearman_rho']:>+9.3f} | {m['r2']:>+7.3f}"
            )

    print("\nLearned Stage 2a Modality Weights (Lab-NPK + 3-Tube Visual Fusion):")
    for t_col, wsum in modality_weights.items():
        print(
            f"  {t_col:<10}: Tabular-NPK={wsum['tabular_npk']:.2f} | "
            f"Visual-3Tubes={wsum['visual_3tubes']:.2f} | Joint-Fusion={wsum['joint_fusion']:.2f}"
        )

    # Markdown Report
    report_path = os.path.join(out_dir, "npk_ph_ec_model_report.md")
    lines = [
        "# Multimodal Soil Chemistry Model (Clean N, P, K Images + Lab NPK $\\rightarrow$ NPK, pH, EC)",
        "",
        "## 1. Architecture Summary",
        f"- **Clean N, P, K Tube ROIs:** `nitrate` ({len(records_by_type['nitrate'])}), `phosphorus` ({len(records_by_type['phosphorus'])}), `potassium` ({len(records_by_type['potassium'])})",
        f"- **Complete 3-Tube Samples (for pH & EC fusion):** `{len(complete_iids)}`",
        "- **Stage 1 (Image-Only $\\rightarrow$ N, P, K):** Dedicated 109-D colorimetric/Beer-Lambert/turbidity descriptor per tube feeds a 5-learner stacked regressor (`ExtraTrees`, `RandomForest`, `HistGradientBoosting`, `MLP`, `RidgeCV`) with zero target leakage.",
        "- **Stage 2a (Clean N, P, K Images + Actual Lab NPK $\\rightarrow$ pH, EC):** Modality-balanced fusion combining PCA-compressed 3-tube visual descriptors + 14 engineered NPK ionic/ratio features via learned non-negative simplex weights.",
        "- **Stage 2b (Clean N, P, K Images + OOF-Predicted NPK $\\rightarrow$ pH, EC):** End-to-end image-only cascade fallback when lab NPK values are not supplied at inference time.",
        "",
        "## 2. Stage 1 Performance — Predicting N, P, K from Clean Tube Images",
        "| Split | Target | N | MAE | MedAE | RMSE | Pearson $r$ | Spearman $\\rho$ | $R^2$ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_name, res_map in [("Hold-Out 20%", holdout_npk), (f"{n_folds}-Fold OOF", oof_npk)]:
        for _, t_col, label, _, _, _ in NPK_TARGETS:
            m = res_map[t_col]["metrics"]
            lines.append(
                f"| {split_name} | **{label}** | {m['n']} | `{m['mae']:.2f}` | `{m['med_ae']:.2f}` | "
                f"`{m['rmse']:.2f}` | `{m['pearson_r']:+.3f}` | `{m['spearman_rho']:+.3f}` | `{m['r2']:+.3f}` |"
            )

    lines.extend([
        "",
        "## 3. Stage 2 Performance — Predicting Soil pH & EC",
        "| Mode & Split | Target | N | MAE | MedAE | RMSE | Pearson $r$ | Spearman $\\rho$ | $R^2$ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode_split, res_map in [
        ("Lab-NPK + Images (Hold-Out 20%)", holdout_chem_lab),
        (f"Lab-NPK + Images ({n_folds}-Fold OOF)", oof_chem_lab),
        ("Images-Only Cascaded (Hold-Out 20%)", holdout_chem_casc),
        (f"Images-Only Cascaded ({n_folds}-Fold OOF)", oof_chem_casc),
    ]:
        for t_col, label, _, _, _ in CHEM_TARGETS:
            m = res_map[t_col]["metrics"]
            lines.append(
                f"| {mode_split} | **{label}** | {m['n']} | `{m['mae']:.2f}` | `{m['med_ae']:.2f}` | "
                f"`{m['rmse']:.2f}` | `{m['pearson_r']:+.3f}` | `{m['spearman_rho']:+.3f}` | `{m['r2']:+.3f}` |"
            )

    lines.extend([
        "",
        "### Learned Stage 2a Modality Weights",
        "| Target | Tabular NPK Weight | Visual 3-Tube Weight | Joint Fusion Weight |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for t_col, wsum in modality_weights.items():
        lines.append(f"| `{t_col}` | `{wsum['tabular_npk']:.2f}` | `{wsum['visual_3tubes']:.2f}` | `{wsum['joint_fusion']:.2f}` |")

    lines.extend([
        "",
        "## 4. Saved Artifacts",
        f"- **Model Bundle:** `{model_path}`",
        f"- **OOF Predictions CSV:** `{oof_csv}`",
        f"- **Stage 1 NPK Parity Plots:** `{npk_png}`",
        f"- **Stage 2 pH & EC Parity Plots:** `{chem_png}`",
    ])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\nSaved Artifacts:")
    print(f"  Model Bundle     : {model_path}")
    print(f"  OOF Predictions  : {oof_csv}")
    print(f"  NPK Parity Plots : {npk_png}")
    print(f"  pH/EC Plots      : {chem_png}")
    print(f"  Markdown Report  : {report_path}")


# ====================================================================================================
# INFERENCE CLI HELPERS
# ====================================================================================================

def _load_or_crop_tube(img_path: str) -> np.ndarray:
    img_bgr = load_bgr_exif_upright(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    # Auto-crop if raw full-resolution photo (>1500px) rather than already-cropped ROI
    if max(img_bgr.shape[:2]) > 1500:
        _, (x1, y1, x2, y2), _, _ = propose_test_tube_liquid_prompt(img_bgr)
        crop = img_bgr[y1:y2, x1:x2]
        return crop if crop.size > 0 else img_bgr
    return img_bgr


def predict_cli(out_dir: str, n_img: str, p_img: str, k_img: str,
                lab_n: float = None, lab_p: float = None, lab_k: float = None):
    model_path = os.path.join(out_dir, "npk_ph_ec_model.joblib")
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model not found at {model_path}. Run training first.")
        sys.exit(1)

    model: NPKChemistryMultiTaskModel = joblib.load(model_path)
    res = model.predict_from_tubes(
        _load_or_crop_tube(n_img),
        _load_or_crop_tube(p_img),
        _load_or_crop_tube(k_img),
        lab_n=lab_n, lab_p=lab_p, lab_k=lab_k,
    )
    print(f"\n=== NPK + Soil Chemistry Prediction ({res['ph_ec_mode']}) ===")
    print(f"  Predicted Nitrate-N (from image)    : {res['pred_nitrate_n_mg_kg']:.2f} mg/kg")
    print(f"  Predicted Phosphorus-P (from image) : {res['pred_phosphorus_p_mg_kg']:.2f} mg/kg")
    print(f"  Predicted Potassium-K (from image)  : {res['pred_potassium_k_mg_kg']:.2f} mg/kg")
    print(f"  Predicted Soil pH                   : {res['pred_soil_ph']:.2f}")
    print(f"  Predicted EC                        : {res['pred_ec_us_cm']:.2f} uS/cm")


def predict_sample_cli(clean_dir: str, out_dir: str, sample_query: str, use_lab_npk: bool = True):
    manifest_path = os.path.join(clean_dir, "clean_rois_manifest.csv")
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r.get("image_type") in TUBE_TYPES
            and sample_query.lower() in (r.get("lab_no", "").lower(), r.get("instance_id", "").lower())
        ]
    by_t = {r["image_type"]: r for r in rows}
    if len(by_t) < 3:
        print(f"Sample '{sample_query}' does not have all 3 clean N, P, K tube images in {manifest_path} (found: {list(by_t.keys())}).")
        sys.exit(1)

    n_p = os.path.join(clean_dir, by_t["nitrate"]["clean_roi_path"].replace("/", os.sep))
    p_p = os.path.join(clean_dir, by_t["phosphorus"]["clean_roi_path"].replace("/", os.sep))
    k_p = os.path.join(clean_dir, by_t["potassium"]["clean_roi_path"].replace("/", os.sep))

    ref = by_t["nitrate"]
    lab_n = _to_float(ref.get("nitrate_n_mg_kg")) if use_lab_npk else None
    lab_p = _to_float(ref.get("phosphorus_p_mg_kg")) if use_lab_npk else None
    lab_k = _to_float(ref.get("potassium_k_mg_kg")) if use_lab_npk else None

    predict_cli(out_dir, n_p, p_p, k_p, lab_n=lab_n, lab_p=lab_p, lab_k=lab_k)
    print("\n  Lab Ground Truth:")
    print(f"    Nitrate-N    : {ref.get('nitrate_n_mg_kg')} mg/kg")
    print(f"    Phosphorus-P : {ref.get('phosphorus_p_mg_kg')} mg/kg")
    print(f"    Potassium-K  : {ref.get('potassium_k_mg_kg')} mg/kg")
    print(f"    Soil pH      : {ref.get('soil_ph')}")
    print(f"    EC           : {ref.get('ec_us_cm')} uS/cm")


def main():
    parser = argparse.ArgumentParser(
        description="Two-stage multimodal model: Clean N, P, K tube images + Lab NPK -> NPK, Soil pH, and EC."
    )
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="Path to dataset root folder.")
    parser.add_argument("--clean-dir", default=None, help="Path to clean ROIs folder (default: <dataset-root>/all_clean_rois).")
    parser.add_argument("--out-dir", default=None, help="Output folder (default: <dataset-root>/npk_ph_ec_model).")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Hold-out validation split ratio (default: 0.20).")
    parser.add_argument("--folds", type=int, default=5, help="Sample-level CV folds (default: 5).")
    parser.add_argument("--pca-dim", type=int, default=24, help="PCA components for 3-tube visual block in Stage 2 fusion (default: 24).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--refresh-cache", action="store_true", help="Re-extract tube features instead of using cached JSON.")
    # Inference arguments
    parser.add_argument("--nitrate-img", type=str, default=None, help="Path to nitrate tube image for inference.")
    parser.add_argument("--phosphorus-img", type=str, default=None, help="Path to phosphorus tube image for inference.")
    parser.add_argument("--potassium-img", type=str, default=None, help="Path to potassium tube image for inference.")
    parser.add_argument("--lab-n", type=float, default=None, help="Optional actual lab Nitrate-N (mg/kg) for Stage 2a fusion.")
    parser.add_argument("--lab-p", type=float, default=None, help="Optional actual lab Phosphorus-P (mg/kg) for Stage 2a fusion.")
    parser.add_argument("--lab-k", type=float, default=None, help="Optional actual lab Potassium-K (mg/kg) for Stage 2a fusion.")
    parser.add_argument("--predict-sample", type=str, default=None, help="Lab number or instance_id from clean_rois_manifest.csv.")
    parser.add_argument("--no-lab-npk", action="store_true", help="When using --predict-sample, test image-only cascaded pH/EC prediction.")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    clean_dir = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.join(dataset_root, "all_clean_rois")
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(dataset_root, "npk_ph_ec_model")

    if args.nitrate_img and args.phosphorus_img and args.potassium_img:
        predict_cli(
            out_dir,
            os.path.abspath(args.nitrate_img),
            os.path.abspath(args.phosphorus_img),
            os.path.abspath(args.potassium_img),
            lab_n=args.lab_n, lab_p=args.lab_p, lab_k=args.lab_k,
        )
        return

    if args.predict_sample:
        predict_sample_cli(clean_dir, out_dir, args.predict_sample, use_lab_npk=not args.no_lab_npk)
        return

    run_training(
        clean_dir=clean_dir,
        out_dir=out_dir,
        val_ratio=args.val_ratio,
        n_folds=args.folds,
        pca_dim=args.pca_dim,
        seed=args.seed,
        refresh_cache=args.refresh_cache,
    )


if __name__ == "__main__":
    main()

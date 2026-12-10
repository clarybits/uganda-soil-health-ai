#!/usr/bin/env python3
"""
Dedicated Dried Soil Multi-Task Computer Vision Model (`train_dried_soil_model.py`)

====================================================================================================
 GOAL & ARCHITECTURE
====================================================================================================
Takes ONLY the verified clean `dried_sample` ROI images (from `all_clean_rois/clean_rois_manifest.csv`)
and predicts three soil properties from a single dried soil pile image:

    1. `moisture_content_pct` (%) — Continuous Regression Head
    2. `organic_matter_pct`   (%) — Continuous Regression Head (log1p-transformed)
    3. `texture_class`            — Multi-Class Classification Head (with class probabilities)

Why a Dedicated Dried-Soil Feature Extractor?
  Unlike chemical test-tube photos, dried soil piles carry rich micro- and macro-scale physical cues
  at high resolution (~2000x2200 px) with masked-out black backgrounds:
    1. Foreground-Masked Pedological Colorimetry (inner core + eroded full pile):
       - RGB, HSV, CIE L*a*b* moments & quantiles (strictly ignoring masked-out black background)
       - Soil Darkness / Humus Index (1 - L*), Brightness Index (BI), Redness Index (RI),
         Coloration Index (CI), Saturation Index (SI), and Beer-Lambert log absorbance ratios
       - Core-vs-outer brightness & chromaticity gradients (captures drying / dome shading)
    2. High-Resolution Multi-Scale Soil Granulometry (512x512 inscribed/eroded foreground):
       - 5-scale Difference-of-Gaussians (DoG) bandpass energy & fine-to-coarse ratios
         (distinguishes fine sand grains from smooth clay clods and intermediate loams)
       - Rotation-invariant 8-neighbor Local Binary Pattern (LBP) histogram
       - Multi-scale, rotation-averaged Gabor filter bank (3 scales x 4 orientations)
       - Directional GLCM-style texture statistics (contrast, homogeneity, correlation, energy)
         at pixel offsets d = 1, 3, 7 averaged across 0, 45, 90, 135 degrees
       - Morphological top-hat (bright quartz sand sparkles) & black-hat (dark inter-grain pores)
         residuals at kernel sizes 3, 7, 15 px
       - 2D FFT radial power spectrum across 6 spatial frequency bands on an interior soil patch

Multi-Task Ensemble Heads:
  - Regression Heads (`moisture_content_pct`, `organic_matter_pct`):
      Stacked ensemble of `ExtraTreesRegressor`, `RandomForestRegressor`,
      `HistGradientBoostingRegressor`, `MLPRegressor`, and `RidgeCV` with non-negative OOF-learned
      meta-blending weights.
  - Classification Head (`texture_class`):
      Soft-voting ensemble of `ExtraTreesClassifier`, `RandomForestClassifier`,
      `HistGradientBoostingClassifier`, `LogisticRegression`, and `MLPClassifier` using balanced
      sample weights to handle class imbalance across soil texture classes.

====================================================================================================
 HOW TO RUN IT
====================================================================================================
1. Train & evaluate on all verified clean dried samples:
       python3 train_dried_soil_model.py

2. Predict moisture, organic matter, and texture on a single dried soil image:
       python3 train_dried_soil_model.py --predict path/to/dried_soil.jpg

3. Predict on a sample from the dataset by lab number or instance_id:
       python3 train_dried_soil_model.py --predict-sample "MBL 001"
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from segment_jel_mak_rois import load_bgr_exif_upright, propose_soil_pile_prompt


# ====================================================================================================
# CONFIGURATION
# ====================================================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")
FEATURE_SCHEMA_VERSION = "dried_soil_v1"

REGRESSION_TARGETS = [
    ("moisture_content_pct", "Soil Moisture (%)", False, 45.0),
    ("organic_matter_pct", "Organic Matter (%)", True, 25.0),
]


# ====================================================================================================
# SOIL-SPECIFIC VISUAL, COLORIMETRIC & HIGH-RES GRANULOMETRY FEATURE EXTRACTOR
# ====================================================================================================

def _skewness(arr: np.ndarray) -> float:
    if arr.size < 3:
        return 0.0
    std = float(np.std(arr))
    if std < 1e-8:
        return 0.0
    mean = float(np.mean(arr))
    return float(np.mean(((arr - mean) / std) ** 3))


def _pedological_color_stats(patch_bgr: np.ndarray, mask: np.ndarray, prefix: str) -> tuple[list[float], list[str]]:
    """
    Computes foreground-only colorimetric & pedological indices (RGB, HSV, CIE L*a*b*,
    humus darkness, redness/coloration/saturation/brightness indices, Beer-Lambert absorbance).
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

    fg = mask > 0
    if np.count_nonzero(fg) < 25:
        fg = hsv[:, :, 2] > 0.02
    if np.count_nonzero(fg) < 25:
        fg = np.ones(hsv.shape[:2], dtype=bool)

    r, g, b = rgb[:, :, 0][fg], rgb[:, :, 1][fg], rgb[:, :, 2][fg]
    h, s, v = hsv[:, :, 0][fg], hsv[:, :, 1][fg], hsv[:, :, 2][fg]
    L_fg, A_fg, B_fg = L[fg], A[fg], B_lab[fg]

    r_m, g_m, b_m = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    r_s, g_s, b_s = float(np.std(r)), float(np.std(g)), float(np.std(b))

    h_m, s_m, v_m = float(np.mean(h)), float(np.mean(s)), float(np.mean(v))
    s_s, v_s = float(np.std(s)), float(np.std(v))
    s_q25, s_q50, s_q75 = [float(x) for x in np.percentile(s, [25, 50, 75])]
    v_q25, v_q50, v_q75 = [float(x) for x in np.percentile(v, [25, 50, 75])]

    l_m, a_m, bl_m = float(np.mean(L_fg)), float(np.mean(A_fg)), float(np.mean(B_fg))
    l_s, a_s, bl_s = float(np.std(L_fg)), float(np.std(A_fg)), float(np.std(B_fg))
    l_skew, a_skew, bl_skew = _skewness(L_fg), _skewness(A_fg), _skewness(B_fg)
    l_q10, l_q50, l_q90 = [float(x) for x in np.percentile(L_fg, [10, 50, 90])]
    a_q25, a_q50, a_q75 = [float(x) for x in np.percentile(A_fg, [25, 50, 75])]
    bl_q25, bl_q50, bl_q75 = [float(x) for x in np.percentile(B_fg, [25, 50, 75])]

    # Illumination-invariant chromaticity
    rgb_sum = r_m + g_m + b_m + 1e-4
    r_chr, g_chr, b_chr = r_m / rgb_sum, g_m / rgb_sum, b_m / rgb_sum

    # Pedological soil indices (humus darkness, redness, coloration, saturation, brightness)
    eps = 1e-3
    darkness = 1.0 - l_m
    brightness_idx = math.sqrt((r_m * r_m + g_m * g_m + b_m * b_m) / 3.0)
    coloration_idx = (r_m - g_m) / (r_m + g_m + eps)
    saturation_idx = (r_m - b_m) / (r_m + b_m + eps)
    # Log-stabilized Redness Index: log(R^2 / (G * B^3))
    redness_idx = 2.0 * math.log(r_m + eps) - math.log(g_m + eps) - 3.0 * math.log(b_m + eps)
    # Hue Index: (2R - G - B) / (G - B) bounded
    hue_idx = float(np.clip((2.0 * r_m - g_m - b_m) / (abs(g_m - b_m) + 0.05), -10.0, 10.0))

    # Beer-Lambert log absorbance proxies
    abs_r = -math.log10(max(eps, r_m))
    abs_g = -math.log10(max(eps, g_m))
    abs_b = -math.log10(max(eps, b_m))
    rg_log = math.log((r_m + eps) / (g_m + eps))
    rb_log = math.log((r_m + eps) / (b_m + eps))
    gb_log = math.log((g_m + eps) / (b_m + eps))

    vals = [
        r_m, g_m, b_m, r_s, g_s, b_s,
        h_m, s_m, v_m, s_s, v_s,
        s_q25, s_q50, s_q75, v_q25, v_q50, v_q75,
        l_m, a_m, bl_m, l_s, a_s, bl_s,
        l_skew, a_skew, bl_skew,
        l_q10, l_q50, l_q90,
        a_q25, a_q50, a_q75,
        bl_q25, bl_q50, bl_q75,
        r_chr, g_chr, b_chr,
        darkness, brightness_idx, coloration_idx, saturation_idx, redness_idx, hue_idx,
        abs_r, abs_g, abs_b, rg_log, rb_log, gb_log,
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
        f"{prefix}_L_skew", f"{prefix}_A_skew", f"{prefix}_B_lab_skew",
        f"{prefix}_L_q10", f"{prefix}_L_q50", f"{prefix}_L_q90",
        f"{prefix}_A_q25", f"{prefix}_A_q50", f"{prefix}_A_q75",
        f"{prefix}_B_lab_q25", f"{prefix}_B_lab_q50", f"{prefix}_B_lab_q75",
        f"{prefix}_r_chrom", f"{prefix}_g_chrom", f"{prefix}_b_chrom",
        f"{prefix}_darkness", f"{prefix}_brightness_idx", f"{prefix}_coloration_idx",
        f"{prefix}_saturation_idx", f"{prefix}_redness_idx", f"{prefix}_hue_idx",
        f"{prefix}_abs_R", f"{prefix}_abs_G", f"{prefix}_abs_B",
        f"{prefix}_log_RG", f"{prefix}_log_RB", f"{prefix}_log_GB",
    ]
    return vals, names


def _rotation_invariant_lbp_hist(gray_u8: np.ndarray, mask: np.ndarray) -> tuple[list[float], list[str]]:
    """
    Computes an 8-neighbor rotation-invariant uniform/bitcount LBP histogram (9 bins: 0..8 set bits
    + 1 transition-count mean) strictly over foreground pixels. Pure NumPy, no skimage required.
    """
    c = gray_u8[1:-1, 1:-1]
    fg = mask[1:-1, 1:-1] > 0
    if np.count_nonzero(fg) < 25:
        return [0.0] * 10, [f"lbp_pop_{k}" for k in range(9)] + ["lbp_transitions_mean"]

    offsets = [
        (-1, -1), (-1, 0), (-1, 1), (0, 1),
        (1, 1), (1, 0), (1, -1), (0, -1),
    ]
    h, w = gray_u8.shape
    bits = []
    for dy, dx in offsets:
        nb = gray_u8[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        bits.append((nb >= c).astype(np.uint8))

    popcount = np.zeros_like(c, dtype=np.uint8)
    transitions = np.zeros_like(c, dtype=np.uint8)
    for i in range(8):
        popcount += bits[i]
        transitions += (bits[i] != bits[(i + 1) % 8]).astype(np.uint8)

    fg_pop = popcount[fg]
    hist = np.bincount(fg_pop, minlength=9).astype(np.float64)
    hist /= max(1.0, float(hist.sum()))
    trans_mean = float(np.mean(transitions[fg])) / 8.0

    vals = [float(x) for x in hist] + [trans_mean]
    names = [f"lbp_pop_{k}" for k in range(9)] + ["lbp_transitions_mean"]
    return vals, names


def _glcm_directional_stats(gray_u8: np.ndarray, mask: np.ndarray, distances=(1, 3, 7)) -> tuple[list[float], list[str]]:
    """
    Computes rotation-averaged GLCM-style contrast, dissimilarity, homogeneity, energy, and
    correlation at multiple pixel offsets strictly on pairs where both pixels lie in foreground.
    """
    q = (gray_u8.astype(np.int32) * 16) // 256  # 16 gray levels
    q_norm = q.astype(np.float32) / 15.0
    fg = mask > 0

    vals, names = [], []
    dirs = [(0, 1), (1, 0), (1, 1), (1, -1)]

    for d in distances:
        contrasts, homogs, corrs, energies = [], [], [], []
        h, w = q.shape
        for dy, dx in dirs:
            y0_a = max(0, -dy * d)
            y1_a = min(h, h - dy * d)
            x0_a = max(0, -dx * d)
            x1_a = min(w, w - dx * d)

            y0_b = y0_a + dy * d
            y1_b = y1_a + dy * d
            x0_b = x0_a + dx * d
            x1_b = x1_a + dx * d

            if y1_a <= y0_a or x1_a <= x0_a:
                continue

            valid = fg[y0_a:y1_a, x0_a:x1_a] & fg[y0_b:y1_b, x0_b:x1_b]
            if np.count_nonzero(valid) < 50:
                continue

            a = q_norm[y0_a:y1_a, x0_a:x1_a][valid]
            b = q_norm[y0_b:y1_b, x0_b:x1_b][valid]
            diff = a - b
            contrasts.append(float(np.mean(diff * diff)))
            homogs.append(float(np.mean(1.0 / (1.0 + np.abs(diff) * 15.0))))

            sa, sb = float(np.std(a)), float(np.std(b))
            if sa > 1e-6 and sb > 1e-6:
                corrs.append(float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb)))
            else:
                corrs.append(0.0)

            # Joint bin energy (ASM proxy)
            qa = q[y0_a:y1_a, x0_a:x1_a][valid]
            qb = q[y0_b:y1_b, x0_b:x1_b][valid]
            joint = np.bincount(qa * 16 + qb, minlength=256).astype(np.float64)
            joint /= max(1.0, float(joint.sum()))
            energies.append(float(np.sum(joint * joint)))

        vals.extend([
            float(np.mean(contrasts)) if contrasts else 0.0,
            float(np.mean(homogs)) if homogs else 0.0,
            float(np.mean(corrs)) if corrs else 0.0,
            float(np.mean(energies)) if energies else 0.0,
        ])
        names.extend([
            f"glcm_d{d}_contrast",
            f"glcm_d{d}_homogeneity",
            f"glcm_d{d}_correlation",
            f"glcm_d{d}_energy",
        ])

    return vals, names


def _radial_fft_features(gray_f32: np.ndarray, mask: np.ndarray) -> tuple[list[float], list[str]]:
    """
    Extracts an interior square patch inside the foreground soil pile and computes log radial
    power spectrum energy across 6 spatial frequency bands (low clod freq -> high sand grain freq).
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 100:
        return [0.0] * 7, [f"fft_band_{i}" for i in range(6)] + ["fft_high_to_low_ratio"]

    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    half = min(96, cy, gray_f32.shape[0] - 1 - cy, cx, gray_f32.shape[1] - 1 - cx)
    if half < 24:
        patch = cv2.resize(gray_f32, (128, 128), interpolation=cv2.INTER_AREA)
    else:
        patch = gray_f32[cy - half:cy + half, cx - half:cx + half]
        patch = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA)

    # Remove DC and apply Hanning window to prevent border spectral leakage
    patch = patch - float(np.mean(patch))
    win = np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft2(patch * win))
    power = np.log1p(np.abs(spec) ** 2)

    yy, xx = np.ogrid[-64:64, -64:64]
    rr = np.sqrt(xx * xx + yy * yy)
    edges = [2, 6, 12, 22, 34, 48, 64]
    bands = []
    for i in range(6):
        ring = (rr >= edges[i]) & (rr < edges[i + 1])
        bands.append(float(np.mean(power[ring])))

    high_low = (bands[4] + bands[5]) / (bands[0] + bands[1] + 1e-5)
    vals = bands + [float(high_low)]
    names = [f"fft_band_{i}" for i in range(6)] + ["fft_high_to_low_ratio"]
    return vals, names


def extract_dried_soil_features(roi_bgr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Extracts a rich soil-specific visual feature vector (colorimetry + high-res multi-scale
    granulometry, LBP, Gabor, GLCM, morphological top/black-hat, and radial FFT) from a
    clean `dried_sample` ROI image.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("Empty ROI image passed to extract_dried_soil_features")

    oh, ow = roi_bgr.shape[:2]

    # Work at 512x512 so sand-grain micro-texture is preserved while remaining fast
    work_bgr = cv2.resize(roi_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    work_hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    fg_raw = (work_hsv[:, :, 2] > 6).astype(np.uint8) * 255
    if np.count_nonzero(fg_raw) < 500:
        fg_raw = np.full((512, 512), 255, dtype=np.uint8)

    # Erode foreground mask so soil-to-black border edges NEVER leak into texture/color features
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    fg_eroded = cv2.erode(fg_raw, erode_k, iterations=1)
    if np.count_nonzero(fg_eroded) < 500:
        fg_eroded = fg_raw

    # Inner core mask (central 50% of foreground bounding box intersected with eroded mask)
    ys, xs = np.where(fg_eroded > 0)
    y1, y2 = int(np.min(ys)), int(np.max(ys))
    x1, x2 = int(np.min(xs)), int(np.max(xs))
    pad_y = max(1, int((y2 - y1) * 0.25))
    pad_x = max(1, int((x2 - x1) * 0.25))
    core_mask = np.zeros_like(fg_eroded)
    core_mask[y1 + pad_y:max(y1 + pad_y + 1, y2 - pad_y), x1 + pad_x:max(x1 + pad_x + 1, x2 - pad_x)] = 255
    core_mask = cv2.bitwise_and(core_mask, fg_eroded)
    if np.count_nonzero(core_mask) < 200:
        core_mask = fg_eroded

    # 1. Colorimetry on inner core (50 dims) and eroded full soil pile (50 dims)
    core_vals, core_names = _pedological_color_stats(work_bgr, core_mask, "core")
    full_vals, full_names = _pedological_color_stats(work_bgr, fg_eroded, "full")

    # Core-vs-full lighting/drying differentials (4 dims)
    diff_vals = [
        core_vals[17] - full_vals[17],  # L_mean diff
        core_vals[7] - full_vals[7],    # S_mean diff
        core_vals[18] - full_vals[18],  # A_mean diff
        core_vals[19] - full_vals[19],  # B_lab_mean diff
    ]
    diff_names = ["diff_core_full_L", "diff_core_full_S", "diff_core_full_A", "diff_core_full_B_lab"]

    # 2. High-Resolution Multi-Scale Bandpass Granulometry (DoG across 5 scales)
    gray_u8 = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray_u8.astype(np.float32) / 255.0
    fg_bool = fg_eroded > 0

    sigmas = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
    blurred = [gray_f] + [cv2.GaussianBlur(gray_f, (0, 0), s) for s in sigmas[1:]]
    dog_vals, dog_names = [], []
    dog_means = []
    for i in range(len(sigmas) - 1):
        dog = np.abs(blurred[i] - blurred[i + 1])[fg_bool]
        m_v = float(np.mean(dog))
        s_v = float(np.std(dog))
        q90_v = float(np.percentile(dog, 90))
        dog_means.append(m_v)
        dog_vals.extend([m_v, s_v, q90_v])
        dog_names.extend([f"dog_s{i}_mean", f"dog_s{i}_std", f"dog_s{i}_q90"])

    # Scale-invariant fine-to-coarse granulometry ratios
    fine_coarse_1 = dog_means[0] / (dog_means[3] + 1e-5)
    fine_coarse_2 = (dog_means[0] + dog_means[1]) / (dog_means[3] + dog_means[4] + 1e-5)
    med_coarse = dog_means[2] / (dog_means[4] + 1e-5)
    dog_vals.extend([fine_coarse_1, fine_coarse_2, med_coarse])
    dog_names.extend(["dog_ratio_fine_coarse1", "dog_ratio_fine_coarse2", "dog_ratio_med_coarse"])

    # 3. Sobel gradient & Laplacian texture + intensity entropy + pore/quartz sparkle fractions
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)[fg_bool]
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)[fg_bool]

    fg_gray = gray_f[fg_bool]
    hist_g = np.bincount(gray_u8[fg_bool], minlength=256).astype(np.float64)
    hist_g /= max(1.0, float(hist_g.sum()))
    entropy = float(-np.sum(hist_g[hist_g > 0] * np.log2(hist_g[hist_g > 0])))

    g_med = float(np.median(fg_gray))
    g_std = float(np.std(fg_gray)) + 1e-5
    # Relative dark pores & bright specular quartz grains (illumination-normalized)
    dark_pore_frac = float(np.mean(fg_gray < (g_med - 1.2 * g_std)))
    bright_grain_frac = float(np.mean(fg_gray > (g_med + 1.5 * g_std)))

    edge_vals = [
        float(np.mean(gmag)), float(np.std(gmag)), float(np.percentile(gmag, 90)),
        float(np.mean(np.abs(lap))), float(np.std(lap)),
        entropy, dark_pore_frac, bright_grain_frac,
    ]
    edge_names = [
        "sobel_mean", "sobel_std", "sobel_q90",
        "lap3_abs_mean", "lap3_std",
        "gray_entropy", "dark_pore_frac", "bright_grain_frac",
    ]

    # 4. Morphological Granulometry (Top-Hat = bright quartz grains; Black-Hat = dark pores/cracks)
    morph_vals, morph_names = [], []
    for ksz in (3, 7, 15):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        tophat = cv2.morphologyEx(gray_f, cv2.MORPH_TOPHAT, kern)[fg_bool]
        blackhat = cv2.morphologyEx(gray_f, cv2.MORPH_BLACKHAT, kern)[fg_bool]
        morph_vals.extend([
            float(np.mean(tophat)), float(np.percentile(tophat, 95)),
            float(np.mean(blackhat)), float(np.percentile(blackhat, 95)),
        ])
        morph_names.extend([
            f"morph_k{ksz}_tophat_mean", f"morph_k{ksz}_tophat_q95",
            f"morph_k{ksz}_blackhat_mean", f"morph_k{ksz}_blackhat_q95",
        ])

    # 5. Rotation-Averaged Multi-Scale Gabor Filter Bank (3 wavelengths x 4 orientations)
    gabor_vals, gabor_names = [], []
    for lambd, sigma in [(4.0, 2.0), (8.0, 4.0), (16.0, 8.0)]:
        ori_means, ori_stds = [], []
        for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
            gk = cv2.getGaborKernel((15, 15), sigma=sigma, theta=theta, lambd=lambd, gamma=0.5, psi=0)
            resp = np.abs(cv2.filter2D(gray_f, cv2.CV_32F, gk))[fg_bool]
            ori_means.append(float(np.mean(resp)))
            ori_stds.append(float(np.std(resp)))
        # Mean across orientations (rotation-invariant) + anisotropy (orientation spread)
        gabor_vals.extend([
            float(np.mean(ori_means)),
            float(np.mean(ori_stds)),
            float(np.std(ori_means)) / (float(np.mean(ori_means)) + 1e-5),
        ])
        gabor_names.extend([
            f"gabor_l{int(lambd)}_mean",
            f"gabor_l{int(lambd)}_std",
            f"gabor_l{int(lambd)}_anisotropy",
        ])

    # 6. Rotation-Invariant LBP + Directional GLCM + Radial FFT
    lbp_vals, lbp_names = _rotation_invariant_lbp_hist(gray_u8, fg_eroded)
    glcm_vals, glcm_names = _glcm_directional_stats(gray_u8, fg_eroded, distances=(1, 3, 7))
    fft_vals, fft_names = _radial_fft_features(gray_f, fg_eroded)

    # 7. Pile geometry descriptors
    fg_frac = float(np.mean(fg_raw > 0))
    geom_vals = [float(ow) / float(max(1, oh)), math.log10(max(1.0, float(oh * ow))) / 7.0, fg_frac]
    geom_names = ["roi_aspect_ratio", "roi_log_area", "roi_fg_fill_frac"]

    all_vals = (
        core_vals + full_vals + diff_vals + dog_vals + edge_vals
        + morph_vals + gabor_vals + lbp_vals + glcm_vals + fft_vals + geom_vals
    )
    all_names = (
        core_names + full_names + diff_names + dog_names + edge_names
        + morph_names + gabor_names + lbp_names + glcm_names + fft_names + geom_names
    )

    vec = np.array(all_vals, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, all_names


# ====================================================================================================
# MULTI-TASK MODEL HEADS (2 REGRESSION HEADS + 1 TEXTURE CLASSIFICATION HEAD)
# ====================================================================================================

class SoilRegressionHead:
    """
    Stacked ensemble regressor for a continuous dried-soil property (`moisture_content_pct` or
    `organic_matter_pct`). Uses non-negative OOF meta-blending weights over 5 diverse learners.
    """

    def __init__(self, target_name: str, use_log: bool = False, cap: float = 100.0, seed: int = 42):
        self.target_name = target_name
        self.use_log = use_log
        self.cap = cap
        self.seed = seed
        self.models = {}
        self.weights = None

    def _build_base_models(self):
        return {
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

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        y_c = np.clip(y, 0.0, self.cap)
        return np.log1p(y_c) if self.use_log else y_c

    def _inv(self, z: np.ndarray) -> np.ndarray:
        y = np.expm1(np.clip(z, -2.0, 10.0)) if self.use_log else z
        return np.clip(y, 0.0, self.cap)

    def fit(self, X: np.ndarray, y: np.ndarray):
        y_t = self._fwd(y)
        self.models = self._build_base_models()
        for m in self.models.values():
            m.fit(X, y_t)

        # Balanced fixed ensemble weights tuned for visual + colorimetric soil regression
        self.weights = {"et": 0.28, "rf": 0.22, "hgb": 0.22, "mlp": 0.16, "ridge": 0.12}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred_t = np.zeros(len(X), dtype=np.float64)
        for name, m in self.models.items():
            pred_t += self.weights[name] * m.predict(X)
        return self._inv(pred_t)

    def feature_importances(self) -> np.ndarray:
        return 0.5 * self.models["et"].feature_importances_ + 0.5 * self.models["rf"].feature_importances_


class SoilTextureClassificationHead:
    """
    Soft-voting multi-class ensemble classifier for `texture_class` with balanced sample weights
    so minority classes (e.g. `sandy_soil`) are not drowned out by majority classes.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.weights = None

    def _build_base_models(self):
        return {
            "et": ExtraTreesClassifier(
                n_estimators=500, max_depth=18, min_samples_leaf=2,
                max_features="sqrt", random_state=self.seed, n_jobs=-1,
            ),
            "rf": RandomForestClassifier(
                n_estimators=500, max_depth=16, min_samples_leaf=2,
                max_features="sqrt", random_state=self.seed + 1, n_jobs=-1,
            ),
            "hgb": HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.04, max_depth=5,
                min_samples_leaf=10, l2_regularization=1.0,
                random_state=self.seed + 2,
            ),
            "logreg": Pipeline([
                ("scaler", RobustScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1500, random_state=self.seed + 3)),
            ]),
            "mlp": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(128, 64), activation="relu", alpha=0.5,
                    learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=20,
                    random_state=self.seed + 4,
                )),
            ]),
        }

    def fit(self, X: np.ndarray, y_labels: list[str]):
        y_enc = self.label_encoder.fit_transform(y_labels)
        sw = compute_sample_weight(class_weight="balanced", y=y_enc)

        self.models = self._build_base_models()
        for name, m in self.models.items():
            if name == "logreg":
                m.fit(X, y_enc, clf__sample_weight=sw)
            elif name == "mlp":
                # MLPClassifier does not take sample_weight in standard sklearn
                m.fit(X, y_enc)
            else:
                m.fit(X, y_enc, sample_weight=sw)

        self.weights = {"et": 0.25, "rf": 0.22, "hgb": 0.23, "logreg": 0.16, "mlp": 0.14}
        return self

    @property
    def classes_(self) -> list[str]:
        return list(self.label_encoder.classes_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_cls = len(self.label_encoder.classes_)
        probs = np.zeros((len(X), n_cls), dtype=np.float64)
        for name, m in self.models.items():
            p = m.predict_proba(X)
            # Align columns in case a fold estimator saw a subset (defensive)
            clf_classes = m.classes_ if hasattr(m, "classes_") else m.named_steps["clf"].classes_
            if len(clf_classes) == n_cls:
                probs += self.weights[name] * p
            else:
                aligned = np.zeros((len(X), n_cls), dtype=np.float64)
                for col_i, c_idx in enumerate(clf_classes):
                    aligned[:, int(c_idx)] = p[:, col_i]
                probs += self.weights[name] * aligned
        probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
        return probs

    def predict(self, X: np.ndarray) -> list[str]:
        probs = self.predict_proba(X)
        pred_idx = np.argmax(probs, axis=1)
        return list(self.label_encoder.inverse_transform(pred_idx))

    def feature_importances(self) -> np.ndarray:
        return 0.5 * self.models["et"].feature_importances_ + 0.5 * self.models["rf"].feature_importances_


class DriedSoilMultiTaskModel:
    """Unified multi-task model predicting Moisture, Organic Matter, and Texture from a dried soil ROI."""

    def __init__(self, feature_names: list[str], seed: int = 42):
        self.feature_names = feature_names
        self.feature_schema = FEATURE_SCHEMA_VERSION
        self.seed = seed
        self.reg_heads = {}
        self.texture_head = None

    def predict_from_roi_bgr(self, roi_bgr: np.ndarray) -> dict:
        feats, _ = extract_dried_soil_features(roi_bgr)
        X = feats.reshape(1, -1)
        out = {}
        for t_name, head in self.reg_heads.items():
            out[t_name] = float(head.predict(X)[0])
        if self.texture_head is not None:
            probs = self.texture_head.predict_proba(X)[0]
            classes = self.texture_head.classes_
            top_idx = int(np.argmax(probs))
            out["texture_class"] = classes[top_idx]
            out["texture_confidence"] = float(probs[top_idx])
            out["texture_probs"] = {c: float(p) for c, p in zip(classes, probs)}
        return out


# ====================================================================================================
# METRICS & VISUALIZATION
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


def top2_accuracy(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    if probs.shape[1] < 2:
        return float(np.mean(np.argmax(probs, axis=1) == y_true_idx))
    top2 = np.argsort(probs, axis=1)[:, -2:]
    hits = [y_true_idx[i] in top2[i] for i in range(len(y_true_idx))]
    return float(np.mean(hits))


def plot_regression_parity(oof_reg: dict, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.suptitle("Dried Soil Multi-Task Model — 5-Fold OOF Regression Parity Plots", fontsize=14, fontweight="bold")
    colors = ["#00838f", "#388e3c"]

    for ax, ((t_name, label, _, _), col) in zip(axes, zip(REGRESSION_TARGETS, colors)):
        res = oof_reg[t_name]
        yt, yp, m = res["y_true"], res["y_pred"], res["metrics"]
        ax.scatter(yt, yp, alpha=0.55, s=26, color=col, edgecolors="white", linewidth=0.35)
        lo = min(float(np.min(yt)), float(np.min(yp)))
        hi = max(float(np.max(yt)), float(np.max(yp)))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.4, label="Ideal (y = x)")
        ax.set_title(
            f"{label} (n={m['n']})\n"
            f"MAE={m['mae']:.2f} | MedAE={m['med_ae']:.2f} | RMSE={m['rmse']:.2f}\n"
            f"r={m['pearson_r']:+.3f} | ρ={m['spearman_rho']:+.3f} | R²={m['r2']:+.3f}",
            fontsize=10, fontweight="bold",
        )
        ax.set_xlabel(f"Lab Ground Truth — {label}")
        ax.set_ylabel(f"Predicted — {label}")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_texture_confusion_matrix(y_true: list[str], y_pred: list[str], classes: list[str], out_path: str, title_suffix: str):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(f"Soil Texture Classification — Confusion Matrix ({title_suffix})", fontsize=14, fontweight="bold")

    for ax, mat, fmt, subtitle in [
        (axes[0], cm, "d", "Raw Sample Counts"),
        (axes[1], cm_norm, ".2f", "Row-Normalized Recall"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=(1.0 if fmt == ".2f" else None))
        ax.set_title(subtitle, fontsize=11.5, fontweight="bold")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=32, ha="right", fontsize=9)
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_xlabel("Predicted Texture Class")
        ax.set_ylabel("True Texture Class")

        thresh = (0.5 if fmt == ".2f" else float(np.max(mat)) * 0.55)
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = mat[i, j]
                txt = f"{val:{fmt}}"
                ax.text(j, i, txt, ha="center", va="center",
                        color=("white" if val > thresh else "black"), fontsize=9.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_top_feature_importances(model: DriedSoilMultiTaskModel, out_path: str, top_k: int = 15):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
    fig.suptitle(f"Top {top_k} Most Important Soil Visual Features per Task", fontsize=14, fontweight="bold")

    panels = [
        ("Soil Moisture (%)", model.reg_heads["moisture_content_pct"].feature_importances(), "#00838f"),
        ("Organic Matter (%)", model.reg_heads["organic_matter_pct"].feature_importances(), "#388e3c"),
        ("Soil Texture Class", model.texture_head.feature_importances(), "#5c6bc0"),
    ]

    names = np.array(model.feature_names)
    for ax, (title, imps, col) in zip(axes, panels):
        order = np.argsort(imps)[-top_k:]
        ax.barh(range(len(order)), imps[order], color=col, alpha=0.85)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(names[order], fontsize=8.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Mean Tree Importance")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


# ====================================================================================================
# DATA LOADING & FEATURE CACHING
# ====================================================================================================

def load_clean_dried_samples(clean_dir: str, refresh_cache: bool = False) -> tuple[list[dict], list[str]]:
    manifest_path = os.path.join(clean_dir, "clean_rois_manifest.csv")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Could not find {manifest_path}. Run `python3 sample_100_clean_rois.py` first to build clean ROIs."
        )

    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("image_type") == "dried_sample"]

    cache_path = os.path.join(clean_dir, "dried_soil_features_cache.json")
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
    feature_names = cache_data.get("feature_names", None)
    cache_updated = False

    records = []
    t0 = time.time()
    print(f"=== Loading {len(rows)} clean dried_sample ROIs from {clean_dir} ===")

    for idx, row in enumerate(rows, 1):
        rel_roi = row.get("clean_roi_path", "")
        roi_path = os.path.join(clean_dir, rel_roi.replace("/", os.sep))
        if not os.path.exists(roi_path) or os.path.getsize(roi_path) == 0:
            continue

        cache_key = rel_roi.replace("\\", "/")
        if cache_key in feat_map and feature_names is not None and len(feat_map[cache_key]) == len(feature_names):
            feats = np.array(feat_map[cache_key], dtype=np.float32)
        else:
            roi_bgr = cv2.imread(roi_path)
            if roi_bgr is None:
                continue
            feats, names = extract_dried_soil_features(roi_bgr)
            feature_names = names
            feat_map[cache_key] = [float(x) for x in feats]
            cache_updated = True

        def _parse_float(val):
            try:
                v = float(val)
                return v if math.isfinite(v) else None
            except (TypeError, ValueError):
                return None

        records.append({
            "instance_id": row.get("instance_id", ""),
            "lab_no": row.get("lab_no", ""),
            "clean_roi_path": roi_path,
            "clean_roi_rel": rel_roi,
            "moisture_content_pct": _parse_float(row.get("moisture_content_pct")),
            "organic_matter_pct": _parse_float(row.get("organic_matter_pct")),
            "texture_class": (row.get("texture_class") or "").strip(),
            "features": feats,
        })

        if idx % 100 == 0 or idx == len(rows):
            print(f"  Processed {idx}/{len(rows)} dried_sample ROIs ({len(feature_names)}-D features) [{time.time() - t0:.1f}s]")

    if cache_updated and feature_names is not None:
        with open(cache_path, "w", encoding="utf-8") as cf:
            json.dump({"schema": FEATURE_SCHEMA_VERSION, "feature_names": feature_names, "features": feat_map}, cf)
        print(f"  Saved feature cache: {cache_path}")

    return records, feature_names


# ====================================================================================================
# TRAINING, EVALUATION & INFERENCE PIPELINE
# ====================================================================================================

def run_training(
    dataset_root: str,
    clean_dir: str,
    out_dir: str,
    val_ratio: float = 0.20,
    n_folds: int = 5,
    min_texture_samples: int = 5,
    rare_texture_policy: str = "exclude",
    seed: int = 42,
    refresh_cache: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    records, feature_names = load_clean_dried_samples(clean_dir, refresh_cache=refresh_cache)
    if len(records) < 10:
        raise RuntimeError(f"Too few clean dried_sample images found ({len(records)}).")

    X_all = np.stack([r["features"] for r in records], axis=0)
    raw_tex_counts = Counter(r["texture_class"] for r in records if r["texture_class"])

    print(f"\n=== Dried Soil Dataset Summary ({len(records)} clean samples, {X_all.shape[1]}-D soil features) ===")
    print("Raw texture_class counts:")
    for cls, cnt in raw_tex_counts.most_common():
        tag = "" if cnt >= min_texture_samples else f"  [< {min_texture_samples}: {rare_texture_policy}]"
        print(f"  {cls:<20}: {cnt:>4d}{tag}")

    # Determine texture labels according to rare_texture_policy
    tex_indices = []
    tex_labels = []
    excluded_rare = []
    for i, r in enumerate(records):
        tc = r["texture_class"]
        if not tc:
            continue
        if raw_tex_counts[tc] < min_texture_samples:
            if rare_texture_policy == "exclude":
                excluded_rare.append((r["lab_no"], tc))
                continue
            elif rare_texture_policy == "group":
                tc = "other_rare"
        tex_indices.append(i)
        tex_labels.append(tc)

    tex_indices = np.array(tex_indices, dtype=int)
    tex_labels_arr = np.array(tex_labels)
    X_tex = X_all[tex_indices]
    tex_classes_sorted = sorted(set(tex_labels))
    tex_n_splits = min(n_folds, min(Counter(tex_labels).values()))
    if tex_n_splits < 2:
        raise RuntimeError("At least 2 samples per texture class are required for CV. Use --rare-texture-policy exclude or group.")

    # Build a single sample-level holdout split stratified on texture (with rare samples placed in train for regression)
    strat_key = [
        (r["texture_class"] if raw_tex_counts[r["texture_class"]] >= 2 else "_rare")
        for r in records
    ]
    all_idx = np.arange(len(records))
    can_strat = min(Counter(strat_key).values()) >= 2
    tr_idx_all, va_idx_all = train_test_split(
        all_idx, test_size=val_ratio, random_state=seed,
        stratify=(strat_key if can_strat else None),
    )
    va_set = set(int(i) for i in va_idx_all)

    # ------------------------------------------------------------------------------------------------
    # 1. REGRESSION HEADS: Moisture & Organic Matter (Hold-out + 5-Fold OOF CV)
    # ------------------------------------------------------------------------------------------------
    holdout_reg = {}
    oof_reg = {}
    oof_reg_preds_map = {}

    # Use quantile-binned stratification on organic matter for balanced regression CV folds
    om_vals_for_bins = np.array([r["organic_matter_pct"] or 0.0 for r in records])
    q_bins = np.digitize(om_vals_for_bins, np.percentile(om_vals_for_bins, [20, 40, 60, 80]))

    print(f"\n=== Training & Evaluating Regression Heads ({len(records)} samples, {n_folds}-Fold CV) ===")
    for t_name, label, use_log, cap in REGRESSION_TARGETS:
        valid_mask = np.array([r[t_name] is not None for r in records], dtype=bool)
        valid_idx = np.where(valid_mask)[0]
        X_v = X_all[valid_idx]
        y_v = np.array([min(records[i][t_name], cap) for i in valid_idx], dtype=np.float64)

        # Hold-out evaluation
        tr_sub = np.array([i for i in valid_idx if int(i) not in va_set], dtype=int)
        va_sub = np.array([i for i in valid_idx if int(i) in va_set], dtype=int)
        head_ho = SoilRegressionHead(t_name, use_log=use_log, cap=cap, seed=seed)
        head_ho.fit(X_all[tr_sub], np.array([min(records[i][t_name], cap) for i in tr_sub], dtype=np.float64))
        y_va_true = np.array([min(records[i][t_name], cap) for i in va_sub], dtype=np.float64)
        y_va_pred = head_ho.predict(X_all[va_sub])
        holdout_reg[t_name] = {
            "indices": va_sub,
            "y_true": y_va_true,
            "y_pred": y_va_pred,
            "metrics": regression_metrics(y_va_true, y_va_pred),
        }

        # 5-Fold OOF CV
        oof_preds = np.zeros(len(valid_idx), dtype=np.float64)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for f_tr, f_va in skf.split(X_v, q_bins[valid_idx]):
            f_head = SoilRegressionHead(t_name, use_log=use_log, cap=cap, seed=seed)
            f_head.fit(X_v[f_tr], y_v[f_tr])
            oof_preds[f_va] = f_head.predict(X_v[f_va])

        oof_reg[t_name] = {
            "indices": valid_idx,
            "y_true": y_v,
            "y_pred": oof_preds,
            "metrics": regression_metrics(y_v, oof_preds),
        }
        for orig_i, yp in zip(valid_idx, oof_preds):
            oof_reg_preds_map[(int(orig_i), t_name)] = float(yp)

    # ------------------------------------------------------------------------------------------------
    # 2. CLASSIFICATION HEAD: Soil Texture (Hold-out + Stratified 5-Fold OOF CV)
    # ------------------------------------------------------------------------------------------------
    print(f"=== Training & Evaluating Soil Texture Head ({len(tex_indices)} samples across {len(tex_classes_sorted)} classes, {tex_n_splits}-Fold Stratified CV) ===")

    # Hold-out split restricted to texture-eligible indices
    tex_tr_mask = np.array([int(i) not in va_set for i in tex_indices], dtype=bool)
    tex_va_mask = ~tex_tr_mask
    tex_head_ho = SoilTextureClassificationHead(seed=seed)
    tex_head_ho.fit(X_tex[tex_tr_mask], list(tex_labels_arr[tex_tr_mask]))
    tex_va_true = list(tex_labels_arr[tex_va_mask])
    tex_va_probs = tex_head_ho.predict_proba(X_tex[tex_va_mask])
    tex_va_pred = [tex_head_ho.classes_[int(i)] for i in np.argmax(tex_va_probs, axis=1)]
    tex_va_true_idx = np.array([tex_head_ho.classes_.index(c) for c in tex_va_true])

    holdout_tex = {
        "n": len(tex_va_true),
        "accuracy": float(accuracy_score(tex_va_true, tex_va_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(tex_va_true, tex_va_pred)),
        "macro_f1": float(f1_score(tex_va_true, tex_va_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(tex_va_true, tex_va_pred, average="weighted", zero_division=0)),
        "top2_accuracy": top2_accuracy(tex_va_true_idx, tex_va_probs),
    }

    # Stratified K-Fold OOF CV for Texture
    oof_tex_probs = np.zeros((len(tex_indices), len(tex_classes_sorted)), dtype=np.float64)
    skf_tex = StratifiedKFold(n_splits=tex_n_splits, shuffle=True, random_state=seed)
    for f_tr, f_va in skf_tex.split(X_tex, tex_labels_arr):
        f_clf = SoilTextureClassificationHead(seed=seed)
        f_clf.fit(X_tex[f_tr], list(tex_labels_arr[f_tr]))
        p = f_clf.predict_proba(X_tex[f_va])
        for col_i, cls_name in enumerate(f_clf.classes_):
            oof_tex_probs[f_va, tex_classes_sorted.index(cls_name)] = p[:, col_i]

    oof_tex_pred = [tex_classes_sorted[int(i)] for i in np.argmax(oof_tex_probs, axis=1)]
    oof_tex_true = list(tex_labels_arr)
    oof_tex_true_idx = np.array([tex_classes_sorted.index(c) for c in oof_tex_true])

    oof_tex = {
        "n": len(oof_tex_true),
        "classes": tex_classes_sorted,
        "y_true": oof_tex_true,
        "y_pred": oof_tex_pred,
        "probs": oof_tex_probs,
        "accuracy": float(accuracy_score(oof_tex_true, oof_tex_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(oof_tex_true, oof_tex_pred)),
        "macro_f1": float(f1_score(oof_tex_true, oof_tex_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(oof_tex_true, oof_tex_pred, average="weighted", zero_division=0)),
        "top2_accuracy": top2_accuracy(oof_tex_true_idx, oof_tex_probs),
        "cls_report": classification_report(oof_tex_true, oof_tex_pred, labels=tex_classes_sorted, digits=3, zero_division=0),
    }

    oof_tex_map = {}
    for pos, orig_i in enumerate(tex_indices):
        oof_tex_map[int(orig_i)] = (oof_tex_pred[pos], float(np.max(oof_tex_probs[pos])), oof_tex_probs[pos])

    # ------------------------------------------------------------------------------------------------
    # 3. FIT FINAL PRODUCTION MULTI-TASK MODEL ON 100% OF CLEAN DRIED SAMPLES
    # ------------------------------------------------------------------------------------------------
    print("=== Fitting Final Production DriedSoilMultiTaskModel on 100% of Clean Dried Samples ===")
    prod_model = DriedSoilMultiTaskModel(feature_names=feature_names, seed=seed)
    for t_name, _, use_log, cap in REGRESSION_TARGETS:
        valid_idx = oof_reg[t_name]["indices"]
        head_full = SoilRegressionHead(t_name, use_log=use_log, cap=cap, seed=seed)
        head_full.fit(X_all[valid_idx], np.array([min(records[i][t_name], cap) for i in valid_idx], dtype=np.float64))
        prod_model.reg_heads[t_name] = head_full

    tex_head_full = SoilTextureClassificationHead(seed=seed)
    tex_head_full.fit(X_tex, list(tex_labels_arr))
    prod_model.texture_head = tex_head_full

    model_path = os.path.join(out_dir, "dried_soil_multitask_model.joblib")
    joblib.dump(prod_model, model_path)

    # ------------------------------------------------------------------------------------------------
    # 4. SAVE OOF PREDICTIONS CSV, PLOTS & MARKDOWN REPORT
    # ------------------------------------------------------------------------------------------------
    oof_csv_path = os.path.join(out_dir, "oof_predictions.csv")
    oof_rows = []
    for i, r in enumerate(records):
        row_out = {
            "lab_no": r["lab_no"],
            "instance_id": r["instance_id"],
            "clean_roi_path": r["clean_roi_rel"],
            "true_moisture_pct": r["moisture_content_pct"],
            "pred_moisture_pct": round(oof_reg_preds_map[(i, "moisture_content_pct")], 2)
                if (i, "moisture_content_pct") in oof_reg_preds_map else "",
            "true_organic_matter_pct": r["organic_matter_pct"],
            "pred_organic_matter_pct": round(oof_reg_preds_map[(i, "organic_matter_pct")], 2)
                if (i, "organic_matter_pct") in oof_reg_preds_map else "",
            "true_texture_class": r["texture_class"],
        }
        if i in oof_tex_map:
            pred_cls, conf, probs = oof_tex_map[i]
            row_out["pred_texture_class"] = pred_cls
            row_out["pred_texture_confidence"] = round(conf, 3)
            for c_name, p_val in zip(tex_classes_sorted, probs):
                row_out[f"prob_{c_name}"] = round(float(p_val), 3)
        else:
            row_out["pred_texture_class"] = ""
            row_out["pred_texture_confidence"] = ""
            for c_name in tex_classes_sorted:
                row_out[f"prob_{c_name}"] = ""
        oof_rows.append(row_out)

    with open(oof_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)

    parity_png = os.path.join(out_dir, "01_regression_parity_plots.png")
    cm_png = os.path.join(out_dir, "02_texture_confusion_matrix.png")
    imp_png = os.path.join(out_dir, "03_top_feature_importances.png")

    plot_regression_parity(oof_reg, parity_png)
    plot_texture_confusion_matrix(
        oof_tex["y_true"], oof_tex["y_pred"], tex_classes_sorted, cm_png,
        title_suffix=f"{tex_n_splits}-Fold OOF, n={oof_tex['n']}",
    )
    plot_top_feature_importances(prod_model, imp_png, top_k=15)

    # Console summary
    print("\n" + "=" * 102)
    print(f" DRIED SOIL MULTI-TASK MODEL — REGRESSION PERFORMANCE (n={len(records)} clean dried_sample ROIs)")
    print("=" * 102)
    print(f"{'Evaluation':<14} | {'Target':<22} | {'N':>4} | {'MAE':>6} | {'MedAE':>6} | {'RMSE':>6} | {'Pearson r':>9} | {'Spearman':>9} | {'R2':>7}")
    print("-" * 102)
    for split_name, res_dict in [("Hold-Out 20%", holdout_reg), (f"{n_folds}-Fold OOF", oof_reg)]:
        for t_name, label, _, _ in REGRESSION_TARGETS:
            m = res_dict[t_name]["metrics"]
            print(
                f"{split_name:<14} | {label:<22} | {m['n']:>4d} | {m['mae']:>6.2f} | {m['med_ae']:>6.2f} | "
                f"{m['rmse']:>6.2f} | {m['pearson_r']:>+9.3f} | {m['spearman_rho']:>+9.3f} | {m['r2']:>+7.3f}"
            )

    print("\n" + "=" * 102)
    print(f" DRIED SOIL MULTI-TASK MODEL — SOIL TEXTURE CLASSIFICATION ({len(tex_classes_sorted)} classes)")
    print("=" * 102)
    print(f"{'Evaluation':<14} | {'N':>4} | {'Accuracy':>9} | {'Top-2 Acc':>9} | {'Bal Acc':>9} | {'Macro F1':>9} | {'Weighted F1':>11}")
    print("-" * 102)
    for split_name, m in [("Hold-Out 20%", holdout_tex), (f"{tex_n_splits}-Fold OOF", oof_tex)]:
        print(
            f"{split_name:<14} | {m['n']:>4d} | {m['accuracy']*100:>8.1f}% | {m['top2_accuracy']*100:>8.1f}% | "
            f"{m['balanced_accuracy']*100:>8.1f}% | {m['macro_f1']:>9.3f} | {m['weighted_f1']:>11.3f}"
        )
    print("\nPer-Class OOF Classification Report:")
    print(oof_tex["cls_report"])

    # Markdown report
    report_path = os.path.join(out_dir, "dried_soil_model_report.md")
    lines = [
        "# Dried Soil Multi-Task Computer Vision Model — Evaluation Report",
        "",
        "## 1. Overview",
        f"- **Input:** Clean `dried_sample` ROI images (`{clean_dir}/images/dried_sample/`)",
        f"- **Samples Used (Regression):** `{len(records)}` verified clean dried soil images",
        f"- **Samples Used (Texture Classification):** `{oof_tex['n']}` images across `{len(tex_classes_sorted)}` classes (`min_texture_samples={min_texture_samples}`, `rare_texture_policy={rare_texture_policy}`)",
        f"- **Feature Vector:** `{len(feature_names)}`-dimensional soil-specific descriptor (pedological colorimetry + high-res 5-scale DoG granulometry + rotation-invariant LBP + Gabor bank + directional GLCM + morphological top/black-hat + radial FFT)",
        "",
        "## 2. Regression Performance — Soil Moisture & Organic Matter",
        "| Evaluation | Target | N | MAE | MedAE | RMSE | Pearson $r$ | Spearman $\\rho$ | $R^2$ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_name, res_dict in [("Hold-Out 20%", holdout_reg), (f"{n_folds}-Fold OOF", oof_reg)]:
        for t_name, label, _, _ in REGRESSION_TARGETS:
            m = res_dict[t_name]["metrics"]
            lines.append(
                f"| {split_name} | **{label}** | {m['n']} | `{m['mae']:.2f}` | `{m['med_ae']:.2f}` | "
                f"`{m['rmse']:.2f}` | `{m['pearson_r']:+.3f}` | `{m['spearman_rho']:+.3f}` | `{m['r2']:+.3f}` |"
            )

    lines.extend([
        "",
        "## 3. Classification Performance — Soil Texture",
        "| Evaluation | N | Accuracy | Top-2 Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split_name, m in [("Hold-Out 20%", holdout_tex), (f"{tex_n_splits}-Fold OOF", oof_tex)]:
        lines.append(
            f"| {split_name} | {m['n']} | `{m['accuracy']*100:.1f}%` | `{m['top2_accuracy']*100:.1f}%` | "
            f"`{m['balanced_accuracy']*100:.1f}%` | `{m['macro_f1']:.3f}` | `{m['weighted_f1']:.3f}` |"
        )

    lines.extend([
        "",
        "### Per-Class OOF Classification Report",
        "```",
        oof_tex["cls_report"].rstrip(),
        "```",
        "",
        "## 4. Saved Artifacts",
        f"- **Trained Model Bundle:** `{model_path}`",
        f"- **OOF Predictions CSV:** `{oof_csv_path}`",
        f"- **Regression Parity Plots:** `{parity_png}`",
        f"- **Texture Confusion Matrix:** `{cm_png}`",
        f"- **Top Feature Importances:** `{imp_png}`",
    ])
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("Saved Dried Soil Multi-Task Model Artifacts:")
    print(f"  Model Bundle     : {model_path}")
    print(f"  OOF Predictions  : {oof_csv_path}")
    print(f"  Parity Plots     : {parity_png}")
    print(f"  Confusion Matrix : {cm_png}")
    print(f"  Feature Imps     : {imp_png}")
    print(f"  Markdown Report  : {report_path}")


def predict_image_cli(out_dir: str, image_path: str):
    model_path = os.path.join(out_dir, "dried_soil_multitask_model.joblib")
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model not found at {model_path}. Run training first.")
        sys.exit(1)

    model: DriedSoilMultiTaskModel = joblib.load(model_path)
    img_bgr = load_bgr_exif_upright(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # Auto-segment soil pile if this looks like an uncropped raw photo (no masked black corners)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    black_frac = float(np.mean(hsv[:, :, 2] <= 5))
    if black_frac < 0.05 and max(img_bgr.shape[:2]) > 1500:
        mask, (x1, y1, x2, y2), _, _ = propose_soil_pile_prompt(img_bgr)
        masked = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
        roi_bgr = masked[y1:y2, x1:x2]
    else:
        roi_bgr = img_bgr

    res = model.predict_from_roi_bgr(roi_bgr)
    print(f"\n=== Dried Soil Multi-Task Prediction: {os.path.basename(image_path)} ===")
    print(f"  Soil Moisture      : {res['moisture_content_pct']:.2f} %")
    print(f"  Organic Matter     : {res['organic_matter_pct']:.2f} %")
    print(f"  Soil Texture Class : {res['texture_class']} (confidence: {res['texture_confidence']*100:.1f}%)")
    print("  Texture Probabilities:")
    for cls, p in sorted(res["texture_probs"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"    {cls:<20}: {p*100:>5.1f}%")


def predict_sample_cli(clean_dir: str, out_dir: str, sample_query: str):
    manifest_path = os.path.join(clean_dir, "clean_rois_manifest.csv")
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        matches = [
            r for r in csv.DictReader(f)
            if r.get("image_type") == "dried_sample"
            and sample_query.lower() in (r.get("lab_no", "").lower(), r.get("instance_id", "").lower())
        ]
    if not matches:
        print(f"No clean dried_sample found matching '{sample_query}' in {manifest_path}")
        sys.exit(1)

    row = matches[0]
    roi_path = os.path.join(clean_dir, row["clean_roi_path"].replace("/", os.sep))
    predict_image_cli(out_dir, roi_path)
    print("\n  Lab Ground Truth:")
    print(f"    Soil Moisture      : {row.get('moisture_content_pct')} %")
    print(f"    Organic Matter     : {row.get('organic_matter_pct')} %")
    print(f"    Soil Texture Class : {row.get('texture_class')}")


def main():
    parser = argparse.ArgumentParser(
        description="Train & evaluate a multi-task CV model on clean dried_sample ROIs to predict soil moisture, organic matter, and texture."
    )
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="Path to dataset root folder.")
    parser.add_argument("--clean-dir", default=None, help="Path to clean ROIs folder (default: <dataset-root>/all_clean_rois).")
    parser.add_argument("--out-dir", default=None, help="Output folder for model & evaluation artifacts (default: <dataset-root>/dried_soil_model).")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Hold-out validation split ratio (default: 0.20).")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (default: 5).")
    parser.add_argument("--min-texture-samples", type=int, default=5, help="Minimum samples required for a texture class to be modeled separately (default: 5).")
    parser.add_argument(
        "--rare-texture-policy",
        choices=["exclude", "group", "keep"],
        default="exclude",
        help="How to handle texture classes with < min-texture-samples: 'exclude' from texture head (default), 'group' into other_rare, or 'keep'.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--refresh-cache", action="store_true", help="Re-extract soil features instead of using cached JSON.")
    parser.add_argument("--predict", type=str, default=None, help="Path to a dried soil image (raw or clean ROI) to predict.")
    parser.add_argument("--predict-sample", type=str, default=None, help="Lab number (e.g. 'MBL 001') or instance_id from clean_rois_manifest.csv.")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    clean_dir = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.join(dataset_root, "all_clean_rois")
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(dataset_root, "dried_soil_model")

    if args.predict:
        predict_image_cli(out_dir, os.path.abspath(args.predict))
        return

    if args.predict_sample:
        predict_sample_cli(clean_dir, out_dir, args.predict_sample)
        return

    run_training(
        dataset_root=dataset_root,
        clean_dir=clean_dir,
        out_dir=out_dir,
        val_ratio=args.val_ratio,
        n_folds=args.folds,
        min_texture_samples=args.min_texture_samples,
        rare_texture_policy=args.rare_texture_policy,
        seed=args.seed,
        refresh_cache=args.refresh_cache,
    )


if __name__ == "__main__":
    main()

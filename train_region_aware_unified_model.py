#!/usr/bin/env python3
"""
Leave-One-Region-Out (LORO) Generalization & Region-Aware Unified Soil Health Model
(`train_region_aware_unified_model.py`)

====================================================================================================
 WHAT THIS SCRIPT DOES
====================================================================================================
Implements both regional next steps on top of the Unified 2-Level Soil Health Model:

1. **Leave-One-Region-Out (LORO) Validation (Unseen District Generalization):**
   - Evaluates all 18 major districts (`n >= 10`, 457/463 complete 4-photo samples) by holding out
     an ENTIRE district at a time from BOTH Level-1 specialists and Level-2 fusion heads.
   - Measures true out-of-district generalization (zero same-district / same-day batch leakage)
     and directly contrasts it with random 5-fold CV for every target.

2. **Region-Aware Unified Model (Known-District Deployment):**
   - Incorporates `region` (parsed from `lab_no`, normalizing `AMU` -> `AMURU`, `lG` -> `IG`,
     `Mdb` -> `MBD`) as an optional metadata input via strictly out-of-fold:
       a) Empirical-Bayes smoothed regional target priors (shrunk toward global mean with m=5),
       b) Region one-hot indicators for major districts, and
       c) Empirical-Bayes regional residual calibration to remove systematic district biases
          (e.g., acidic BUS/MT pH over-prediction, alkaline BG pH under-prediction, high-fertility
          BUL/RUB/LW P & K under-prediction, dry KSD moisture over-prediction).
   - Also upgrades the simplex meta-blender to FISTA (Nesterov-accelerated projected gradient) so
     Level-1 specialists (like Phosphorus-P) converge cleanly without under-weighting.

3. **Single Production Bundle with Graceful Unknown-Region Fallback:**
   - Saves `<dataset_root>/region_aware_unified_model/region_aware_soil_model.joblib`:
       * If `--region <CODE>` is a known district -> uses Region-Aware Level-2 fusion + calibration.
       * If `--region` is omitted or is a brand-new unseen district -> seamlessly falls back to the
         Region-Agnostic 4-Photo Unified heads.

====================================================================================================
 HOW TO RUN IT
====================================================================================================
1. Run LORO validation, Random 5-Fold baseline, and Region-Aware 5-Fold benchmark + save bundle:
       python3 train_region_aware_unified_model.py

2. Predict on a known district sample:
       python3 train_region_aware_unified_model.py --predict-sample "BUS 32"
       python3 train_region_aware_unified_model.py --predict-sample "BUS 32" --ignore-region
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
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
    f1_score,
)
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from evaluate_model_by_region import extract_region
from train_dried_soil_model import (
    extract_dried_soil_features,
    load_clean_dried_samples,
    top2_accuracy,
)
from train_npk_ph_ec_model import (
    encode_npk_tabular_features,
    extract_reagent_tube_features,
    load_clean_npk_tubes,
)
from train_unified_soil_health_model import (
    ALL_IMAGE_TYPES,
    CONTINUOUS_TARGETS,
    NON_NPK_CONTINUOUS,
    PerModalityVisualCompressor,
    _build_meta_vector,
    _load_auto_crop,
    classify_confidence_tier,
    regression_metrics,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")


# ====================================================================================================
# FAST CONVERGENT FISTA SIMPLEX SOLVER & EMPIRICAL-BAYES REGION ENCODER
# ====================================================================================================

def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_simplex_weights_fista(pred_matrix: np.ndarray, y_true: np.ndarray, n_steps: int = 800) -> np.ndarray:
    """
    Nesterov-accelerated projected gradient descent (FISTA) on the probability simplex.
    Converges rapidly even when a single specialist branch dominates (e.g., Phosphorus-P).
    """
    n, k = pred_matrix.shape
    gram = (pred_matrix.T @ pred_matrix) / max(1, n)
    rhs = (pred_matrix.T @ y_true) / max(1, n)
    # Exact spectral norm via symmetric eigenvalues
    eigvals = np.linalg.eigvalsh(gram)
    lip = float(max(eigvals[-1], 1e-6))
    step = 1.0 / lip

    w = np.full(k, 1.0 / k, dtype=np.float64)
    z = w.copy()
    t = 1.0

    for _ in range(n_steps):
        grad = gram @ z - rhs
        w_next = _project_simplex(z - step * grad)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        z = w_next + ((t - 1.0) / t_next) * (w_next - w)
        if np.max(np.abs(w_next - w)) < 1e-7:
            w = w_next
            break
        w = w_next
        t = t_next

    return w


class EmpiricalBayesRegionEncoder:
    """
    Leakage-free regional feature encoder fitted strictly on training samples inside each fold:
      1. Empirical-Bayes smoothed target means per region (in target space + log1p space):
           prior_reg = (n_reg * mean_reg + m * mean_global) / (n_reg + m)
         Unseen or rare regions automatically shrink smoothly to `mean_global`.
      2. One-hot indicators for known major districts (`major_regions`).
    """

    def __init__(self, major_regions: list[str], smoothing_m: float = 5.0):
        self.major_regions = list(major_regions)
        self.smoothing_m = float(smoothing_m)
        self.global_means = {}
        self.region_priors = {}  # target_col -> {region: smoothed_mean}

    def fit(self, regions: list[str], y_dict: dict[str, np.ndarray]):
        self.global_means = {}
        self.region_priors = {}
        reg_arr = np.asarray(regions)

        for t_col, y_vals in y_dict.items():
            g_mean = float(np.mean(y_vals))
            self.global_means[t_col] = g_mean
            priors = {}
            for reg in set(regions):
                mask = reg_arr == reg
                n_r = int(np.sum(mask))
                if n_r > 0:
                    r_mean = float(np.mean(y_vals[mask]))
                    priors[reg] = (n_r * r_mean + self.smoothing_m * g_mean) / (n_r + self.smoothing_m)
            self.region_priors[t_col] = priors
        return self

    def transform(self, regions: list[str], target_cols: list[str]) -> np.ndarray:
        n = len(regions)
        n_priors = len(target_cols)
        n_oh = len(self.major_regions)
        reg_to_oh = {r: i for i, r in enumerate(self.major_regions)}
        out = np.zeros((n, n_priors + n_oh), dtype=np.float32)

        for i, reg in enumerate(regions):
            for j, t_col in enumerate(target_cols):
                out[i, j] = self.region_priors[t_col].get(reg, self.global_means[t_col])
            if reg in reg_to_oh:
                out[i, n_priors + reg_to_oh[reg]] = 1.0
        return out


# ====================================================================================================
# FAST SPECIALIST & LEVEL-2 FUSION HEADS (SUPPORTS OPTIONAL REGION FEATURES + RESIDUAL CALIBRATION)
# ====================================================================================================

class FastSpecialistRegressor:
    """Fast, accurate 5-learner specialist regressor for Level 1."""

    def __init__(self, use_log: bool = False, lo: float = 0.0, hi: float = 450.0,
                 n_trees: int = 220, seed: int = 42):
        self.use_log = use_log
        self.lo = lo
        self.hi = hi
        self.n_trees = n_trees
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
                n_estimators=self.n_trees, max_depth=16, min_samples_leaf=2,
                max_features=0.6, random_state=self.seed, n_jobs=-1,
            ),
            "rf": RandomForestRegressor(
                n_estimators=self.n_trees, max_depth=14, min_samples_leaf=2,
                max_features=0.5, random_state=self.seed + 1, n_jobs=-1,
            ),
            "hgb": HistGradientBoostingRegressor(
                max_iter=180, learning_rate=0.04, max_depth=5,
                min_samples_leaf=10, l2_regularization=1.0,
                random_state=self.seed + 2,
            ),
            "mlp": Pipeline([
                ("sc", StandardScaler()),
                ("mlp", MLPRegressor(
                    hidden_layer_sizes=(128, 64), activation="relu", alpha=0.5,
                    learning_rate_init=1e-3, max_iter=400, early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=15,
                    random_state=self.seed + 3,
                )),
            ]),
            "ridge": Pipeline([
                ("sc", RobustScaler()),
                ("rg", RidgeCV(alphas=np.logspace(-1, 4, 25))),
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


class FastSpecialistTextureClassifier:
    """Fast balanced-weight multi-class ensemble classifier for Level-1 texture."""

    def __init__(self, classes: list[str], n_trees: int = 240, seed: int = 42):
        self.classes = list(classes)
        self.n_trees = n_trees
        self.seed = seed
        self.le = LabelEncoder().fit(self.classes)
        self.models = {}
        self.weights = {"et": 0.30, "rf": 0.25, "hgb": 0.25, "logreg": 0.20}

    def fit(self, X: np.ndarray, y_labels: list[str]):
        y_enc = self.le.transform(y_labels)
        sw = compute_sample_weight("balanced", y_enc)
        self.models = {
            "et": ExtraTreesClassifier(n_estimators=self.n_trees, max_depth=16, min_samples_leaf=2, max_features="sqrt", random_state=self.seed, n_jobs=-1),
            "rf": RandomForestClassifier(n_estimators=self.n_trees, max_depth=14, min_samples_leaf=2, max_features="sqrt", random_state=self.seed + 1, n_jobs=-1),
            "hgb": HistGradientBoostingClassifier(max_iter=180, learning_rate=0.04, max_depth=5, min_samples_leaf=10, l2_regularization=1.0, random_state=self.seed + 2),
            "logreg": Pipeline([("sc", RobustScaler()), ("clf", LogisticRegression(C=0.4, max_iter=1200, random_state=self.seed + 3))]),
        }
        for name, m in self.models.items():
            if name == "logreg":
                m.fit(X, y_enc, clf__sample_weight=sw)
            else:
                m.fit(X, y_enc, sample_weight=sw)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_cls = len(self.classes)
        probs = np.zeros((len(X), n_cls), dtype=np.float64)
        for name, m in self.models.items():
            p = m.predict_proba(X)
            cls_ids = m.named_steps["clf"].classes_ if name == "logreg" else m.classes_
            aligned = np.zeros((len(X), n_cls), dtype=np.float64)
            for ci, cid in enumerate(cls_ids):
                aligned[:, int(cid)] = p[:, ci]
            probs += self.weights[name] * aligned
        probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
        return probs


class RegionAwareLevel2Head:
    """
    Level-2 Unified Fusion Head using FISTA simplex blending across:
      - Level-1 Specialist Anchor (when available)
      - Cross-Task Meta Branch (Level-1 predictions + optional Lab NPK + optional Region priors)
      - 4-Photo Visual Branch (per-modality PCA across all 4 clean ROIs)
      - Joint Unified Branch (`[4-Photo PCA || Cross-Task Meta || Region Encoding]`)
    When `use_region=True`, also learns Empirical-Bayes shrunk regional residual calibration
    strictly from inner-CV out-of-fold residuals (zero leakage, graceful 0-offset for unseen districts).
    """

    def __init__(
        self, target_name: str, use_log: bool = False, lo: float = 0.0, hi: float = 500.0,
        has_specialist: bool = False, use_region: bool = False,
        pca_per_img: int = 12, n_trees: int = 200, seed: int = 42,
    ):
        self.target_name = target_name
        self.use_log = use_log
        self.lo = lo
        self.hi = hi
        self.has_specialist = has_specialist
        self.use_region = use_region
        self.pca_per_img = pca_per_img
        self.n_trees = n_trees
        self.seed = seed

        self.vis_comp = None
        self.branches = {}
        self.weights = {}
        self.region_offsets = {}  # region -> shrunk bias correction in transformed space

    def _fwd(self, y: np.ndarray) -> np.ndarray:
        yc = np.clip(y, self.lo, self.hi)
        return np.log1p(yc) if self.use_log else yc

    def _inv(self, z: np.ndarray) -> np.ndarray:
        y = np.expm1(np.clip(z, -2.0, 10.0)) if self.use_log else z
        return np.clip(y, self.lo, self.hi)

    def _build_branches(self, seed_offset: int = 0):
        s = self.seed + seed_offset
        return {
            "meta_ridge": Pipeline([("sc", RobustScaler()), ("rg", RidgeCV(alphas=np.logspace(-1, 4, 25)))]),
            "meta_et": ExtraTreesRegressor(n_estimators=self.n_trees, max_depth=10, min_samples_leaf=4, random_state=s, n_jobs=-1),
            "meta_hgb": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.04, max_depth=4, min_samples_leaf=12, l2_regularization=1.5, random_state=s + 1),
            "vis4_ridge": Pipeline([("sc", StandardScaler()), ("rg", RidgeCV(alphas=np.logspace(-1, 4, 25)))]),
            "vis4_et": ExtraTreesRegressor(n_estimators=self.n_trees, max_depth=14, min_samples_leaf=3, random_state=s + 2, n_jobs=-1),
            "joint_et": ExtraTreesRegressor(n_estimators=self.n_trees, max_depth=16, min_samples_leaf=2, max_features=0.6, random_state=s + 3, n_jobs=-1),
            "joint_rf": RandomForestRegressor(n_estimators=self.n_trees, max_depth=14, min_samples_leaf=3, max_features=0.55, random_state=s + 4, n_jobs=-1),
            "joint_hgb": HistGradientBoostingRegressor(max_iter=180, learning_rate=0.04, max_depth=5, min_samples_leaf=10, l2_regularization=1.0, random_state=s + 5),
        }

    def fit(
        self,
        X_vis_dict: dict[str, np.ndarray],
        X_meta: np.ndarray,
        y: np.ndarray,
        l1_self_pred: np.ndarray = None,
        regions: list[str] = None,
        X_reg_feat: np.ndarray = None,
    ):
        yt = self._fwd(y)
        l1_t = self._fwd(l1_self_pred) if (self.has_specialist and l1_self_pred is not None) else None
        X_meta_eff = np.hstack([X_meta, X_reg_feat]) if (self.use_region and X_reg_feat is not None) else X_meta

        branch_names = (["l1_specialist"] if l1_t is not None else []) + list(self._build_branches().keys())
        inner_k = 3
        oof_mat = np.zeros((len(yt), len(branch_names)), dtype=np.float64)

        kf = KFold(n_splits=inner_k, shuffle=True, random_state=self.seed + 200)
        for f_i, (tr_i, va_i) in enumerate(kf.split(X_meta_eff)):
            comp = PerModalityVisualCompressor(pca_per_img=self.pca_per_img, seed=self.seed + f_i)
            Z_tr = comp.fit_transform({k: v[tr_i] for k, v in X_vis_dict.items()})
            Z_va = comp.transform({k: v[va_i] for k, v in X_vis_dict.items()})
            J_tr = np.hstack([Z_tr, X_meta_eff[tr_i]])
            J_va = np.hstack([Z_va, X_meta_eff[va_i]])

            b_models = self._build_branches(seed_offset=f_i * 11)
            col_off = 0
            if l1_t is not None:
                oof_mat[va_i, 0] = l1_t[va_i]
                col_off = 1

            for b_idx, (b_name, m) in enumerate(b_models.items()):
                if b_name.startswith("meta_"):
                    m.fit(X_meta_eff[tr_i], yt[tr_i])
                    oof_mat[va_i, col_off + b_idx] = m.predict(X_meta_eff[va_i])
                elif b_name.startswith("vis4_"):
                    m.fit(Z_tr, yt[tr_i])
                    oof_mat[va_i, col_off + b_idx] = m.predict(Z_va)
                else:
                    m.fit(J_tr, yt[tr_i])
                    oof_mat[va_i, col_off + b_idx] = m.predict(J_va)

        w_vec = fit_simplex_weights_fista(oof_mat, yt)
        self.weights = {name: float(w) for name, w in zip(branch_names, w_vec)}

        # Compute inner-CV OOF residuals to learn Empirical-Bayes shrunk regional bias corrections
        self.region_offsets = {}
        if self.use_region and regions is not None:
            oof_blend = oof_mat @ w_vec
            residuals = yt - oof_blend  # positive => model under-predicted this region
            reg_arr = np.asarray(regions)
            shrink_m = 6.0
            for reg in set(regions):
                mask = reg_arr == reg
                n_r = int(np.sum(mask))
                if n_r >= 3:
                    # Shrink residual offset toward 0 for small sample sizes
                    self.region_offsets[reg] = float((n_r / (n_r + shrink_m)) * np.mean(residuals[mask]))

        # Fit final models on 100% of training data
        self.vis_comp = PerModalityVisualCompressor(pca_per_img=self.pca_per_img, seed=self.seed)
        Z_all = self.vis_comp.fit_transform(X_vis_dict)
        J_all = np.hstack([Z_all, X_meta_eff])
        self.branches = self._build_branches(seed_offset=0)
        for b_name, m in self.branches.items():
            if b_name.startswith("meta_"):
                m.fit(X_meta_eff, yt)
            elif b_name.startswith("vis4_"):
                m.fit(Z_all, yt)
            else:
                m.fit(J_all, yt)
        return self

    def predict(
        self,
        X_vis_dict: dict[str, np.ndarray],
        X_meta: np.ndarray,
        l1_self_pred: np.ndarray = None,
        regions: list[str] = None,
        X_reg_feat: np.ndarray = None,
    ) -> np.ndarray:
        X_meta_eff = np.hstack([X_meta, X_reg_feat]) if (self.use_region and X_reg_feat is not None) else X_meta
        Z = self.vis_comp.transform(X_vis_dict)
        J = np.hstack([Z, X_meta_eff])
        pred_t = np.zeros(len(X_meta_eff), dtype=np.float64)

        if "l1_specialist" in self.weights and l1_self_pred is not None:
            pred_t += self.weights["l1_specialist"] * self._fwd(l1_self_pred)

        for b_name, m in self.branches.items():
            w = self.weights.get(b_name, 0.0)
            if w <= 1e-6:
                continue
            if b_name.startswith("meta_"):
                pred_t += w * m.predict(X_meta_eff)
            elif b_name.startswith("vis4_"):
                pred_t += w * m.predict(Z)
            else:
                pred_t += w * m.predict(J)

        if self.use_region and regions is not None and self.region_offsets:
            offsets = np.array([self.region_offsets.get(r, 0.0) for r in regions], dtype=np.float64)
            pred_t += offsets

        return self._inv(pred_t)


# ====================================================================================================
# PRODUCTION BUNDLE (SUPPORTS BOTH KNOWN REGION & UNSEEN/OMITTED REGION FALLBACK)
# ====================================================================================================

class RegionAwareUnifiedSoilModel:
    """
    Production unified bundle with seamless region awareness:
      - If `region` is provided and recognized -> uses Region-Aware Level-2 heads + bias calibration.
      - If `region` is omitted or unseen -> falls back to Region-Agnostic 4-Photo Unified heads.
    """

    def __init__(self, major_regions: list[str], texture_classes: list[str], seed: int = 42):
        self.major_regions = list(major_regions)
        self.texture_classes = list(texture_classes)
        self.seed = seed
        self.l1_heads = {}
        self.l1_texture_head = None
        self.region_encoder = None
        self.l2_agnostic_heads = {}
        self.l2_region_heads = {}
        self.l2_region_labnpk_heads = {}
        self.confidence_tiers = {}

    def predict(
        self,
        dried_bgr: np.ndarray,
        nitrate_bgr: np.ndarray,
        phosphorus_bgr: np.ndarray,
        potassium_bgr: np.ndarray,
        region: str = None,
        lab_n: float = None,
        lab_p: float = None,
        lab_k: float = None,
    ) -> dict:
        feats = {
            "dried_sample": extract_dried_soil_features(dried_bgr)[0],
            "nitrate": extract_reagent_tube_features(nitrate_bgr, "nitrate")[0],
            "phosphorus": extract_reagent_tube_features(phosphorus_bgr, "phosphorus")[0],
            "potassium": extract_reagent_tube_features(potassium_bgr, "potassium")[0],
        }
        X_vis = {k: feats[k].reshape(1, -1) for k in ALL_IMAGE_TYPES}

        l1_out = {}
        for t_col, _, _, _, _, _, src_img in CONTINUOUS_TARGETS:
            if src_img is not None:
                l1_out[t_col] = float(self.l1_heads[t_col].predict(X_vis[src_img])[0])

        l1_tex_p = self.l1_texture_head.predict_proba(X_vis["dried_sample"])[0]
        meta_img = _build_meta_vector(
            l1_out["nitrate_n_mg_kg"], l1_out["phosphorus_p_mg_kg"], l1_out["potassium_k_mg_kg"],
            l1_out["moisture_content_pct"], l1_out["organic_matter_pct"], l1_tex_p,
            lab_npk=None,
        ).reshape(1, -1)

        norm_reg = extract_region(region) if region else None
        is_known_region = norm_reg in self.major_regions
        has_lab_npk = (lab_n is not None and lab_p is not None and lab_k is not None)

        preds = {}
        if is_known_region:
            reg_feat = self.region_encoder.transform([norm_reg], [t[0] for t in CONTINUOUS_TARGETS])
            mode = f"region_aware({norm_reg})" + ("+lab_npk" if has_lab_npk else "")
            meta_lab = (
                _build_meta_vector(
                    l1_out["nitrate_n_mg_kg"], l1_out["phosphorus_p_mg_kg"], l1_out["potassium_k_mg_kg"],
                    l1_out["moisture_content_pct"], l1_out["organic_matter_pct"], l1_tex_p,
                    lab_npk=(lab_n, lab_p, lab_k),
                ).reshape(1, -1)
                if has_lab_npk else None
            )
            for t_col, _, _, _, _, _, src_img in CONTINUOUS_TARGETS:
                l1_self = np.array([l1_out[t_col]], dtype=np.float64) if src_img is not None else None
                if has_lab_npk and t_col in NON_NPK_CONTINUOUS:
                    preds[t_col] = float(self.l2_region_labnpk_heads[t_col].predict(
                        X_vis, meta_lab, l1_self_pred=l1_self, regions=[norm_reg], X_reg_feat=reg_feat
                    )[0])
                else:
                    preds[t_col] = float(self.l2_region_heads[t_col].predict(
                        X_vis, meta_img, l1_self_pred=l1_self, regions=[norm_reg], X_reg_feat=reg_feat
                    )[0])
        else:
            mode = "region_agnostic_fallback"
            for t_col, _, _, _, _, _, src_img in CONTINUOUS_TARGETS:
                l1_self = np.array([l1_out[t_col]], dtype=np.float64) if src_img is not None else None
                preds[t_col] = float(self.l2_agnostic_heads[t_col].predict(X_vis, meta_img, l1_self_pred=l1_self)[0])

        top_i = int(np.argmax(l1_tex_p))
        preds["texture_class"] = self.texture_classes[top_i]
        preds["texture_confidence"] = float(l1_tex_p[top_i])
        return {"mode": mode, "predictions": preds, "confidence_tiers": self.confidence_tiers}


# ====================================================================================================
# DIAGNOSTIC PLOTS
# ====================================================================================================

def plot_three_regime_comparison(loro_m: dict, rand_m: dict, reg_m: dict, reg_lab_m: dict, out_path: str):
    targets = [t[0] for t in CONTINUOUS_TARGETS]
    labels = [t[1] for t in CONTINUOUS_TARGETS]
    x = np.arange(len(targets))
    w = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.0))
    fig.suptitle(
        "Unseen District (LORO) vs. Random 5-Fold vs. Region-Aware Unified Model (Same 457 Samples, 18 Districts)",
        fontsize=13, fontweight="bold",
    )

    for ax, key, title in [
        (axes[0], "r2", "Coefficient of Determination (R²)"),
        (axes[1], "spearman_rho", "Spearman Rank Correlation (ρ)"),
    ]:
        v_loro = [loro_m[t][key] for t in targets]
        v_rand = [rand_m[t][key] for t in targets]
        v_reg = [reg_m[t][key] for t in targets]
        v_rlab = [reg_lab_m[t][key] if t in reg_lab_m else np.nan for t in targets]

        ax.bar(x - 1.5 * w, v_loro, width=w, label="Unseen District (Leave-One-Region-Out)", color="#ef6c00")
        ax.bar(x - 0.5 * w, v_rand, width=w, label="Random 5-Fold (4 Photos, No Region)", color="#1976d2")
        ax.bar(x + 0.5 * w, v_reg, width=w, label="Region-Aware 5-Fold (4 Photos + Region)", color="#2e7d32")
        b4 = ax.bar(x + 1.5 * w, np.nan_to_num(v_rlab, nan=0.0), width=w, label="Region-Aware + Lab NPK", color="#6a1b9a")
        for i, bar in enumerate(b4):
            if np.isnan(v_rlab[i]):
                bar.set_alpha(0.0)

        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=9.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.legend(fontsize=8.3, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_bias_before_after(regions: list[str], rand_preds: dict, reg_preds: dict, y_true_map: dict, reg_labels: np.ndarray, out_path: str):
    key_targets = [
        ("phosphorus_p_mg_kg", "Phosphorus-P (mg/kg)"),
        ("soil_ph", "Soil pH"),
        ("ec_us_cm", "EC (uS/cm)"),
        ("moisture_content_pct", "Soil Moisture (%)"),
        ("potassium_k_mg_kg", "Potassium-K (mg/kg)"),
    ]
    fig, axes = plt.subplots(1, len(key_targets), figsize=(21, max(6.5, 0.4 * len(regions) + 1.5)), sharey=True)
    fig.suptitle(
        "Regional Prediction Bias (Mean Pred − True): Before (Blue = No Region) vs. After (Green = Region-Aware)",
        fontsize=13, fontweight="bold",
    )

    y_pos = np.arange(len(regions))
    h = 0.38
    for ax, (t_col, lbl) in zip(axes, key_targets):
        yt = y_true_map[t_col]
        b_before = [float(np.mean(rand_preds[t_col][reg_labels == r] - yt[reg_labels == r])) for r in regions]
        b_after = [float(np.mean(reg_preds[t_col][reg_labels == r] - yt[reg_labels == r])) for r in regions]

        ax.barh(y_pos - h / 2, b_before, height=h, label="No Region (Baseline)", color="#1976d2", alpha=0.8)
        ax.barh(y_pos + h / 2, b_after, height=h, label="Region-Aware", color="#2e7d32", alpha=0.85)
        ax.axvline(0.0, color="black", linewidth=1.0)
        ax.set_title(lbl, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Bias (Pred − True)")
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(regions, fontsize=9.5, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8.5, loc="lower left")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_loro_per_region_heatmap(regions: list[str], loro_preds: dict, y_true_map: dict, reg_labels: np.ndarray, loro_global_mae: dict, out_path: str):
    key_targets = [
        ("phosphorus_p_mg_kg", "Phosphorus-P"),
        ("soil_ph", "Soil pH"),
        ("ec_us_cm", "EC"),
        ("moisture_content_pct", "Moisture"),
        ("potassium_k_mg_kg", "Potassium-K"),
    ]
    raw_mat = np.zeros((len(regions), len(key_targets)), dtype=np.float64)
    rel_mat = np.zeros_like(raw_mat)

    for i, reg in enumerate(regions):
        m = reg_labels == reg
        for j, (t_col, _) in enumerate(key_targets):
            mae = float(np.mean(np.abs(loro_preds[t_col][m] - y_true_map[t_col][m])))
            raw_mat[i, j] = mae
            rel_mat[i, j] = mae / max(1e-6, loro_global_mae[t_col])

    fig, ax = plt.subplots(figsize=(12, max(6.8, 0.42 * len(regions) + 1.8)))
    im = ax.imshow(rel_mat, cmap="RdYlGn_r", vmin=0.4, vmax=1.8, aspect="auto")
    ax.set_title(
        "Unseen-District (Leave-One-Region-Out) MAE per Held-Out Region — Value = MAE | Color = Ratio to Overall LORO MAE",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.set_xticks(range(len(key_targets)))
    ax.set_xticklabels([f"{lbl}\n(LORO MAE={loro_global_mae[tc]:.2f})" for tc, lbl in key_targets], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(regions)))
    ax.set_yticklabels([f"{r} (n={int(np.sum(reg_labels == r))})" for r in regions], fontsize=9.5, fontweight="bold")

    for i in range(len(regions)):
        for j in range(len(key_targets)):
            val, rat = raw_mat[i, j], rel_mat[i, j]
            col = "white" if (rat > 1.50 or rat < 0.52) else "black"
            ax.text(j, i, f"{val:.2f}\n({rat:.2f}x)", ha="center", va="center", color=col, fontsize=8.3, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("Held-Out Region MAE / Overall LORO MAE")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


# ====================================================================================================
# MAIN PIPELINE: LORO + RANDOM 5-FOLD + REGION-AWARE 5-FOLD BENCHMARK + PRODUCTION FIT
# ====================================================================================================

def run_pipeline(
    clean_dir: str,
    out_dir: str,
    n_folds: int = 5,
    min_region_n: int = 10,
    pca_per_img: int = 12,
    min_texture_samples: int = 5,
    seed: int = 42,
):
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    dried_records, _ = load_clean_dried_samples(clean_dir, refresh_cache=False)
    tubes_by_type, tubes_by_iid, _ = load_clean_npk_tubes(clean_dir, refresh_cache=False)

    by_iid = defaultdict(dict)
    for r in dried_records:
        r["region"] = extract_region(r["lab_no"])
        by_iid[r["instance_id"]]["dried_sample"] = r
    for iid, d in tubes_by_iid.items():
        for t, r in d.items():
            r["region"] = extract_region(r["lab_no"])
            by_iid[iid][t] = r

    for iid, d in by_iid.items():
        if "dried_sample" in d:
            for t in ("nitrate", "phosphorus", "potassium"):
                if t in d:
                    for col in ("soil_ph", "ec_us_cm", "nitrate_n_mg_kg", "phosphorus_p_mg_kg", "potassium_k_mg_kg"):
                        d["dried_sample"][col] = d[t][col]
                    break

    all_iids = sorted(by_iid.keys())
    complete_4_iids = [
        iid for iid in all_iids
        if all(t in by_iid[iid] for t in ALL_IMAGE_TYPES)
        and all(by_iid[iid]["dried_sample"].get(col) is not None for col, *_ in CONTINUOUS_TARGETS)
    ]

    reg_counts_c4 = Counter(by_iid[iid]["dried_sample"]["region"] for iid in complete_4_iids)
    major_regions = sorted(
        [r for r, c in reg_counts_c4.items() if r != "OTHER" and c >= min_region_n],
        key=lambda r: reg_counts_c4[r],
        reverse=True,
    )
    tex_counts = Counter(r["texture_class"] for r in dried_records if r["texture_class"])
    major_tex_classes = sorted([c for c, cnt in tex_counts.items() if cnt >= min_texture_samples])

    # Evaluate all 3 regimes on the exact same set of samples belonging to the 18 major districts!
    eval_iids = [iid for iid in complete_4_iids if by_iid[iid]["dried_sample"]["region"] in major_regions]
    eval_regions = np.array([by_iid[iid]["dried_sample"]["region"] for iid in eval_iids])
    c4_regions = np.array([by_iid[iid]["dried_sample"]["region"] for iid in complete_4_iids])
    eval_pos_in_c4 = np.array([i for i, iid in enumerate(complete_4_iids) if iid in set(eval_iids)], dtype=int)

    print(f"\n=== Regional Generalization & Region-Aware Benchmark ===")
    print(f"  Complete 4-photo samples : {len(complete_4_iids)}")
    print(f"  Major districts (n>={min_region_n})  : {len(major_regions)} ({len(eval_iids)} samples)")
    print(f"  Districts                : {', '.join(major_regions)}")

    X_vis_c4 = {
        itype: np.stack([by_iid[iid][itype]["features"] for iid in complete_4_iids], axis=0)
        for itype in ALL_IMAGE_TYPES
    }
    y_c4_map = {
        t_col: np.array([np.clip(by_iid[iid]["dried_sample"][t_col], lo, hi) for iid in complete_4_iids], dtype=np.float64)
        for t_col, _, _, _, lo, hi, _ in CONTINUOUS_TARGETS
    }
    y_eval_map = {t_col: arr[eval_pos_in_c4] for t_col, arr in y_c4_map.items()}

    # ------------------------------------------------------------------------------------------------
    # PART 1: RANDOM 5-FOLD CV — Baseline (No Region) vs. Region-Aware (+ Region) vs. (+ Region + Lab NPK)
    # ------------------------------------------------------------------------------------------------
    print(f"\n=== PART 1: Running Random {n_folds}-Fold CV (Region-Agnostic vs. Region-Aware vs. Region+LabNPK) ===")
    rng = random.Random(seed)
    shuffled_iids = list(all_iids)
    rng.shuffle(shuffled_iids)
    iid_to_fold = {iid: idx % n_folds for idx, iid in enumerate(shuffled_iids)}
    c4_folds = np.array([iid_to_fold[iid] for iid in complete_4_iids], dtype=int)

    # Level-1 OOF predictions (random 5-fold)
    l1_rand_by_iid = defaultdict(dict)
    for t_col, label, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
        if src_img is None:
            continue
        recs = [by_iid[iid][src_img] for iid in all_iids if src_img in by_iid[iid] and by_iid[iid][src_img].get(t_col) is not None]
        X_a = np.stack([r["features"] for r in recs], axis=0)
        y_a = np.array([np.clip(r[t_col], lo, hi) for r in recs], dtype=np.float64)
        fl = np.array([iid_to_fold[r["instance_id"]] for r in recs], dtype=int)
        oof = np.zeros(len(recs), dtype=np.float64)
        for f in range(n_folds):
            tr_m, va_m = (fl != f), (fl == f)
            h = FastSpecialistRegressor(use_log=use_log, lo=lo, hi=hi, n_trees=220, seed=seed).fit(X_a[tr_m], y_a[tr_m])
            oof[va_m] = h.predict(X_a[va_m])
        for r_obj, yp in zip(recs, oof):
            l1_rand_by_iid[r_obj["instance_id"]][t_col] = float(yp)

    tex_recs = [r for r in dried_records if r["texture_class"] in major_tex_classes]
    X_tex_a = np.stack([r["features"] for r in tex_recs], axis=0)
    y_tex_a = [r["texture_class"] for r in tex_recs]
    fl_tex = np.array([iid_to_fold[r["instance_id"]] for r in tex_recs], dtype=int)
    oof_tex_p = np.zeros((len(tex_recs), len(major_tex_classes)), dtype=np.float64)
    for f in range(n_folds):
        tr_m, va_m = (fl_tex != f), (fl_tex == f)
        clf = FastSpecialistTextureClassifier(major_tex_classes, n_trees=220, seed=seed).fit(X_tex_a[tr_m], [y_tex_a[i] for i in np.where(tr_m)[0]])
        oof_tex_p[va_m] = clf.predict_proba(X_tex_a[va_m])
    l1_rand_tex = {r["instance_id"]: oof_tex_p[i] for i, r in enumerate(tex_recs)}
    full_tex_clf = FastSpecialistTextureClassifier(major_tex_classes, n_trees=260, seed=seed).fit(X_tex_a, y_tex_a)
    for r in dried_records:
        if r["instance_id"] not in l1_rand_tex:
            l1_rand_tex[r["instance_id"]] = full_tex_clf.predict_proba(r["features"].reshape(1, -1))[0]

    X_meta_rand_img = np.stack([
        _build_meta_vector(
            l1_rand_by_iid[iid]["nitrate_n_mg_kg"], l1_rand_by_iid[iid]["phosphorus_p_mg_kg"],
            l1_rand_by_iid[iid]["potassium_k_mg_kg"], l1_rand_by_iid[iid]["moisture_content_pct"],
            l1_rand_by_iid[iid]["organic_matter_pct"], l1_rand_tex[iid], lab_npk=None,
        )
        for iid in complete_4_iids
    ], axis=0)

    X_meta_rand_lab = np.stack([
        _build_meta_vector(
            l1_rand_by_iid[iid]["nitrate_n_mg_kg"], l1_rand_by_iid[iid]["phosphorus_p_mg_kg"],
            l1_rand_by_iid[iid]["potassium_k_mg_kg"], l1_rand_by_iid[iid]["moisture_content_pct"],
            l1_rand_by_iid[iid]["organic_matter_pct"], l1_rand_tex[iid],
            lab_npk=(
                by_iid[iid]["dried_sample"]["nitrate_n_mg_kg"],
                by_iid[iid]["dried_sample"]["phosphorus_p_mg_kg"],
                by_iid[iid]["dried_sample"]["potassium_k_mg_kg"],
            ),
        )
        for iid in complete_4_iids
    ], axis=0)

    rand_agnostic_c4 = {}
    rand_region_c4 = {}
    rand_region_lab_c4 = {}
    all_tcols = [t[0] for t in CONTINUOUS_TARGETS]

    for t_col, label, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
        y_c4 = y_c4_map[t_col]
        l1_self = np.array([l1_rand_by_iid[iid][t_col] for iid in complete_4_iids], dtype=np.float64) if src_img is not None else None

        oof_agn = np.zeros(len(complete_4_iids), dtype=np.float64)
        oof_reg = np.zeros(len(complete_4_iids), dtype=np.float64)
        oof_rlab = np.zeros(len(complete_4_iids), dtype=np.float64)

        for f in range(n_folds):
            tr_m, va_m = (c4_folds != f), (c4_folds == f)
            Xv_tr = {k: v[tr_m] for k, v in X_vis_c4.items()}
            Xv_va = {k: v[va_m] for k, v in X_vis_c4.items()}
            l1_tr = l1_self[tr_m] if l1_self is not None else None
            l1_va = l1_self[va_m] if l1_self is not None else None

            # 1) Region-Agnostic Unified L2
            h_agn = RegionAwareLevel2Head(
                t_col, use_log=use_log, lo=lo, hi=hi,
                has_specialist=(src_img is not None), use_region=False,
                pca_per_img=pca_per_img, n_trees=200, seed=seed,
            ).fit(Xv_tr, X_meta_rand_img[tr_m], y_c4[tr_m], l1_self_pred=l1_tr)
            oof_agn[va_m] = h_agn.predict(Xv_va, X_meta_rand_img[va_m], l1_self_pred=l1_va)

            # Fit Empirical-Bayes region encoder strictly on training fold!
            reg_enc = EmpiricalBayesRegionEncoder(major_regions, smoothing_m=5.0)
            reg_enc.fit(list(c4_regions[tr_m]), {tc: y_c4_map[tc][tr_m] for tc in all_tcols})
            X_rf_tr = reg_enc.transform(list(c4_regions[tr_m]), all_tcols)
            X_rf_va = reg_enc.transform(list(c4_regions[va_m]), all_tcols)

            # 2) Region-Aware Unified L2 (4 Photos + Region)
            h_reg = RegionAwareLevel2Head(
                t_col, use_log=use_log, lo=lo, hi=hi,
                has_specialist=(src_img is not None), use_region=True,
                pca_per_img=pca_per_img, n_trees=200, seed=seed,
            ).fit(Xv_tr, X_meta_rand_img[tr_m], y_c4[tr_m], l1_self_pred=l1_tr,
                  regions=list(c4_regions[tr_m]), X_reg_feat=X_rf_tr)
            oof_reg[va_m] = h_reg.predict(Xv_va, X_meta_rand_img[va_m], l1_self_pred=l1_va,
                                          regions=list(c4_regions[va_m]), X_reg_feat=X_rf_va)

            # 3) Region-Aware + Lab NPK (non-NPK targets only)
            if t_col in NON_NPK_CONTINUOUS:
                h_rlab = RegionAwareLevel2Head(
                    t_col, use_log=use_log, lo=lo, hi=hi,
                    has_specialist=(src_img is not None), use_region=True,
                    pca_per_img=pca_per_img, n_trees=200, seed=seed,
                ).fit(Xv_tr, X_meta_rand_lab[tr_m], y_c4[tr_m], l1_self_pred=l1_tr,
                      regions=list(c4_regions[tr_m]), X_reg_feat=X_rf_tr)
                oof_rlab[va_m] = h_rlab.predict(Xv_va, X_meta_rand_lab[va_m], l1_self_pred=l1_va,
                                                regions=list(c4_regions[va_m]), X_reg_feat=X_rf_va)

        rand_agnostic_c4[t_col] = oof_agn
        rand_region_c4[t_col] = oof_reg
        if t_col in NON_NPK_CONTINUOUS:
            rand_region_lab_c4[t_col] = oof_rlab

        m_a = regression_metrics(y_eval_map[t_col], oof_agn[eval_pos_in_c4])
        m_r = regression_metrics(y_eval_map[t_col], oof_reg[eval_pos_in_c4])
        print(f"  5-Fold {label:<15} | Agnostic R2={m_a['r2']:+.3f} (MAE={m_a['mae']:.2f}) -> Region-Aware R2={m_r['r2']:+.3f} (MAE={m_r['mae']:.2f})")

    # ------------------------------------------------------------------------------------------------
    # PART 2: LEAVE-ONE-REGION-OUT (LORO) — Hold out each of the 18 districts completely!
    # ------------------------------------------------------------------------------------------------
    print(f"\n=== PART 2: Running Leave-One-Region-Out (LORO) across all {len(major_regions)} Districts ===")
    loro_preds_eval = {t_col: np.zeros(len(eval_iids), dtype=np.float64) for t_col in all_tcols}
    loro_l1_preds_eval = {t_col: np.zeros(len(eval_iids), dtype=np.float64) for t_col, *_, src in CONTINUOUS_TARGETS if src is not None}
    loro_tex_probs_eval = np.zeros((len(eval_iids), len(major_tex_classes)), dtype=np.float64)

    # Pre-index per-source datasets for fast slicing
    src_datasets = {}
    for t_col, _, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
        if src_img is None:
            continue
        recs = [by_iid[iid][src_img] for iid in all_iids if src_img in by_iid[iid] and by_iid[iid][src_img].get(t_col) is not None]
        src_datasets[t_col] = (
            recs,
            np.stack([r["features"] for r in recs], axis=0),
            np.array([np.clip(r[t_col], lo, hi) for r in recs], dtype=np.float64),
            np.array([r["region"] for r in recs]),
        )

    tex_reg_arr = np.array([r["region"] for r in tex_recs])

    for r_idx, held_reg in enumerate(major_regions, 1):
        t_r = time.time()
        c4_tr_mask = c4_regions != held_reg
        c4_va_mask = c4_regions == held_reg
        eval_va_mask = eval_regions == held_reg

        # 1) Train Level-1 specialists strictly excluding `held_reg`
        #    Also generate strictly inner-OOF Level-1 predictions on `c4_tr_mask` via fast 4-fold split
        tr_iids_c4 = [complete_4_iids[i] for i in np.where(c4_tr_mask)[0]]
        va_iids_c4 = [complete_4_iids[i] for i in np.where(c4_va_mask)[0]]
        inner_fold_map = {iid: idx % 4 for idx, iid in enumerate(sorted(set(all_iids)))}

        l1_tr_oof = defaultdict(dict)
        l1_va_pred = defaultdict(dict)

        for t_col, _, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
            if src_img is None:
                continue
            recs, X_s, y_s, reg_s = src_datasets[t_col]
            tr_s = reg_s != held_reg
            va_s = reg_s == held_reg

            # Full non-held_reg specialist -> predicts held_reg
            h_full = FastSpecialistRegressor(use_log=use_log, lo=lo, hi=hi, n_trees=180, seed=seed).fit(X_s[tr_s], y_s[tr_s])
            if np.any(va_s):
                vp = h_full.predict(X_s[va_s])
                for r_obj, pred_v in zip([recs[i] for i in np.where(va_s)[0]], vp):
                    l1_va_pred[r_obj["instance_id"]][t_col] = float(pred_v)

            # Inner 4-fold OOF on non-held_reg samples (for Level-2 meta training without leakage)
            tr_idx_s = np.where(tr_s)[0]
            fl_in = np.array([inner_fold_map[recs[i]["instance_id"]] for i in tr_idx_s], dtype=int)
            oof_in = np.zeros(len(tr_idx_s), dtype=np.float64)
            for f in range(4):
                fi_tr = tr_idx_s[fl_in != f]
                fi_va_pos = np.where(fl_in == f)[0]
                fi_va = tr_idx_s[fi_va_pos]
                h_in = FastSpecialistRegressor(use_log=use_log, lo=lo, hi=hi, n_trees=140, seed=seed).fit(X_s[fi_tr], y_s[fi_tr])
                oof_in[fi_va_pos] = h_in.predict(X_s[fi_va])
            for pos_i, orig_i in enumerate(tr_idx_s):
                l1_tr_oof[recs[orig_i]["instance_id"]][t_col] = float(oof_in[pos_i])

        # Level-1 Texture strictly excluding held_reg
        tex_tr_s = tex_reg_arr != held_reg
        clf_full = FastSpecialistTextureClassifier(major_tex_classes, n_trees=180, seed=seed).fit(
            X_tex_a[tex_tr_s], [y_tex_a[i] for i in np.where(tex_tr_s)[0]]
        )
        # Predict texture probabilities for held_reg complete-4 samples
        va_tex_probs = clf_full.predict_proba(X_vis_c4["dried_sample"][c4_va_mask])
        loro_tex_probs_eval[eval_va_mask] = va_tex_probs
        va_tex_by_iid = {va_iids_c4[i]: va_tex_probs[i] for i in range(len(va_iids_c4))}

        # Fast inner-OOF texture probabilities for training Level-2 meta
        tr_tex_idx = np.where(tex_tr_s)[0]
        fl_tex_in = np.array([inner_fold_map[tex_recs[i]["instance_id"]] for i in tr_tex_idx], dtype=int)
        tr_tex_by_iid = {}
        for f in range(4):
            fi_tr = tr_tex_idx[fl_tex_in != f]
            fi_va = tr_tex_idx[fl_tex_in == f]
            c_in = FastSpecialistTextureClassifier(major_tex_classes, n_trees=140, seed=seed).fit(
                X_tex_a[fi_tr], [y_tex_a[i] for i in fi_tr]
            )
            p_in = c_in.predict_proba(X_tex_a[fi_va])
            for k_i, orig_i in enumerate(fi_va):
                tr_tex_by_iid[tex_recs[orig_i]["instance_id"]] = p_in[k_i]
        for iid in tr_iids_c4:
            if iid not in tr_tex_by_iid:
                tr_tex_by_iid[iid] = clf_full.predict_proba(by_iid[iid]["dried_sample"]["features"].reshape(1, -1))[0]

        # Build Level-2 meta vectors for train (non-held_reg) and test (held_reg)
        X_meta_tr = np.stack([
            _build_meta_vector(
                l1_tr_oof[iid]["nitrate_n_mg_kg"], l1_tr_oof[iid]["phosphorus_p_mg_kg"],
                l1_tr_oof[iid]["potassium_k_mg_kg"], l1_tr_oof[iid]["moisture_content_pct"],
                l1_tr_oof[iid]["organic_matter_pct"], tr_tex_by_iid[iid], lab_npk=None,
            )
            for iid in tr_iids_c4
        ], axis=0)
        X_meta_va = np.stack([
            _build_meta_vector(
                l1_va_pred[iid]["nitrate_n_mg_kg"], l1_va_pred[iid]["phosphorus_p_mg_kg"],
                l1_va_pred[iid]["potassium_k_mg_kg"], l1_va_pred[iid]["moisture_content_pct"],
                l1_va_pred[iid]["organic_matter_pct"], va_tex_by_iid[iid], lab_npk=None,
            )
            for iid in va_iids_c4
        ], axis=0)

        Xv_tr = {k: v[c4_tr_mask] for k, v in X_vis_c4.items()}
        Xv_va = {k: v[c4_va_mask] for k, v in X_vis_c4.items()}

        # Train Level-2 region-agnostic heads excluding held_reg -> predict held_reg
        for t_col, _, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
            l1_tr_self = np.array([l1_tr_oof[iid][t_col] for iid in tr_iids_c4], dtype=np.float64) if src_img is not None else None
            l1_va_self = np.array([l1_va_pred[iid][t_col] for iid in va_iids_c4], dtype=np.float64) if src_img is not None else None
            if src_img is not None:
                loro_l1_preds_eval[t_col][eval_va_mask] = l1_va_self

            h2 = RegionAwareLevel2Head(
                t_col, use_log=use_log, lo=lo, hi=hi,
                has_specialist=(src_img is not None), use_region=False,
                pca_per_img=pca_per_img, n_trees=160, seed=seed,
            ).fit(Xv_tr, X_meta_tr, y_c4_map[t_col][c4_tr_mask], l1_self_pred=l1_tr_self)
            loro_preds_eval[t_col][eval_va_mask] = h2.predict(Xv_va, X_meta_va, l1_self_pred=l1_va_self)

        p_mae_reg = float(np.mean(np.abs(loro_preds_eval["phosphorus_p_mg_kg"][eval_va_mask] - y_eval_map["phosphorus_p_mg_kg"][eval_va_mask])))
        ph_mae_reg = float(np.mean(np.abs(loro_preds_eval["soil_ph"][eval_va_mask] - y_eval_map["soil_ph"][eval_va_mask])))
        ec_mae_reg = float(np.mean(np.abs(loro_preds_eval["ec_us_cm"][eval_va_mask] - y_eval_map["ec_us_cm"][eval_va_mask])))
        print(f"  [LORO {r_idx:>2d}/{len(major_regions)}] {held_reg:<6} (n={int(np.sum(eval_va_mask)):>2d}) | P MAE={p_mae_reg:5.2f} | pH MAE={ph_mae_reg:4.2f} | EC MAE={ec_mae_reg:6.2f} [{time.time() - t_r:.1f}s]")

    # Aggregate metrics on the exact same 457 samples (18 major districts)
    loro_metrics = {tc: regression_metrics(y_eval_map[tc], loro_preds_eval[tc]) for tc in all_tcols}
    rand_agn_eval = {tc: rand_agnostic_c4[tc][eval_pos_in_c4] for tc in all_tcols}
    rand_reg_eval = {tc: rand_region_c4[tc][eval_pos_in_c4] for tc in all_tcols}
    rand_rlab_eval = {tc: rand_region_lab_c4[tc][eval_pos_in_c4] for tc in NON_NPK_CONTINUOUS}

    rand_agn_metrics = {tc: regression_metrics(y_eval_map[tc], rand_agn_eval[tc]) for tc in all_tcols}
    rand_reg_metrics = {tc: regression_metrics(y_eval_map[tc], rand_reg_eval[tc]) for tc in all_tcols}
    rand_rlab_metrics = {tc: regression_metrics(y_eval_map[tc], rand_rlab_eval[tc]) for tc in NON_NPK_CONTINUOUS}

    # LORO Texture accuracy
    tex_eval_mask = np.array([by_iid[iid]["dried_sample"]["texture_class"] in major_tex_classes for iid in eval_iids], dtype=bool)
    y_tex_ev = [by_iid[eval_iids[i]]["dried_sample"]["texture_class"] for i in np.where(tex_eval_mask)[0]]
    y_tex_ev_idx = np.array([major_tex_classes.index(c) for c in y_tex_ev])
    p_loro_tex = loro_tex_probs_eval[tex_eval_mask]
    loro_tex_pred = [major_tex_classes[int(i)] for i in np.argmax(p_loro_tex, axis=1)]
    loro_tex_metrics = {
        "n": len(y_tex_ev),
        "accuracy": float(accuracy_score(y_tex_ev, loro_tex_pred)),
        "top2_accuracy": top2_accuracy(y_tex_ev_idx, p_loro_tex),
        "balanced_accuracy": float(balanced_accuracy_score(y_tex_ev, loro_tex_pred)),
        "macro_f1": float(f1_score(y_tex_ev, loro_tex_pred, average="macro", zero_division=0)),
    }

    # ------------------------------------------------------------------------------------------------
    # PART 3: FIT FINAL PRODUCTION REGION-AWARE UNIFIED MODEL BUNDLE ON 100% OF CLEAN DATA
    # ------------------------------------------------------------------------------------------------
    print("\n=== PART 3: Fitting Final Production RegionAwareUnifiedSoilModel Bundle ===")
    prod = RegionAwareUnifiedSoilModel(major_regions=major_regions, texture_classes=major_tex_classes, seed=seed)
    prod.l1_texture_head = full_tex_clf

    for t_col, _, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
        if src_img is not None:
            _, X_s, y_s, _ = src_datasets[t_col]
            prod.l1_heads[t_col] = FastSpecialistRegressor(use_log=use_log, lo=lo, hi=hi, n_trees=320, seed=seed).fit(X_s, y_s)

    prod.region_encoder = EmpiricalBayesRegionEncoder(major_regions, smoothing_m=5.0).fit(list(c4_regions), y_c4_map)
    X_rf_all = prod.region_encoder.transform(list(c4_regions), all_tcols)

    for t_col, _, _, use_log, lo, hi, src_img in CONTINUOUS_TARGETS:
        l1_self_all = np.array([l1_rand_by_iid[iid][t_col] for iid in complete_4_iids], dtype=np.float64) if src_img is not None else None
        prod.l2_agnostic_heads[t_col] = RegionAwareLevel2Head(
            t_col, use_log=use_log, lo=lo, hi=hi,
            has_specialist=(src_img is not None), use_region=False,
            pca_per_img=pca_per_img, n_trees=260, seed=seed,
        ).fit(X_vis_c4, X_meta_rand_img, y_c4_map[t_col], l1_self_pred=l1_self_all)

        prod.l2_region_heads[t_col] = RegionAwareLevel2Head(
            t_col, use_log=use_log, lo=lo, hi=hi,
            has_specialist=(src_img is not None), use_region=True,
            pca_per_img=pca_per_img, n_trees=260, seed=seed,
        ).fit(X_vis_c4, X_meta_rand_img, y_c4_map[t_col], l1_self_pred=l1_self_all,
              regions=list(c4_regions), X_reg_feat=X_rf_all)

        if t_col in NON_NPK_CONTINUOUS:
            prod.l2_region_labnpk_heads[t_col] = RegionAwareLevel2Head(
                t_col, use_log=use_log, lo=lo, hi=hi,
                has_specialist=(src_img is not None), use_region=True,
                pca_per_img=pca_per_img, n_trees=260, seed=seed,
            ).fit(X_vis_c4, X_meta_rand_lab, y_c4_map[t_col], l1_self_pred=l1_self_all,
                  regions=list(c4_regions), X_reg_feat=X_rf_all)

        prod.confidence_tiers[t_col] = classify_confidence_tier(rand_reg_metrics[t_col])
        prod.confidence_tiers[f"{t_col}_unseen_district"] = classify_confidence_tier(loro_metrics[t_col])

    model_path = os.path.join(out_dir, "region_aware_soil_model.joblib")
    joblib.dump(prod, model_path)

    # ------------------------------------------------------------------------------------------------
    # SAVE CSV, DIAGNOSTIC PLOTS & MARKDOWN REPORT
    # ------------------------------------------------------------------------------------------------
    oof_csv = os.path.join(out_dir, "oof_comparison.csv")
    csv_rows = []
    for i, iid in enumerate(eval_iids):
        ref = by_iid[iid]["dried_sample"]
        r_out = {"lab_no": ref["lab_no"], "instance_id": iid, "region": eval_regions[i]}
        for t_col in all_tcols:
            r_out[f"true_{t_col}"] = ref[t_col]
            r_out[f"loro_{t_col}"] = round(float(loro_preds_eval[t_col][i]), 2)
            r_out[f"rand_noreg_{t_col}"] = round(float(rand_agn_eval[t_col][i]), 2)
            r_out[f"rand_region_{t_col}"] = round(float(rand_reg_eval[t_col][i]), 2)
            if t_col in rand_rlab_eval:
                r_out[f"rand_region_labnpk_{t_col}"] = round(float(rand_rlab_eval[t_col][i]), 2)
        csv_rows.append(r_out)
    with open(oof_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    p1 = os.path.join(out_dir, "01_loro_vs_random_vs_region_aware.png")
    p2 = os.path.join(out_dir, "02_regional_bias_before_after.png")
    p3 = os.path.join(out_dir, "03_loro_per_region_mae.png")

    plot_three_regime_comparison(loro_metrics, rand_agn_metrics, rand_reg_metrics, rand_rlab_metrics, p1)
    plot_bias_before_after(major_regions, rand_agn_eval, rand_reg_eval, y_eval_map, eval_regions, p2)
    plot_loro_per_region_heatmap(major_regions, loro_preds_eval, y_eval_map, eval_regions, {tc: loro_metrics[tc]["mae"] for tc in all_tcols}, p3)

    # Console & Markdown Report
    print("\n" + "=" * 132)
    print(f" THREE-REGIME BENCHMARK (Exact Same {len(eval_iids)} Samples Across {len(major_regions)} Districts)")
    print("=" * 132)
    print(f"{'Target':<16} | {'LORO Unseen Dist (MAE / r / rho / R2)':<38} | {'Rand 5F NoReg (MAE / r / rho / R2)':<36} | {'Region-Aware 5F (MAE / r / rho / R2)'}")
    print("-" * 132)
    for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
        ml, ma, mr = loro_metrics[t_col], rand_agn_metrics[t_col], rand_reg_metrics[t_col]
        print(
            f"{label:<16} | {ml['mae']:6.2f} / {ml['pearson_r']:+.3f} / {ml['spearman_rho']:+.3f} / {ml['r2']:+.3f}   | "
            f"{ma['mae']:6.2f} / {ma['pearson_r']:+.3f} / {ma['spearman_rho']:+.3f} / {ma['r2']:+.3f} | "
            f"{mr['mae']:6.2f} / {mr['pearson_r']:+.3f} / {mr['spearman_rho']:+.3f} / {mr['r2']:+.3f}"
        )

    # Bias reduction summary (max absolute regional bias across the 18 districts)
    print("\n--- Max Absolute Regional Bias Across 18 Districts (Before -> After Region-Aware) ---")
    bias_summary_lines = []
    for t_col, label, unit, *_ in CONTINUOUS_TARGETS[:5]:
        yt = y_eval_map[t_col]
        b_before = [abs(float(np.mean(rand_agn_eval[t_col][eval_regions == r] - yt[eval_regions == r]))) for r in major_regions]
        b_after = [abs(float(np.mean(rand_reg_eval[t_col][eval_regions == r] - yt[eval_regions == r]))) for r in major_regions]
        mean_b_before, mean_b_after = float(np.mean(b_before)), float(np.mean(b_after))
        max_b_before, max_b_after = float(np.max(b_before)), float(np.max(b_after))
        print(f"  {label:<15}: Mean |Bias| {mean_b_before:6.2f} -> {mean_b_after:6.2f} {unit} | Max |Bias| {max_b_before:6.2f} -> {max_b_after:6.2f} {unit}")
        bias_summary_lines.append((label, unit, mean_b_before, mean_b_after, max_b_before, max_b_after))

    report_path = os.path.join(out_dir, "region_generalization_report.md")
    lines = [
        "# Leave-One-Region-Out (LORO) & Region-Aware Unified Model Report",
        "",
        "## 1. Benchmark Setup",
        f"- **Evaluated Samples:** `{len(eval_iids)}` complete 4-photo samples spanning `{len(major_regions)}` major districts (`n >= {min_region_n}`).",
        "- **Regime 1 — Unseen District (LORO):** Entire target district held out from BOTH Level-1 and Level-2 training (true out-of-district generalization).",
        "- **Regime 2 — Known District, No Region Input (Random 5-Fold):** Baseline 4-photo unified model with FISTA simplex blending.",
        "- **Regime 3 — Known District, Region-Aware (Random 5-Fold):** 4-photo unified model + in-fold Empirical-Bayes regional priors, district indicators, and shrunk residual calibration.",
        "- **Regime 4 — Known District, Region-Aware + Lab NPK:** Adds actual lab NPK for the 4 non-NPK targets (`Soil pH`, `EC`, `Soil Moisture`, `Organic Matter`).",
        "",
        "## 2. Continuous Targets Comparison (Exact Same 457 Samples, 18 Districts)",
        "| Target | LORO Unseen District (MAE / $r$ / $\\rho$ / $R^2$) | Random 5F No-Region (MAE / $r$ / $\\rho$ / $R^2$) | Region-Aware 5F (MAE / $r$ / $\\rho$ / $R^2$) | Region-Aware + Lab NPK (MAE / $r$ / $\\rho$ / $R^2$) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
        ml, ma, mr = loro_metrics[t_col], rand_agn_metrics[t_col], rand_reg_metrics[t_col]
        s_l = f"`{ml['mae']:.2f}` / `{ml['pearson_r']:+.3f}` / `{ml['spearman_rho']:+.3f}` / `{ml['r2']:+.3f}`"
        s_a = f"`{ma['mae']:.2f}` / `{ma['pearson_r']:+.3f}` / `{ma['spearman_rho']:+.3f}` / `{ma['r2']:+.3f}`"
        s_r = f"`{mr['mae']:.2f}` / `{mr['pearson_r']:+.3f}` / `{mr['spearman_rho']:+.3f}` / `{mr['r2']:+.3f}`"
        if t_col in rand_rlab_metrics:
            mrl = rand_rlab_metrics[t_col]
            s_rl = f"`{mrl['mae']:.2f}` / `{mrl['pearson_r']:+.3f}` / `{mrl['spearman_rho']:+.3f}` / `{mrl['r2']:+.3f}`"
        else:
            s_rl = "N/A (NPK target)"
        lines.append(f"| **{label}** ({unit}) | {s_l} | {s_a} | {s_r} | {s_rl} |")

    lines.extend([
        "",
        "## 3. Regional Bias Reduction (Before vs. After Adding `region`)",
        "| Target | Mean \\|Regional Bias\\| (No Region) | Mean \\|Regional Bias\\| (Region-Aware) | Max \\|Regional Bias\\| (No Region) | Max \\|Regional Bias\\| (Region-Aware) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for label, unit, mb_b, mb_a, max_b, max_a in bias_summary_lines:
        lines.append(f"| **{label}** ({unit}) | `{mb_b:.2f}` | `{mb_a:.2f}` | `{max_b:.2f}` | `{max_a:.2f}` |")

    lines.extend([
        "",
        "## 4. Soil Texture — Unseen District (LORO) Performance",
        f"- **N:** `{loro_tex_metrics['n']}` | **Accuracy:** `{loro_tex_metrics['accuracy']*100:.1f}%` | **Top-2 Accuracy:** `{loro_tex_metrics['top2_accuracy']*100:.1f}%` | **Balanced Acc:** `{loro_tex_metrics['balanced_accuracy']*100:.1f}%` | **Macro F1:** `{loro_tex_metrics['macro_f1']:.3f}`",
        "",
        "## 5. Per-Region Breakdown: LORO (Unseen) vs. Region-Aware (Known) MAE",
        "| Region | N | P MAE (LORO -> RegAware) | pH MAE (LORO -> RegAware) | EC MAE (LORO -> RegAware) | Moist MAE (LORO -> RegAware) | K MAE (LORO -> RegAware) |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
    ])
    for reg in major_regions:
        m = eval_regions == reg
        def _pair(tc):
            ml = float(np.mean(np.abs(loro_preds_eval[tc][m] - y_eval_map[tc][m])))
            mr = float(np.mean(np.abs(rand_reg_eval[tc][m] - y_eval_map[tc][m])))
            return f"`{ml:.2f}` -> `{mr:.2f}`"
        lines.append(
            f"| **{reg}** | {int(np.sum(m))} | {_pair('phosphorus_p_mg_kg')} | {_pair('soil_ph')} | "
            f"{_pair('ec_us_cm')} | {_pair('moisture_content_pct')} | {_pair('potassium_k_mg_kg')} |"
        )

    lines.extend([
        "",
        "## 6. Saved Artifacts",
        f"- **Production Model Bundle:** `{model_path}`",
        f"- **Comparison OOF CSV:** `{oof_csv}`",
        f"- **Three-Regime Chart:** `{p1}`",
        f"- **Bias Before/After Chart:** `{p2}`",
        f"- **LORO Per-Region Heatmap:** `{p3}`",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nCompleted in {time.time() - t_start:.1f}s. Report saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run Leave-One-Region-Out validation & train a Region-Aware Unified Soil Health Model."
    )
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--clean-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-region-n", type=int, default=10)
    parser.add_argument("--pca-per-img", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    # Inference CLI
    parser.add_argument("--predict-sample", type=str, default=None, help="Lab number or instance_id from clean_rois_manifest.csv.")
    parser.add_argument("--ignore-region", action="store_true", help="Test unseen-district fallback when using --predict-sample.")
    parser.add_argument("--with-lab-npk", action="store_true", help="Include actual lab NPK when using --predict-sample.")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    clean_dir = os.path.abspath(args.clean_dir) if args.clean_dir else os.path.join(dataset_root, "all_clean_rois")
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(dataset_root, "region_aware_unified_model")

    if args.predict_sample:
        model_path = os.path.join(out_dir, "region_aware_soil_model.joblib")
        if not os.path.exists(model_path):
            print(f"ERROR: Model not found at {model_path}. Run training first.")
            sys.exit(1)
        manifest_path = os.path.join(clean_dir, "clean_rois_manifest.csv")
        with open(manifest_path, "r", newline="", encoding="utf-8") as f:
            rows = [
                r for r in csv.DictReader(f)
                if args.predict_sample.lower() in (r.get("lab_no", "").lower(), r.get("instance_id", "").lower())
            ]
        by_t = {r["image_type"]: r for r in rows}
        if len(by_t) < 4:
            print(f"Sample '{args.predict_sample}' does not have all 4 clean ROIs (found: {list(by_t.keys())}).")
            sys.exit(1)

        def _img(t):
            return cv2.imread(os.path.join(clean_dir, by_t[t]["clean_roi_path"].replace("/", os.sep)))

        ref = by_t["dried_sample"]
        model: RegionAwareUnifiedSoilModel = joblib.load(model_path)
        res = model.predict(
            dried_bgr=_img("dried_sample"),
            nitrate_bgr=_img("nitrate"),
            phosphorus_bgr=_img("phosphorus"),
            potassium_bgr=_img("potassium"),
            region=(None if args.ignore_region else ref["lab_no"]),
            lab_n=(float(ref["nitrate_n_mg_kg"]) if args.with_lab_npk else None),
            lab_p=(float(ref["phosphorus_p_mg_kg"]) if args.with_lab_npk else None),
            lab_k=(float(ref["potassium_k_mg_kg"]) if args.with_lab_npk else None),
        )
        print(f"\n=== Region-Aware Unified Prediction for '{ref['lab_no']}' [Mode: {res['mode']}] ===")
        print(f"{'Target':<18} | {'Predicted':>16} | {'Lab Truth':>14}")
        print("-" * 56)
        for t_col, label, unit, *_ in CONTINUOUS_TARGETS:
            print(f"{label:<18} | {res['predictions'][t_col]:>10.2f} {unit:<5} | {str(ref.get(t_col)):>8} {unit:<5}")
        print(f"{'Soil Texture':<18} | {res['predictions']['texture_class']:>16} | {str(ref.get('texture_class')):>14}")
        return

    run_pipeline(
        clean_dir=clean_dir,
        out_dir=out_dir,
        n_folds=args.folds,
        min_region_n=args.min_region_n,
        pca_per_img=args.pca_per_img,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

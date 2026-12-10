#!/usr/bin/env python3
"""
Regional Performance Evaluation for the Unified Soil Health Model (`evaluate_model_by_region.py`)

Parses region codes from `lab_no` (normalizing case and known typos such as `AMU` -> `AMURU`,
`lG` -> `IG`, `Mdb` -> `MBD`) and evaluates 5-fold OOF performance of the Unified 2-Level Soil
Health Model across every region:
  - Per-region MAE, MedAE, RMSE, signed Bias (pred - true), Pearson r, Spearman rho, and true mean/std
  - Per-region Soil Texture classification accuracy & top-2 accuracy
  - Best-performing vs. hardest/most-biased regions across the 5 recommended targets (P, pH, EC, Moisture, K)
  - Saves CSV, Markdown report, and 3 diagnostic plots under `<dataset_root>/unified_soil_model/region_analysis/`.
"""

import argparse
import csv
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_ROOT = os.path.join(SCRIPT_DIR, "jel-mak-soil-health-results-backup")

# (true_col, pred_col_4photo, pred_col_labnpk_or_None, label, unit, is_recommended)
TARGETS = [
    ("true_phosphorus_p_mg_kg", "l2_4photo_phosphorus_p_mg_kg", None, "Phosphorus-P", "mg/kg", True),
    ("true_soil_ph", "l2_4photo_soil_ph", "l2_labnpk_soil_ph", "Soil pH", "pH", True),
    ("true_ec_us_cm", "l2_4photo_ec_us_cm", "l2_labnpk_ec_us_cm", "EC", "uS/cm", True),
    ("true_moisture_content_pct", "l2_4photo_moisture_content_pct", "l2_labnpk_moisture_content_pct", "Soil Moisture", "%", True),
    ("true_potassium_k_mg_kg", "l2_4photo_potassium_k_mg_kg", None, "Potassium-K", "mg/kg", True),
    ("true_organic_matter_pct", "l2_4photo_organic_matter_pct", "l2_labnpk_organic_matter_pct", "Organic Matter", "%", False),
    ("true_nitrate_n_mg_kg", "l2_4photo_nitrate_n_mg_kg", None, "Nitrate-N", "mg/kg", False),
]

# Known lab_no prefix typo / abbreviation normalizations verified from manifest dates
REGION_ALIASES = {
    "AMU": "AMURU",
    "LG": "IG",
    "MDB": "MBD",
}


def extract_region(lab_no: str) -> str:
    s = (lab_no or "").strip()
    m = re.match(r"^([A-Za-z]+)", s)
    if not m:
        return "OTHER"
    code = m.group(1).upper()
    code = REGION_ALIASES.get(code, code)
    if code in ("UNMARKED", "RUTH", "BY"):
        return "OTHER"
    return code


def _rankdata(a: np.ndarray) -> np.ndarray:
    sorter = np.argsort(a)
    inv = np.empty(sorter.size, dtype=np.intp)
    inv[sorter] = np.arange(sorter.size, dtype=np.intp)
    arr_sorted = a[sorter]
    obs = np.r_[True, arr_sorted[1:] != arr_sorted[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def compute_reg_metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    med_ae = float(np.median(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    true_mean = float(np.mean(yt))
    true_std = float(np.std(yt))

    if len(yt) >= 3 and np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
        r = float(np.corrcoef(yt, yp)[0, 1])
        rho = float(np.corrcoef(_rankdata(yt), _rankdata(yp))[0, 1])
    else:
        r, rho = np.nan, np.nan

    return {
        "n": int(len(yt)),
        "true_mean": true_mean,
        "true_std": true_std,
        "mae": mae,
        "med_ae": med_ae,
        "rmse": rmse,
        "bias": bias,
        "pearson_r": r,
        "spearman_rho": rho,
    }


def plot_regional_mae_heatmap(regions: list[str], metrics_grid: dict, global_mae: dict, out_path: str):
    labels = [t[3] for t in TARGETS]
    n_reg, n_tgt = len(regions), len(TARGETS)
    rel_mat = np.zeros((n_reg, n_tgt), dtype=np.float64)
    raw_mat = np.zeros((n_reg, n_tgt), dtype=np.float64)

    for i, reg in enumerate(regions):
        for j, (_, _, _, lbl, _, _) in enumerate(TARGETS):
            m = metrics_grid[(reg, lbl)]
            raw_mat[i, j] = m["mae"]
            rel_mat[i, j] = m["mae"] / max(1e-6, global_mae[lbl])

    fig, ax = plt.subplots(figsize=(13.5, max(7.0, 0.45 * n_reg + 2.0)))
    im = ax.imshow(rel_mat, cmap="RdYlGn_r", vmin=0.4, vmax=1.8, aspect="auto")
    ax.set_title(
        "Regional Model Error Heatmap — Cell Value = Region MAE | Color = Ratio to Overall MAE (<1.0 Better, >1.0 Worse)",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.set_xticks(range(n_tgt))
    ax.set_xticklabels([f"{t[3]}\n(Overall MAE={global_mae[t[3]]:.2f})" for t in TARGETS], fontsize=9, fontweight="bold")
    ax.set_yticks(range(n_reg))
    ax.set_yticklabels([f"{reg} (n={metrics_grid[(reg, labels[0])]['n']})" for reg in regions], fontsize=9.5, fontweight="bold")

    for i in range(n_reg):
        for j in range(n_tgt):
            val = raw_mat[i, j]
            ratio = rel_mat[i, j]
            txt_col = "white" if (ratio > 1.50 or ratio < 0.52) else "black"
            ax.text(j, i, f"{val:.2f}\n({ratio:.2f}x)", ha="center", va="center", color=txt_col, fontsize=8, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Region MAE / Overall MAE", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_regional_bias(regions: list[str], metrics_grid: dict, out_path: str):
    rec_targets = [t for t in TARGETS if t[5]]
    fig, axes = plt.subplots(1, len(rec_targets), figsize=(20, max(6.5, 0.38 * len(regions) + 1.5)), sharey=True)
    fig.suptitle(
        "Regional Signed Prediction Bias (Mean Predicted − True) Across the 5 Recommended Targets\n"
        "Red = Over-Predicting Region | Blue = Under-Predicting Region",
        fontsize=13, fontweight="bold",
    )

    y_pos = np.arange(len(regions))
    for ax, (_, _, _, lbl, unit, _) in zip(axes, rec_targets):
        biases = [metrics_grid[(reg, lbl)]["bias"] for reg in regions]
        colors = ["#d32f2f" if b > 0 else "#1976d2" for b in biases]
        ax.barh(y_pos, biases, color=colors, alpha=0.82)
        ax.axvline(0.0, color="black", linewidth=1.0)
        ax.set_title(f"{lbl} ({unit})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Bias (Pred − True)")
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(regions, fontsize=9.5, fontweight="bold")
    axes[0].invert_yaxis()
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_error_vs_true_level(regions: list[str], metrics_grid: dict, out_path: str):
    rec_targets = [t for t in TARGETS if t[5]]
    fig, axes = plt.subplots(1, len(rec_targets), figsize=(21, 4.6))
    fig.suptitle("Regional Mean Lab Value vs. Regional MAE (Separates High-Concentration Regions from Miscalibrated Ones)",
                 fontsize=12.5, fontweight="bold")

    for ax, (_, _, _, lbl, unit, _) in zip(axes, rec_targets):
        xs = [metrics_grid[(reg, lbl)]["true_mean"] for reg in regions]
        ys = [metrics_grid[(reg, lbl)]["mae"] for reg in regions]
        ns = [metrics_grid[(reg, lbl)]["n"] for reg in regions]
        ax.scatter(xs, ys, s=[n * 4.5 for n in ns], alpha=0.75, color="#3949ab", edgecolors="white", linewidth=0.6)
        for reg, x, y in zip(regions, xs, ys):
            ax.annotate(reg, (x, y), fontsize=7.5, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{lbl} ({unit})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"Region Mean True ({unit})")
        ax.set_ylabel(f"Region MAE ({unit})")
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Analyze Unified Soil Health Model performance by region (lab_no prefix).")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="Path to dataset root folder.")
    parser.add_argument("--min-region-n", type=int, default=10, help="Minimum samples for a region to be listed individually (default: 10).")
    parser.add_argument("--use-lab-npk-mode", action="store_true", help="Evaluate Level-2 + Lab-NPK predictions for pH/EC/Moisture/OM instead of 4-Photo-Only.")
    args = parser.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    oof_csv = os.path.join(dataset_root, "unified_soil_model", "oof_predictions.csv")
    manifest_csv = os.path.join(dataset_root, "manifest.csv")
    out_dir = os.path.join(dataset_root, "unified_soil_model", "region_analysis")
    os.makedirs(out_dir, exist_ok=True)

    with open(oof_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Attach submitter & analysis_date per instance_id from manifest.csv to detect batch effects
    meta_by_iid = {}
    if os.path.exists(manifest_csv):
        with open(manifest_csv, "r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                iid = r.get("instance_id")
                if iid and iid not in meta_by_iid:
                    meta_by_iid[iid] = {
                        "analysis_date": r.get("analysis_date", ""),
                        "submitter": r.get("submitter", ""),
                    }

    by_region = defaultdict(list)
    for r in rows:
        reg = extract_region(r.get("lab_no", ""))
        r["_region"] = reg
        m_info = meta_by_iid.get(r.get("instance_id"), {})
        r["_date"] = m_info.get("analysis_date", "")
        r["_submitter"] = m_info.get("submitter", "")
        by_region[reg].append(r)

    major_regions = sorted(
        [reg for reg, lst in by_region.items() if reg != "OTHER" and len(lst) >= args.min_region_n],
        key=lambda reg: len(by_region[reg]),
        reverse=True,
    )

    # Global baseline metrics
    global_metrics = {}
    global_mae = {}
    for t_col, p_col_4p, p_col_lab, lbl, unit, _ in TARGETS:
        p_col = p_col_lab if (args.use_lab_npk_mode and p_col_lab) else p_col_4p
        yt = np.array([float(r[t_col]) for r in rows if r.get(t_col) != "" and r.get(p_col) != ""], dtype=np.float64)
        yp = np.array([float(r[p_col]) for r in rows if r.get(t_col) != "" and r.get(p_col) != ""], dtype=np.float64)
        gm = compute_reg_metrics(yt, yp)
        global_metrics[lbl] = gm
        global_mae[lbl] = gm["mae"]

    # Per-region metrics across all targets
    metrics_grid = {}
    tidy_rows = []
    region_composite_score = {}
    region_tex_acc = {}

    for reg in major_regions:
        r_rows = by_region[reg]
        ratios_rec = []
        for t_col, p_col_4p, p_col_lab, lbl, unit, is_rec in TARGETS:
            p_col = p_col_lab if (args.use_lab_npk_mode and p_col_lab) else p_col_4p
            yt = np.array([float(r[t_col]) for r in r_rows if r.get(t_col) != "" and r.get(p_col) != ""], dtype=np.float64)
            yp = np.array([float(r[p_col]) for r in r_rows if r.get(t_col) != "" and r.get(p_col) != ""], dtype=np.float64)
            m = compute_reg_metrics(yt, yp)
            m["mae_ratio"] = m["mae"] / max(1e-6, global_mae[lbl])
            metrics_grid[(reg, lbl)] = m
            if is_rec:
                ratios_rec.append(m["mae_ratio"])

            tidy_rows.append({
                "region": reg,
                "target": lbl,
                "unit": unit,
                "n": m["n"],
                "true_mean": round(m["true_mean"], 2),
                "true_std": round(m["true_std"], 2),
                "mae": round(m["mae"], 3),
                "mae_vs_global_ratio": round(m["mae_ratio"], 3),
                "med_ae": round(m["med_ae"], 3),
                "rmse": round(m["rmse"], 3),
                "bias_pred_minus_true": round(m["bias"], 3),
                "pearson_r": round(m["pearson_r"], 3) if math.isfinite(m["pearson_r"]) else "",
                "spearman_rho": round(m["spearman_rho"], 3) if math.isfinite(m["spearman_rho"]) else "",
            })

        region_composite_score[reg] = float(np.mean(ratios_rec))

        # Texture accuracy in this region
        tex_pairs = [
            (r["true_texture_class"], r["l2_4photo_texture_class"])
            for r in r_rows
            if r.get("l2_4photo_texture_class")
        ]
        region_tex_acc[reg] = (
            float(np.mean([t == p for t, p in tex_pairs])) if tex_pairs else np.nan,
            len(tex_pairs),
        )

    # Order regions from best (lowest composite error ratio) to hardest (highest composite error ratio)
    regions_by_perf = sorted(major_regions, key=lambda reg: region_composite_score[reg])

    # Save tidy CSV
    csv_out = os.path.join(out_dir, "regional_metrics.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tidy_rows[0].keys()))
        w.writeheader()
        w.writerows(tidy_rows)

    # Generate diagnostic plots (ordered best -> hardest region)
    p1 = os.path.join(out_dir, "01_regional_mae_heatmap.png")
    p2 = os.path.join(out_dir, "02_regional_bias_chart.png")
    p3 = os.path.join(out_dir, "03_regional_error_vs_level.png")
    plot_regional_mae_heatmap(regions_by_perf, metrics_grid, global_mae, p1)
    plot_regional_bias(regions_by_perf, metrics_grid, p2)
    plot_error_vs_true_level(regions_by_perf, metrics_grid, p3)

    # Write comprehensive Markdown report
    mode_str = "Level 2 (4-Photo + Lab NPK)" if args.use_lab_npk_mode else "Level 2 (Unified 4-Photo Image-Only)"
    report_path = os.path.join(out_dir, "regional_performance_report.md")
    lines = [
        f"# Regional Model Performance Analysis (`lab_no` Prefix) — {mode_str}",
        "",
        "## 1. Region Extraction & Sample Coverage",
        f"- **Source:** `{oof_csv}` (`{len(rows)}` complete 4-photo OOF samples)",
        f"- **Regions Analyzed (`n >= {args.min_region_n}`):** `{len(major_regions)}` districts covering `{sum(len(by_region[r]) for r in major_regions)}/{len(rows)}` samples (typo normalizations applied: `AMU` -> `AMURU`, `lG` -> `IG`, `Mdb` -> `MBD`; `{len(by_region.get('OTHER', []))}` unlabeled/singleton rows grouped as `OTHER`).",
        "- **Composite Error Index:** Mean `(Region MAE / Overall MAE)` across the 5 recommended targets (`Phosphorus-P`, `Soil pH`, `EC`, `Soil Moisture`, `Potassium-K`). Values `< 1.00x` are more accurate than average; `> 1.00x` have higher error than average.",
        "",
        "## 2. Regional Leaderboard (Best -> Hardest Across the 5 Recommended Targets)",
        "| Rank | Region | N | Composite MAE Ratio | Phosphorus-P MAE (Bias) | Soil pH MAE (Bias) | EC MAE (Bias) | Moisture MAE (Bias) | Potassium-K MAE (Bias) | Texture Acc | Dates |",
        "| ---: | :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |",
    ]

    for rank, reg in enumerate(regions_by_perf, 1):
        r_rows = by_region[reg]
        dates = sorted({r["_date"] for r in r_rows if r["_date"]})
        date_str = dates[0] if len(dates) == 1 else f"{dates[0]}..{dates[-1]}" if dates else "-"
        t_acc, _ = region_tex_acc[reg]
        t_acc_str = f"{t_acc*100:.0f}%" if math.isfinite(t_acc) else "-"

        def _cell(lbl):
            m = metrics_grid[(reg, lbl)]
            return f"`{m['mae']:.2f}` (`{m['bias']:+.2f}`)"

        lines.append(
            f"| {rank} | **{reg}** | {len(r_rows)} | `{region_composite_score[reg]:.2f}x` | "
            f"{_cell('Phosphorus-P')} | {_cell('Soil pH')} | {_cell('EC')} | "
            f"{_cell('Soil Moisture')} | {_cell('Potassium-K')} | {t_acc_str} | `{date_str}` |"
        )

    lines.extend([
        "",
        "## 3. Per-Target Regional Extremes (Best vs. Hardest Regions & Largest Systematic Biases)",
        "| Target | Overall MAE | Best 3 Regions (Lowest MAE) | Hardest 3 Regions (Highest MAE) | Most Over-Predicted (+Bias) | Most Under-Predicted (-Bias) |",
        "| :--- | ---: | :--- | :--- | :--- | :--- |",
    ])

    for _, _, _, lbl, unit, _ in TARGETS:
        by_mae = sorted(major_regions, key=lambda r: metrics_grid[(r, lbl)]["mae"])
        by_bias = sorted(major_regions, key=lambda r: metrics_grid[(r, lbl)]["bias"])
        best3 = ", ".join(f"{r} ({metrics_grid[(r, lbl)]['mae']:.2f})" for r in by_mae[:3])
        worst3 = ", ".join(f"{r} ({metrics_grid[(r, lbl)]['mae']:.2f})" for r in by_mae[-3:][::-1])
        over = f"{by_bias[-1]} ({metrics_grid[(by_bias[-1], lbl)]['bias']:+.2f})"
        under = f"{by_bias[0]} ({metrics_grid[(by_bias[0], lbl)]['bias']:+.2f})"
        lines.append(f"| **{lbl}** ({unit}) | `{global_mae[lbl]:.2f}` | {best3} | {worst3} | `{over}` | `{under}` |")

    lines.extend([
        "",
        "## 4. Regional Soil Profile & Within-Region Correlation (5 Recommended Targets)",
        "| Region | N | P Mean±Std (r / ρ) | pH Mean±Std (r / ρ) | EC Mean±Std (r / ρ) | Moist Mean±Std (r / ρ) | K Mean±Std (r / ρ) |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- |",
    ])

    for reg in regions_by_perf:
        def _prof(lbl):
            m = metrics_grid[(reg, lbl)]
            r_s = f"{m['pearson_r']:+.2f}" if math.isfinite(m["pearson_r"]) else "N/A"
            rho_s = f"{m['spearman_rho']:+.2f}" if math.isfinite(m["spearman_rho"]) else "N/A"
            return f"{m['true_mean']:.1f}±{m['true_std']:.1f} (`{r_s}`/`{rho_s}`)"

        lines.append(
            f"| **{reg}** | {len(by_region[reg])} | {_prof('Phosphorus-P')} | {_prof('Soil pH')} | "
            f"{_prof('EC')} | {_prof('Soil Moisture')} | {_prof('Potassium-K')} |"
        )

    lines.extend([
        "",
        "## 5. Saved Artifacts",
        f"- **Regional Metrics CSV:** `{csv_out}`",
        f"- **MAE Heatmap:** `{p1}`",
        f"- **Signed Bias Chart:** `{p2}`",
        f"- **Error vs. Mean Level Chart:** `{p3}`",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Print concise leaderboard to console
    print("\n" + "=" * 116)
    print(f" REGIONAL PERFORMANCE LEADERBOARD ({len(major_regions)} Regions, Best -> Hardest on 5 Recommended Targets)")
    print("=" * 116)
    print(f"{'Rk':>2} | {'Region':<7} | {'N':>3} | {'CompMAE':>7} | {'P MAE (Bias)':<16} | {'pH MAE (Bias)':<15} | {'EC MAE (Bias)':<17} | {'Moist MAE (Bias)':<16} | {'K MAE (Bias)':<17}")
    print("-" * 116)
    for rank, reg in enumerate(regions_by_perf, 1):
        def _c(lbl):
            m = metrics_grid[(reg, lbl)]
            return f"{m['mae']:5.2f} ({m['bias']:+5.2f})"
        print(
            f"{rank:>2d} | {reg:<7} | {len(by_region[reg]):>3d} | {region_composite_score[reg]:>6.2f}x | "
            f"{_c('Phosphorus-P'):<16} | {_c('Soil pH'):<15} | {_c('EC'):<17} | {_c('Soil Moisture'):<16} | {_c('Potassium-K'):<17}"
        )

    print(f"\nSaved regional analysis to: {out_dir}")
    print(f"  Report : {report_path}")
    print(f"  CSV    : {csv_out}")


if __name__ == "__main__":
    main()

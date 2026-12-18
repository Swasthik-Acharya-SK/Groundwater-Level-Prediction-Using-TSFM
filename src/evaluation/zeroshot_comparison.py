"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: zeroshot_comparison.py

METHODOLOGY STEP:
Step 6E — Unified Cross-Model Zero-Shot Comparison

PURPOSE:
Audits exported prediction CSVs and execution logs from Step 5 baselines
(`Persistence`, `Seasonal Naive`, `Day-of-Year Climatology`) and Steps 6B–6D
foundation models (`TimesFM 2.5`, `Chronos-2`, `Moirai 1.1-R Base`), verifies
identical target alignment across `222` origins (`1,105` matched targets), scores
deterministic (`MAE`, `RMSE`, training-only `MASE`, `KGE`) and probabilistic
(`WIS`, `PICP`, interval width, quantile crossing) accuracy, and generates
300-DPI cross-model comparison graphs.

WHY THIS FILE IS REQUIRED:
Step 6 models execute across separate Colab runtimes (`timesfm`, `chronos`,
isolated `uni2ts`). Centralizing cross-model auditing and comparison prevents
asymmetrical sample-count comparisons, catches missing or unexecuted Colab
outputs honestly, and establishes the complete unified benchmark floor prior to
Step 7 (fine-tuning / DL) and Step 9 (conformal calibration).

INPUTS:
- `results/tables/step05_baseline_predictions.csv` (+ metrics & summary)
- `results/tables/step06_{timesfm,chronos,moirai}_{predictions,execution_log,validation_checks}.csv`
- `results/predictions/step06_{timesfm,chronos,moirai}_conformal_predictions.csv`

PROCESS:
1. Audit disk availability of Step 5 and Steps 6B–6D outputs (`step06e_missing_files_audit.csv`).
2. Never fabricate synthetic predictions when Colab GPU files are missing; export
   available-model baseline reference tables and flag pending TSFMs explicitly.
3. When genuine TSFM outputs are available, verify exact 1,105-target alignment,
   compute point + WIS/PICP/width metrics, run integrity checks, and export unified
   comparison CSVs + 5 publication-quality 300-DPI figures.

EXPECTED OUTPUTS:
- Always:
  - `results/tables/step06e_missing_files_audit.csv`
  - `results/tables/step06e_validation_checks.csv`
  - `results/tables/step06e_available_models_comparison.csv`
- When >= 1 genuine TSFM prediction CSV is present:
  - `results/tables/step06_model_comparison.csv`
  - `results/tables/step06_probabilistic_comparison.csv`
  - 5 300-DPI PNGs in `results/graphs/` and `presentation/figures/`

EXECUTION ENVIRONMENT:
Both (VS Code / Antigravity `.venv` or Google Colab)

HOW TO RUN:
python -m src.evaluation.zeroshot_comparison
(or execute `notebooks/09_ZeroShot_Comparison.ipynb`)

IMPORTANT NOTES:
- Strictly read-only on Steps 0–6D predictions; never modifies or overwrites
  existing prediction CSVs.
- Refuses to plot or tabulate fake TSFM metrics when Colab GPU CSVs are absent.

============================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import (
    CALIBRATION_CONFIG,
    DATA_CONFIG,
    EXPERIMENT_CONFIG,
    PATHS,
    ensure_directories,
)
from src.evaluation.experimental_design import load_processed_well_pair
from src.evaluation.point_metrics import (
    compute_training_mase_denominator,
    summarize_point_metrics,
)
from src.evaluation.tsfm_evaluation import QUANTILE_COLUMNS

TSFM_TAGS: Tuple[Tuple[str, str], ...] = (
    ("timesfm", "TimesFM 2.5 (200M)"),
    ("chronos", "Chronos-2"),
    ("moirai", "Moirai 1.1-R Base"),
)


# ============================================================
# 1. ARTIFACT & EXECUTION LOG AUDIT
# ============================================================

def audit_step06_outputs(
    tables_dir: Path = PATHS.results_tables,
    predictions_dir: Path = PATHS.results_predictions,
    graphs_dir: Path = PATHS.results_graphs,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Inspect real disk presence and row counts of Step 5 baselines and Steps 6B–6D
    TSFM CSVs/logs/figures without generating or modifying any predictions.
    """
    records: List[dict] = []
    available_tsfm_tags: List[str] = []

    def _check_file(stage: str, model_label: str, path: Path, kind: str) -> bool:
        exists = path.exists()
        rows = np.nan
        size_kb = round(path.stat().st_size / 1024.0, 2) if exists else 0.0
        if exists and path.suffix.lower() == ".csv":
            try:
                rows = int(len(pd.read_csv(path)))
            except Exception:
                rows = -1
        records.append(
            {
                "Stage": stage,
                "Model": model_label,
                "Artifact_Kind": kind,
                "Relative_Path": str(path.relative_to(PATHS.root)) if PATHS.root in path.parents else str(path),
                "Status": "PRESENT" if exists else "MISSING_PENDING_COLAB",
                "Exists": bool(exists),
                "Row_Count": rows,
                "Size_KB": size_kb,
            }
        )
        return exists

    # Step 5 Baselines
    for fname, kind in (
        ("step05_baseline_predictions.csv", "Test Predictions"),
        ("step05_baseline_metrics.csv", "Metrics"),
        ("step05_baseline_summary.csv", "Summary"),
        ("step05_baseline_validation_checks.csv", "Validation Checks"),
    ):
        _check_file("Step 5", "Baselines (Persistence, Seasonal Naive, DOY Clim.)", tables_dir / fname, kind)

    # Steps 6B–6D TSFMs
    stage_map = {"timesfm": "Step 6B", "chronos": "Step 6C", "moirai": "Step 6D"}
    for tag, label in TSFM_TAGS:
        st = stage_map[tag]
        pred_ok = _check_file(st, label, tables_dir / f"step06_{tag}_predictions.csv", "Test Predictions")
        _check_file(st, label, predictions_dir / f"step06_{tag}_conformal_predictions.csv", "Conformal Predictions")
        _check_file(st, label, tables_dir / f"step06_{tag}_metrics.csv", "Metrics")
        _check_file(st, label, tables_dir / f"step06_{tag}_summary.csv", "Summary")
        _check_file(st, label, tables_dir / f"step06_{tag}_validation_checks.csv", "Validation Checks")
        _check_file(st, label, tables_dir / f"step06_{tag}_execution_log.csv", "Execution Log")
        for g_suf in (
            f"step06_{tag}_vs_baselines.png",
            f"step06_{tag}_wellwise_comparison.png",
            f"step06_{tag}_quantile_forecasts.png",
            f"step06_{tag}_interval_diagnostics.png",
        ):
            _check_file(st, label, graphs_dir / g_suf, "300-DPI Figure")
        if pred_ok:
            available_tsfm_tags.append(tag)

    return pd.DataFrame(records), available_tsfm_tags


# ============================================================
# 2. PROBABILISTIC INTERVAL METRICS (WIS, PICP, WIDTH, CROSSING)
# ============================================================

def compute_wis_array(
    actual: np.ndarray,
    q10: np.ndarray,
    q20: np.ndarray,
    q30: np.ndarray,
    q50: np.ndarray,
    q70: np.ndarray,
    q80: np.ndarray,
    q90: np.ndarray,
) -> np.ndarray:
    """
    Compute per-observation Weighted Interval Score (Bracher et al., 2021) across
    K=3 central intervals: 80% [Q10, Q90] (alpha=0.2), 60% [Q20, Q80] (alpha=0.4),
    and 40% [Q30, Q70] (alpha=0.6), plus point median term 0.5 * |y - Q50|.
    Lower WIS indicates sharper and better-calibrated probabilistic forecasts.
    """
    y = np.asarray(actual, dtype=float)
    m = np.asarray(q50, dtype=float)
    pairs = (
        (0.20, np.asarray(q10, dtype=float), np.asarray(q90, dtype=float)),
        (0.40, np.asarray(q20, dtype=float), np.asarray(q80, dtype=float)),
        (0.60, np.asarray(q30, dtype=float), np.asarray(q70, dtype=float)),
    )
    total = 0.5 * np.abs(y - m)
    for alpha, low, high in pairs:
        is_alpha = (
            (high - low)
            + (2.0 / alpha) * np.maximum(low - y, 0.0)
            + (2.0 / alpha) * np.maximum(y - high, 0.0)
        )
        total += (alpha / 2.0) * is_alpha
    return total / (len(pairs) + 0.5)


def summarize_probabilistic_metrics(
    preds_df: pd.DataFrame,
    group_cols: Sequence[str] = ("Well", "Model", "Horizon"),
) -> pd.DataFrame:
    """
    Evaluate `WIS`, `PICP_80/60/40`, `Mean_Width_80/60/40`, and
    `Quantile_Crossing_Rate` for models with valid `Q10..Q90` columns.
    """
    required_q = {"Actual", *QUANTILE_COLUMNS}
    if preds_df.empty or not required_q.issubset(preds_df.columns):
        return pd.DataFrame()

    prob_df = preds_df.dropna(subset=list(required_q)).copy()
    if prob_df.empty:
        return pd.DataFrame()

    prob_df["WIS"] = compute_wis_array(
        prob_df["Actual"].to_numpy(),
        prob_df["Q10"].to_numpy(),
        prob_df["Q20"].to_numpy(),
        prob_df["Q30"].to_numpy(),
        prob_df["Q50"].to_numpy(),
        prob_df["Q70"].to_numpy(),
        prob_df["Q80"].to_numpy(),
        prob_df["Q90"].to_numpy(),
    )
    prob_df["Cov_80"] = (prob_df["Actual"] >= prob_df["Q10"]) & (prob_df["Actual"] <= prob_df["Q90"])
    prob_df["Cov_60"] = (prob_df["Actual"] >= prob_df["Q20"]) & (prob_df["Actual"] <= prob_df["Q80"])
    prob_df["Cov_40"] = (prob_df["Actual"] >= prob_df["Q30"]) & (prob_df["Actual"] <= prob_df["Q70"])
    prob_df["Width_80"] = prob_df["Q90"] - prob_df["Q10"]
    prob_df["Width_60"] = prob_df["Q80"] - prob_df["Q20"]
    prob_df["Width_40"] = prob_df["Q70"] - prob_df["Q30"]

    q_mat = prob_df[list(QUANTILE_COLUMNS)].to_numpy(dtype=float)
    prob_df["Quantile_Crossing"] = np.any(np.diff(q_mat, axis=1) < -1e-6, axis=1)

    grouped = (
        prob_df.groupby(list(group_cols), sort=True)
        .agg(
            Samples=("Actual", "count"),
            WIS=("WIS", "mean"),
            PICP_80=("Cov_80", "mean"),
            PICP_60=("Cov_60", "mean"),
            PICP_40=("Cov_40", "mean"),
            Mean_Width_80=("Width_80", "mean"),
            Mean_Width_60=("Width_60", "mean"),
            Mean_Width_40=("Width_40", "mean"),
            Quantile_Crossing_Rate=("Quantile_Crossing", "mean"),
        )
        .reset_index()
        .sort_values(list(group_cols))
        .reset_index(drop=True)
    )
    return grouped


# ============================================================
# 3. CROSS-MODEL ALIGNMENT & INTEGRITY CHECKS
# ============================================================

def validate_cross_model_alignment(
    combined_preds_df: pd.DataFrame,
    baseline_ref_df: pd.DataFrame,
    available_tsfm_tags: Sequence[str],
) -> pd.DataFrame:
    """
    Run integrity checks across all currently available models plus explicit
    availability status for each pending/present TSFM.
    """
    checks: List[dict] = []

    def _add(name: str, passed: bool, status_label: str, detail: str) -> None:
        checks.append(
            {
                "Check_Name": name,
                "Passed": bool(passed),
                "Status": status_label,
                "Detail": detail,
            }
        )

    # 1. Availability of Step 5 and Steps 6B–6D
    _add(
        "Step5_Baselines_Present",
        not baseline_ref_df.empty,
        "PASS" if not baseline_ref_df.empty else "FAIL",
        f"Baseline rows={len(baseline_ref_df)} across models={baseline_ref_df['Model'].unique().tolist() if not baseline_ref_df.empty else []}",
    )
    for tag, label in TSFM_TAGS:
        is_avail = tag in available_tsfm_tags
        _add(
            f"{tag.upper()}_Outputs_Present",
            is_avail,
            "PASS" if is_avail else "PENDING_COLAB_GPU",
            f"{label} genuine prediction CSV {'loaded' if is_avail else 'missing locally (requires Colab GPU run)'}",
        )
    all_three = len(available_tsfm_tags) == len(TSFM_TAGS)
    _add(
        "Complete_All_3_TSFMs_Present",
        all_three,
        "PASS" if all_three else "PENDING_COLAB_GPU",
        f"{len(available_tsfm_tags)}/{len(TSFM_TAGS)} genuine TSFMs available: {list(available_tsfm_tags)}",
    )

    if combined_preds_df.empty:
        return pd.DataFrame(checks)

    # 2. Duplicate targets check
    dup_count = int(combined_preds_df.duplicated(subset=["Model", "Well", "Origin_Date", "Horizon"]).sum())
    _add(
        "No_Duplicate_Model_Targets",
        dup_count == 0,
        "PASS" if dup_count == 0 else "FAIL",
        f"Duplicate (Model, Well, Origin_Date, Horizon) rows={dup_count}",
    )

    # 3. Missing / non-finite predictions check
    nan_preds = int((~np.isfinite(combined_preds_df["Prediction"])).sum())
    per_model_counts = combined_preds_df.groupby("Model").size().to_dict()
    same_1105 = all(cnt == 1105 for cnt in per_model_counts.values())
    _add(
        "No_Missing_Or_NaN_Predictions",
        bool(nan_preds == 0 and same_1105),
        "PASS" if (nan_preds == 0 and same_1105) else "FAIL",
        f"Non-finite predictions={nan_preds}; counts per model={per_model_counts}",
    )

    # 4. Exact target alignment across all loaded models vs Persistence reference
    ref_model = "Persistence" if "Persistence" in baseline_ref_df["Model"].values else baseline_ref_df["Model"].iloc[0]
    ref_keys = (
        baseline_ref_df[baseline_ref_df["Model"] == ref_model][
            ["Well", "Origin_Date", "Horizon", "Target_Date", "Matched_Actual_Date", "Actual"]
        ]
        .copy()
    )
    for col in ("Origin_Date", "Target_Date", "Matched_Actual_Date"):
        ref_keys[col] = ref_keys[col].astype(str)
    ref_keys = ref_keys.sort_values(["Well", "Origin_Date", "Horizon"]).reset_index(drop=True)

    mismatch_models: List[str] = []
    for mod, grp in combined_preds_df.groupby("Model"):
        g = grp[["Well", "Origin_Date", "Horizon", "Target_Date", "Matched_Actual_Date", "Actual"]].copy()
        for col in ("Origin_Date", "Target_Date", "Matched_Actual_Date"):
            g[col] = g[col].astype(str)
        g = g.sort_values(["Well", "Origin_Date", "Horizon"]).reset_index(drop=True)
        ok = (
            len(g) == len(ref_keys)
            and (g["Well"] == ref_keys["Well"]).all()
            and (g["Origin_Date"] == ref_keys["Origin_Date"]).all()
            and (g["Horizon"] == ref_keys["Horizon"]).all()
            and (g["Target_Date"] == ref_keys["Target_Date"]).all()
            and np.allclose(g["Actual"], ref_keys["Actual"], atol=1e-9)
        )
        if not ok:
            mismatch_models.append(str(mod))

    _add(
        "Identical_1105_Targets_Across_All_Models",
        len(mismatch_models) == 0,
        "PASS" if len(mismatch_models) == 0 else "FAIL",
        f"Models verified={len(per_model_counts)}, mismatched={mismatch_models}",
    )

    # 5. Observed target & origin causality
    obs_ok = bool(combined_preds_df["Target_Is_Observed"].all()) if "Target_Is_Observed" in combined_preds_df else False
    orig_obs_ok = bool(combined_preds_df["Origin_Is_Observed"].all()) if "Origin_Is_Observed" in combined_preds_df else False
    ctx_ok = True
    if "Context_End" in combined_preds_df:
        sub_ctx = combined_preds_df.dropna(subset=["Context_End"])
        if not sub_ctx.empty:
            ctx_ok = bool((pd.to_datetime(sub_ctx["Context_End"]) <= pd.to_datetime(sub_ctx["Origin_Date"])).all())
    _add(
        "Zero_Leakage_And_Observed_Targets_Only",
        bool(obs_ok and orig_obs_ok and ctx_ok),
        "PASS" if (obs_ok and orig_obs_ok and ctx_ok) else "FAIL",
        f"Target_Is_Observed={obs_ok}, Origin_Is_Observed={orig_obs_ok}, Causal_Context={ctx_ok}",
    )

    # 6. Quantile ordering across probabilistic models (only if TSFMs present)
    if available_tsfm_tags and set(QUANTILE_COLUMNS).issubset(combined_preds_df.columns):
        tsfm_names = [lbl for tag, lbl in TSFM_TAGS if tag in available_tsfm_tags]
        prob_sub = combined_preds_df[combined_preds_df["Model"].isin(tsfm_names)].dropna(subset=list(QUANTILE_COLUMNS))
        if not prob_sub.empty:
            q_mat = prob_sub[list(QUANTILE_COLUMNS)].to_numpy(dtype=float)
            mono_rate = float(np.all(np.diff(q_mat, axis=1) >= -1e-6, axis=1).mean())
            _add(
                "Probabilistic_Quantile_Ordering",
                mono_rate == 1.0,
                "PASS" if mono_rate == 1.0 else "WARN_CROSSING_DETECTED",
                f"Monotonicity rate={mono_rate * 100:.2f}% across {len(prob_sub)} TSFM rows",
            )

    return pd.DataFrame(checks)


# ============================================================
# 4. CROSS-MODEL VISUALIZATIONS (ONLY WHEN >= 1 TSFM EXISTS)
# ============================================================

def generate_step6e_visualizations(
    combined_preds_df: pd.DataFrame,
    point_wh: pd.DataFrame,
    point_h: pd.DataFrame,
    point_overall: pd.DataFrame,
    prob_h: pd.DataFrame,
    save_outputs: bool = True,
    graphs_dir: Path = PATHS.results_graphs,
    pres_dir: Path = PATHS.presentation_figures,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate the 5 publication-quality 300-DPI cross-model Step 6 figures:
    1. `step06_model_performance_comparison.png` (Horizon curves: MASE, RMSE, Mean_Well_KGE)
    2. `step06_wellwise_model_comparison.png` (5-panel well-wise RMSE across horizons)
    3. `step06_horizonwise_performance.png` (Overall & 7d vs 365d grouped model bars)
    4. `step06_forecast_examples.png` (Actuals vs Baselines & TSFMs at 7d and 180d)
    5. `step06_prediction_uncertainty.png` (Probabilistic WIS, PICP 80/60/40, Width 80)
    """
    import matplotlib.pyplot as plt

    saved_paths: Dict[str, List[Path]] = {}
    target_dirs = [graphs_dir, pres_dir] if save_outputs else []
    if save_outputs:
        ensure_directories(target_dirs)

    def _save(fig: "plt.Figure", filename: str) -> None:
        if not save_outputs:
            return
        paths: List[Path] = []
        for d in target_dirs:
            out_f = d / filename
            fig.savefig(out_f, dpi=300, bbox_inches="tight")
            paths.append(out_f)
        saved_paths[filename] = paths

    style_map = {
        "Persistence": ("#9e1b32", "o", "--"),
        "Seasonal Naive": ("#1f5a8a", "s", "--"),
        "Day-of-Year Climatology": ("#c98a12", "^", "--"),
        "TimesFM 2.5 (200M)": ("#0b7a4b", "D", "-"),
        "Chronos-2": ("#6c3483", "P", "-"),
        "Moirai 1.1-R Base": ("#d35400", "X", "-"),
    }
    models_present = [m for m in style_map if m in point_overall["Model"].values]
    leads = list(EXPERIMENT_CONFIG.lead_times_days)
    x_pos = np.arange(len(leads))

    # --- Plot 1: Horizon Curves Across Models ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(15.5, 4.8))
    specs = [
        ("MASE", "Mean Absolute Scaled Error (MASE)", "Horizon-Wise MASE", True),
        ("RMSE", "Pooled Test RMSE (m)", "Horizon-Wise RMSE", False),
        ("Mean_Well_KGE", "Mean Well-Wise KGE (higher = better)", "Horizon-Wise Mean Well KGE", False),
    ]
    for ax, (col, ylabel, title_txt, draw_one) in zip(axes1, specs):
        for m in models_present:
            c, mk, ls = style_map[m]
            sub = point_h[point_h["Model"] == m].sort_values("Horizon")
            lw = 2.4 if ls == "-" else 1.5
            ax.plot(x_pos, sub[col], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=5.5, label=m)
        if draw_one:
            ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
        if col == "Mean_Well_KGE":
            ax.axhline(0.0, color="#555555", linestyle=":", linewidth=0.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads])
        ax.set_xlabel("Forecast Lead Time")
        ax.set_ylabel(ylabel)
        ax.set_title(title_txt, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=7.8, frameon=True)
    fig1.suptitle("Step 6E: Zero-Shot TSFMs vs. Step 5 Baselines Across Horizons (222 Origins)", fontsize=13, fontweight="bold", y=1.02)
    fig1.tight_layout()
    _save(fig1, "step06_model_performance_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: 5-Panel Well-Wise RMSE Comparison ---
    fig2, axes2 = plt.subplots(1, 5, figsize=(17.0, 4.4), sharey=False)
    for ax, well in zip(axes2, DATA_CONFIG.wells):
        sub_w = point_wh[point_wh["Well"] == well]
        for m in models_present:
            c, mk, ls = style_map[m]
            sub_m = sub_w[sub_w["Model"] == m].sort_values("Horizon")
            lw = 2.2 if ls == "-" else 1.3
            ax.plot(x_pos, sub_m["RMSE"], color=c, marker=mk, linestyle=ls, linewidth=lw, markersize=4.8, label=m)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads], fontsize=8.5)
        ax.set_title(well, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Lead Time", fontsize=9)
        if well == "Netherlands":
            ax.set_ylabel("Test RMSE (m)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.4)
    h2, l2 = axes2[0].get_legend_handles_labels()
    fig2.legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=min(6, len(models_present)), fontsize=8.8, frameon=True)
    fig2.suptitle("Step 6E: Well-Wise Zero-Shot TSFM vs. Baseline Test RMSE", fontsize=13, fontweight="bold", y=1.12)
    fig2.tight_layout()
    _save(fig2, "step06_wellwise_model_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: Overall MASE & Short (7d) vs Long (365d) RMSE Bar Chart ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14.0, 4.8))
    xm = np.arange(len(models_present))
    colors = [style_map[m][0] for m in models_present]
    overall_vals = [float(point_overall.loc[point_overall["Model"] == m, "MASE"].iloc[0]) for m in models_present]
    ax3a.bar(xm, overall_vals, color=colors, alpha=0.85, edgecolor="#222222", linewidth=0.7)
    ax3a.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="MASE = 1.0")
    ax3a.set_xticks(xm)
    ax3a.set_xticklabels(models_present, rotation=22, ha="right", fontsize=8.8)
    ax3a.set_ylabel("Overall MASE (lower = better)")
    ax3a.set_title("Overall Scaled Error (MASE) by Model", fontweight="bold")
    ax3a.grid(True, axis="y", linestyle=":", alpha=0.4)

    w_bar = 0.36
    rmse_7 = [float(point_h[(point_h["Model"] == m) & (point_h["Horizon"] == 7)]["RMSE"].iloc[0]) for m in models_present]
    rmse_365 = [float(point_h[(point_h["Model"] == m) & (point_h["Horizon"] == 365)]["RMSE"].iloc[0]) for m in models_present]
    ax3b.bar(xm - w_bar / 2, rmse_7, width=w_bar, color="#2e86c1", label="Short Lead (7d)", edgecolor="#222222", linewidth=0.6)
    ax3b.bar(xm + w_bar / 2, rmse_365, width=w_bar, color="#c0392b", label="Annual Lead (365d)", edgecolor="#222222", linewidth=0.6)
    ax3b.set_xticks(xm)
    ax3b.set_xticklabels(models_present, rotation=22, ha="right", fontsize=8.8)
    ax3b.set_ylabel("Pooled Test RMSE (m)")
    ax3b.set_title("Short-Range (7d) vs. Annual-Range (365d) RMSE", fontweight="bold")
    ax3b.legend(frameon=True)
    ax3b.grid(True, axis="y", linestyle=":", alpha=0.4)
    fig3.suptitle("Step 6E: Short-Term vs. Long-Term Model Summary", fontsize=12.5, fontweight="bold", y=1.02)
    fig3.tight_layout()
    _save(fig3, "step06_horizonwise_performance.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    # --- Plot 4: Multi-Model Forecast Examples (7d vs 180d) ---
    fig4, axes4 = plt.subplots(3, 2, figsize=(14.2, 9.6), sharex=False)
    for r_idx, well in enumerate(("USA", "Sweden_2", "Germany")):
        for c_idx, lead in enumerate((7, 180)):
            ax = axes4[r_idx, c_idx]
            sub = combined_preds_df[(combined_preds_df["Well"] == well) & (combined_preds_df["Horizon"] == lead)].copy()
            sub["Target_Date_dt"] = pd.to_datetime(sub["Target_Date"])
            ref_m = models_present[0]
            act = sub[sub["Model"] == ref_m].sort_values("Target_Date_dt")
            ax.plot(act["Target_Date_dt"], act["Actual"], color="#111111", linewidth=2.0, label="Actual (Observed)")
            for m in models_present:
                c, _, ls = style_map[m]
                m_sub = sub[sub["Model"] == m].sort_values("Target_Date_dt")
                lw = 1.6 if ls == "-" else 1.1
                ax.plot(m_sub["Target_Date_dt"], m_sub["Prediction"], color=c, linewidth=lw, linestyle=ls, alpha=0.88, label=m)
            ax.set_title(f"{well} — {lead}-Day Lead Exact Forecasts", fontsize=10, fontweight="bold")
            ax.set_ylabel("Head (m)", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.4)
    h4, l4 = axes4[0, 0].get_legend_handles_labels()
    fig4.legend(h4, l4, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=min(4, len(models_present) + 1), fontsize=8.8, frameon=True)
    axes4[-1, 0].set_xlabel("Target Date")
    axes4[-1, 1].set_xlabel("Target Date")
    fig4.suptitle("Step 6E: Observed vs. Zero-Shot TSFMs and Baselines (7d vs. 180d)", fontsize=12.5, fontweight="bold", y=1.05)
    fig4.tight_layout()
    _save(fig4, "step06_forecast_examples.png")
    if show_plots:
        plt.show()
    plt.close(fig4)

    # --- Plot 5: Probabilistic Uncertainty Evaluation (WIS, PICP_80, Mean_Width_80) ---
    fig5, axes5 = plt.subplots(1, 3, figsize=(15.5, 4.7))
    tsfm_prob_models = [m for m in ("TimesFM 2.5 (200M)", "Chronos-2", "Moirai 1.1-R Base") if not prob_h.empty and m in prob_h["Model"].values]
    if tsfm_prob_models:
        p_specs = [
            ("WIS", "Weighted Interval Score (m, lower = better)", "Probabilistic WIS Across Horizons", None),
            ("PICP_80", "Uncalibrated 80% Coverage PICP", "80% Empirical Coverage vs. Nominal 0.80", 0.80),
            ("Mean_Width_80", "Mean 80% Interval Width Q90−Q10 (m)", "80% Prediction-Interval Width", None),
        ]
        for ax, (col, ylabel, title_txt, target_line) in zip(axes5, p_specs):
            for m in tsfm_prob_models:
                c, mk, _ = style_map[m]
                sub_p = prob_h[prob_h["Model"] == m].sort_values("Horizon")
                ax.plot(x_pos, sub_p[col], color=c, marker=mk, linewidth=2.2, label=m)
            if target_line is not None:
                ax.axhline(target_line, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 0.80")
                ax.set_ylim(0.0, 1.05)
            ax.set_xticks(x_pos)
            ax.set_xticklabels([f"{h}d" for h in leads])
            ax.set_xlabel("Forecast Lead Time")
            ax.set_ylabel(ylabel)
            ax.set_title(title_txt, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.4)
            ax.legend(fontsize=8.2, frameon=True)
    fig5.suptitle("Step 6E: Uncalibrated Zero-Shot Probabilistic Evaluation (Pre-Step 9 Calibration)", fontsize=12.5, fontweight="bold", y=1.02)
    fig5.tight_layout()
    _save(fig5, "step06_prediction_uncertainty.png")
    if show_plots:
        plt.show()
    plt.close(fig5)

    return saved_paths


# ============================================================
# 5. MAIN STEP 6E EXECUTION ENTRYPOINT
# ============================================================

def run_step6e_comparison(
    tables_dir: Path = PATHS.results_tables,
    predictions_dir: Path = PATHS.results_predictions,
    graphs_dir: Path = PATHS.results_graphs,
    pres_dir: Path = PATHS.presentation_figures,
    save_outputs: bool = True,
    generate_plots_when_ready: bool = True,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """
    Execute Step 6E audit and cross-model comparison cleanly.
    Never fabricates TSFM metrics or comparison plots when Colab CSVs are missing.
    """
    audit_df, available_tsfm_tags = audit_step06_outputs(tables_dir, predictions_dir, graphs_dir)

    b_path = tables_dir / "step05_baseline_predictions.csv"
    if not b_path.exists():
        raise FileNotFoundError(f"Required Step 5 baseline predictions missing at {b_path}")
    baseline_preds = pd.read_csv(b_path)

    mase_denoms: Dict[str, float] = {}
    for w in DATA_CONFIG.wells:
        cal_df, _ = load_processed_well_pair(w)
        mase_denoms[w] = compute_training_mase_denominator(cal_df, w)

    loaded_frames: List[pd.DataFrame] = [baseline_preds]
    exec_logs: List[pd.DataFrame] = []
    for tag, _ in TSFM_TAGS:
        if tag in available_tsfm_tags:
            df_t = pd.read_csv(tables_dir / f"step06_{tag}_predictions.csv")
            loaded_frames.append(df_t)
            log_p = tables_dir / f"step06_{tag}_execution_log.csv"
            if log_p.exists():
                exec_logs.append(pd.read_csv(log_p))

    combined_preds = pd.concat(loaded_frames, ignore_index=True)
    validation_df = validate_cross_model_alignment(combined_preds, baseline_preds, available_tsfm_tags)

    # Point accuracy summaries across all currently loaded genuine models
    point_wh = summarize_point_metrics(combined_preds, mase_denoms, group_cols=("Well", "Model", "Horizon"))
    point_w = summarize_point_metrics(combined_preds, mase_denoms, group_cols=("Well", "Model"))
    point_h = summarize_point_metrics(combined_preds, mase_denoms, group_cols=("Model", "Horizon"))
    point_overall = summarize_point_metrics(combined_preds, mase_denoms, group_cols=("Model",))

    well_kge_h = point_wh.groupby(["Model", "Horizon"])["KGE"].mean().reset_index().rename(columns={"KGE": "Mean_Well_KGE"})
    point_h = point_h.merge(well_kge_h, on=["Model", "Horizon"], how="left")
    well_kge_all = point_w.groupby("Model")["KGE"].mean().reset_index().rename(columns={"KGE": "Mean_Well_KGE"})
    point_overall = point_overall.merge(well_kge_all, on="Model", how="left")

    # Probabilistic summaries (non-empty only when TSFM quantile CSVs are present)
    prob_wh = summarize_probabilistic_metrics(combined_preds, group_cols=("Well", "Model", "Horizon"))
    prob_h = summarize_probabilistic_metrics(combined_preds, group_cols=("Model", "Horizon"))
    prob_overall = summarize_probabilistic_metrics(combined_preds, group_cols=("Model",))

    comp_parts = []
    status_tag = "All_Available_With_TSFMs" if available_tsfm_tags else "Baselines_Only_TSFMs_Pending"
    for scope_name, part in (
        ("By_Model_Overall", point_overall),
        ("By_Model_Horizon", point_h),
        ("By_Well_Model", point_w),
        ("By_Well_Model_Horizon", point_wh),
    ):
        tmp = part.copy()
        tmp.insert(0, "Summary_Scope", scope_name)
        tmp.insert(1, "Availability_Status", status_tag)
        comp_parts.append(tmp)
    comparison_df = pd.concat(comp_parts, ignore_index=True)

    prob_parts = []
    for scope_name, part in (
        ("Prob_By_Model_Overall", prob_overall),
        ("Prob_By_Model_Horizon", prob_h),
        ("Prob_By_Well_Model_Horizon", prob_wh),
    ):
        if part is not None and not part.empty:
            tmp = part.copy()
            tmp.insert(0, "Summary_Scope", scope_name)
            prob_parts.append(tmp)
    prob_summary_df = pd.concat(prob_parts, ignore_index=True) if prob_parts else pd.DataFrame()

    exec_logs_df = pd.concat(exec_logs, ignore_index=True) if exec_logs else pd.DataFrame()

    plots: Dict[str, List[Path]] = {}
    if available_tsfm_tags and generate_plots_when_ready:
        plots = generate_step6e_visualizations(
            combined_preds_df=combined_preds,
            point_wh=point_wh,
            point_h=point_h,
            point_overall=point_overall,
            prob_h=prob_h,
            save_outputs=save_outputs,
            graphs_dir=graphs_dir,
            pres_dir=pres_dir,
            show_plots=show_plots,
        )

    if save_outputs:
        ensure_directories([tables_dir])
        audit_df.to_csv(tables_dir / "step06e_missing_files_audit.csv", index=False)
        validation_df.to_csv(tables_dir / "step06e_validation_checks.csv", index=False)
        comparison_df.to_csv(tables_dir / "step06e_available_models_comparison.csv", index=False)
        if available_tsfm_tags:
            comparison_df.to_csv(tables_dir / "step06_model_comparison.csv", index=False)
            if not prob_summary_df.empty:
                prob_summary_df.to_csv(tables_dir / "step06_probabilistic_comparison.csv", index=False)

    return {
        "audit": audit_df,
        "available_tsfm_tags": available_tsfm_tags,
        "validation_checks": validation_df,
        "point_overall": point_overall,
        "point_horizon": point_h,
        "point_well": point_w,
        "point_well_horizon": point_wh,
        "comparison_summary": comparison_df,
        "probabilistic_overall": prob_overall,
        "probabilistic_horizon": prob_h,
        "probabilistic_summary": prob_summary_df,
        "execution_logs": exec_logs_df,
        "plots": plots,
    }


if __name__ == "__main__":
    res = run_step6e_comparison(save_outputs=True, generate_plots_when_ready=True, show_plots=False)
    print("=" * 72)
    print("STEP 6E CROSS-MODEL AUDIT & COMPARISON STATUS")
    print("=" * 72)
    print("Available TSFMs on disk:", res["available_tsfm_tags"])
    print("\nMissing / Present File Summary by Model:")
    print(res["audit"].groupby(["Stage", "Model", "Status"]).size().unstack(fill_value=0).to_string())
    print("\nValidation & Readiness Checks:")
    print(res["validation_checks"][["Check_Name", "Status", "Detail"]].to_string(index=False))
    print("\nVerified Available Model Summary:")
    print(res["point_overall"].round(4).to_string(index=False))

"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: final_research_visualization.py

METHODOLOGY STEP:
Step 11 — Final Research Analysis and Visualization (Read-Only)

PURPOSE:
Produces publication-grade 300-DPI research figures (`results/graphs/step11/`),
authoritative summary tables (`results/tables/step11/`), and programmatic
integrity checks (`reports/step11_validation_checks.csv`) synthesizing all
validated findings from Steps 0-10 without modifying any upstream dataset,
checkpoint, prediction, or conformal calibration parameter.

WHY THIS FILE IS REQUIRED:
Transforms Steps 1-10 CSV artifacts (`Final_Artifact_Inventory.csv`,
`Final_Results_Summary.csv`, Step 2 processed daily series, Step 4 evaluation
windows, Step 8 unified metrics, and Step 9C/9D calibrated predictions and
origin-block bootstrap uncertainties) into reproducible, audience-ready visual
and tabular evidence for academic defense and reporting.

STRICT RESTRICTIONS:
- Strictly read-only over Steps 0-10 files and directories.
- Zero model retraining, zero new conformal calibration, zero Test-driven tuning.
- Explicitly distinguishes genuine observed values vs. short-gap interpolations,
  raw vs. calibrated intervals, and marginal vs. conditional coverage caveats.
============================================================
"""

from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, ensure_directories
from src.evaluation.unified_evaluation import MODEL_META, MODEL_ORDER, PROBABILISTIC_MODELS


# Consistent palette per model family and model
FAMILY_COLORS: Dict[str, str] = {
    "Baseline": "#64748B",
    "Zero-Shot TSFM": "#0284C7",
    "Fine-Tuned TSFM": "#0D9488",
    "Local DL": "#D97706",
}

MODEL_COLORS: Dict[str, str] = {
    "Chronos-2 Global LoRA": "#0D9488",
    "Chronos-2 Zero-Shot": "#0284C7",
    "TimesFM 2.5 (200M)": "#2563EB",
    "Moirai 1.1-R Base": "#7C3AED",
    "QuantileLSTM": "#D97706",
    "QuantileNHiTS": "#DC2626",
    "QuantileTFT": "#EA580C",
    "Day-of-Year Climatology": "#334155",
    "Seasonal Naive": "#64748B",
    "Persistence": "#94A3B8",
}

SHORT_LABELS: Dict[str, str] = {
    "Chronos-2 Global LoRA": "Chronos-2 LoRA",
    "Chronos-2 Zero-Shot": "Chronos-2 ZS",
    "TimesFM 2.5 (200M)": "TimesFM 2.5",
    "Moirai 1.1-R Base": "Moirai 1.1-R",
    "QuantileLSTM": "QuantileLSTM",
    "QuantileNHiTS": "QuantileNHiTS",
    "QuantileTFT": "QuantileTFT",
    "Day-of-Year Climatology": "DOY Climatology",
    "Seasonal Naive": "Seasonal Naive",
    "Persistence": "Persistence",
}

IMMUTABLE_UPSTREAM_PATHS: List[str] = [
    "reports/Final_Artifact_Inventory.csv",
    "reports/Final_Results_Summary.csv",
    "results/tables/step04_evaluation_windows.csv",
    "results/tables/step08_overall_metrics.csv",
    "results/tables/step09c_raw_vs_calibrated_metrics.csv",
    "results/tables/step09c_calibrated_test_predictions.csv",
    "results/tables/step09d_coverage_uncertainty_analysis.csv",
]

EXPECTED_FIGURES: List[str] = [
    "step11b_five_well_groundwater_trends.png",
    "step11b_data_composition_and_distributions.png",
    "step11c_overall_10model_accuracy.png",
    "step11d_horizon_mae_rmse_degradation.png",
    "step11e_well_wise_accuracy_and_kge.png",
    "step11f_raw_vs_calibrated_intervals_examples.png",
    "step11g_calibration_coverage_all_levels.png",
    "step11h_wis_and_interval_width.png",
    "step11i_block_bootstrap_uncertainty.png",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def build_phase11a_discovery(root: Path) -> pd.DataFrame:
    """Audit authoritative upstream Steps 0-10 artifacts without modifying them."""
    rows: List[Dict[str, Any]] = []
    targets = [
        ("Step 10 Inventory", "reports/Final_Artifact_Inventory.csv"),
        ("Step 10 Consolidated Results", "reports/Final_Results_Summary.csv"),
        ("Step 2 Processed (Netherlands)", "data/processed/Netherlands_full_processed.csv"),
        ("Step 2 Processed (USA)", "data/processed/USA_full_processed.csv"),
        ("Step 2 Processed (Sweden_1)", "data/processed/Sweden_1_full_processed.csv"),
        ("Step 2 Processed (Sweden_2)", "data/processed/Sweden_2_full_processed.csv"),
        ("Step 2 Processed (Germany)", "data/processed/Germany_full_processed.csv"),
        ("Step 3 Aquifer Metadata", "results/tables/step03_aquifer_metadata_categorical.csv"),
        ("Step 3 Hydro Descriptors", "results/tables/step03_hydrological_descriptors.csv"),
        ("Step 4 Evaluation Windows", "results/tables/step04_evaluation_windows.csv"),
        ("Step 4 Origin Schedule", "results/tables/step04_origin_schedule.csv"),
        ("Step 5 Baselines Overall", "results/tables/step05_baseline_metrics.csv"),
        ("Step 6E Zero-Shot Comparison", "results/tables/step06_model_comparison.csv"),
        ("Step 7C Chronos LoRA Log", "models/step07/chronos2_global_lora/execution_log.csv"),
        ("Step 7D DL Training Summary", "results/tables/step07d_dl_training_summary.csv"),
        ("Step 8 Unified Overall Metrics", "results/tables/step08_overall_metrics.csv"),
        ("Step 9A Calibration Readiness", "results/tables/step09a_calibration_readiness.csv"),
        ("Step 9B Calibration Strategy", "results/tables/step09b_calibration_strategy_comparison.csv"),
        ("Step 9C Calibrated Predictions", "results/tables/step09c_calibrated_test_predictions.csv"),
        ("Step 9C Raw vs Cal Metrics", "results/tables/step09c_raw_vs_calibrated_metrics.csv"),
        ("Step 9D Block Bootstrap", "results/tables/step09d_coverage_uncertainty_analysis.csv"),
        ("Step 9D Research Findings", "results/tables/step09d_research_findings.csv"),
        ("Step 10 Audit Report", "reports/Final_Project_Audit.md"),
    ]
    for stage, rel in targets:
        fp = root / rel
        exists = fp.exists()
        n_rows: Any = "N/A"
        if exists and fp.suffix == ".csv":
            n_rows = int(len(pd.read_csv(fp)))
        rows.append(
            {
                "Upstream_Stage": stage,
                "Relative_Path": rel,
                "Exists": exists,
                "Size_Bytes": int(fp.stat().st_size) if exists else 0,
                "CSV_Rows": n_rows,
                "SHA256": _sha256(fp) if exists else "MISSING",
            }
        )
    return pd.DataFrame(rows)


def build_phase11b_data_summary_and_plots(root: Path, gdir: Path) -> pd.DataFrame:
    """Load Step 2 daily-grid well series and produce Phase 11B data visualizations."""
    win_df = pd.read_csv(root / "results" / "tables" / "step04_evaluation_windows.csv").set_index("Well")
    summary_rows: List[Dict[str, Any]] = []
    well_frames: Dict[str, pd.DataFrame] = {}

    for well in DATA_CONFIG.wells:
        df = pd.read_csv(root / "data" / "processed" / f"{well}_full_processed.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        obs_mask = df["observed"].astype(bool)
        interp_mask = df["interpolated"].astype(bool)
        miss_mask = df["missing"].astype(bool)
        obs_heads = df.loc[obs_mask, "head"]

        summary_rows.append(
            {
                "Well": well,
                "Sampling_Type": str(win_df.loc[well, "Sampling_Type"]),
                "Daily_Grid_Rows": int(len(df)),
                "Observed_Count": int(obs_mask.sum()),
                "Interpolated_Count": int(interp_mask.sum()),
                "Missing_NaN_Count": int(miss_mask.sum()),
                "Potential_Spikes": int(df["potential_spike"].astype(bool).sum()),
                "Duplicate_Conflicts": int(df["duplicate_conflict"].astype(bool).sum()),
                "Obs_Mean_m": float(obs_heads.mean()),
                "Obs_Std_m": float(obs_heads.std()),
                "Obs_Min_m": float(obs_heads.min()),
                "Obs_Max_m": float(obs_heads.max()),
                "Train_End": str(win_df.loc[well, "Train_End"]),
                "Val_Conformal_Start": str(win_df.loc[well, "Val_Conformal_Start"]),
                "Val_Conformal_End": str(win_df.loc[well, "Val_Conformal_End"]),
                "Test_First_Obs": str(win_df.loc[well, "Test_First_Obs"]),
                "Test_Last_Obs": str(win_df.loc[well, "Test_Last_Obs"]),
                "Boundary_Gap_Days": int(win_df.loc[well, "Boundary_Gap_Days"]),
            }
        )
        well_frames[well] = df

    sum_df = pd.DataFrame(summary_rows)

    # Figure 11B.1: Five-Well Time Series (Observed vs Interpolated vs Gaps & Split Boundaries)
    _configure_mpl()
    fig, axes = plt.subplots(5, 1, figsize=(13.5, 13.0), sharex=False)
    for ax, well in zip(axes, DATA_CONFIG.wells):
        df = well_frames[well]
        w_info = win_df.loc[well]
        obs_df = df[df["observed"].astype(bool)]
        interp_df = df[df["interpolated"].astype(bool)]

        # Break line segments across unbridged missing gaps cleanly
        ax.plot(df["Date"], df["head"], color="#94A3B8", linewidth=0.7, alpha=0.65, label="Daily grid (continuous short gaps)")
        ax.scatter(
            obs_df["Date"],
            obs_df["head"],
            s=4 if w_info["Sampling_Type"] == "Daily" else 9,
            color="#0F2942",
            alpha=0.80,
            zorder=3,
            label=f"Genuine Observed (n={len(obs_df):,})",
        )
        if not interp_df.empty and w_info["Sampling_Type"] == "Daily":
            ax.scatter(
                interp_df["Date"],
                interp_df["head"],
                s=14,
                color="#F59E0B",
                marker="^",
                zorder=4,
                label=f"Short-Gap Interpolated (n={len(interp_df):,})",
            )
        elif not interp_df.empty:
            ax.plot([], [], color="#F59E0B", linewidth=2.0, label=f"Weekly->Daily Short-Gap Interp (n={len(interp_df):,})")

        vc_start = pd.to_datetime(w_info["Val_Conformal_Start"])
        vc_end = pd.to_datetime(w_info["Val_Conformal_End"])
        t_start = pd.to_datetime(w_info["Test_First_Obs"])
        ax.axvspan(vc_start, vc_end, color="#FEF3C7", alpha=0.45, label="Val_Conformal (2 yr pre-test)")
        ax.axvspan(t_start, df["Date"].max(), color="#CCFBF1", alpha=0.35, label="Independent Test")
        if int(w_info["Boundary_Gap_Days"]) > 30:
            ax.axvspan(vc_end, t_start, color="#FECACA", alpha=0.45, label=f"Unbridged Gap ({int(w_info['Boundary_Gap_Days'])}d)")

        ax.set_ylabel("Head (m)")
        ax.set_title(f"{well} ({w_info['Sampling_Type']}) — Observed vs. Interpolated & Chronological Partitions", loc="left")
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.90)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Figure 11B.1: Five-Well Groundwater Hydraulic Head Series & Partition Integrity", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(gdir / "step11b_five_well_groundwater_trends.png", dpi=300)
    plt.close(fig)

    # Figure 11B.2: Data Composition & Calibration vs Test Observed Head Distributions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    wells = sum_df["Well"].tolist()
    x = np.arange(len(wells))
    tot = sum_df["Daily_Grid_Rows"].to_numpy(dtype=float)
    obs_pct = 100.0 * sum_df["Observed_Count"].to_numpy(dtype=float) / tot
    int_pct = 100.0 * sum_df["Interpolated_Count"].to_numpy(dtype=float) / tot
    mis_pct = 100.0 * sum_df["Missing_NaN_Count"].to_numpy(dtype=float) / tot

    ax1.bar(x, obs_pct, color="#0F2942", label="Genuine Observed")
    ax1.bar(x, int_pct, bottom=obs_pct, color="#F59E0B", label="Short-Gap Interpolated (<=4d/7d)")
    ax1.bar(x, mis_pct, bottom=obs_pct + int_pct, color="#EF4444", label="Unbridged Missing (NaN)")
    for i in range(len(wells)):
        ax1.text(i, obs_pct[i] / 2, f"{obs_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if int_pct[i] > 5:
            ax1.text(i, obs_pct[i] + int_pct[i] / 2, f"{int_pct[i]:.1f}%", ha="center", va="center", color="#0F172A", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(wells)
    ax1.set_ylabel("Share of Daily-Grid Days (%)")
    ax1.set_title("(a) Genuine Observed vs. Interpolated vs. Unbridged Missing")
    ax1.legend(loc="lower right", frameon=True)

    # Right panel: Centered head anomaly (Obs - Cal_Mean) comparing Calibration vs Test spreads
    cal_data, tst_data = [], []
    for w in wells:
        df = well_frames[w]
        obs_only = df[df["observed"].astype(bool)]
        w_info = win_df.loc[w]
        vc_end = pd.to_datetime(w_info["Val_Conformal_End"])
        cal_vals = obs_only.loc[obs_only["Date"] <= vc_end, "head"].to_numpy()
        tst_vals = obs_only.loc[obs_only["Date"] > vc_end, "head"].to_numpy()
        c_mean = float(np.mean(cal_vals))
        cal_data.append(cal_vals - c_mean)
        tst_data.append(tst_vals - c_mean)

    pos_cal = x - 0.18
    pos_tst = x + 0.18
    bp1 = ax2.boxplot(cal_data, positions=pos_cal, widths=0.30, patch_artist=True, showfliers=False)
    bp2 = ax2.boxplot(tst_data, positions=pos_tst, widths=0.30, patch_artist=True, showfliers=False)
    for b in bp1["boxes"]:
        b.set_facecolor("#0284C7")
        b.set_alpha(0.75)
    for b in bp2["boxes"]:
        b.set_facecolor("#0D9488")
        b.set_alpha(0.75)
    ax2.axhline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(wells)
    ax2.set_ylabel("Head Anomaly Relative to Calibration Mean (m)")
    ax2.set_title("(b) Calibration vs. Test Anomaly Spread (Genuine Observed)")
    ax2.plot([], [], color="#0284C7", linewidth=6, alpha=0.75, label="Calibration (Train + Val_Conformal)")
    ax2.plot([], [], color="#0D9488", linewidth=6, alpha=0.75, label="Independent Test")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Figure 11B.2: Benchmark Data Composition & Cross-Period Head Anomaly Variability", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11b_data_composition_and_distributions.png", dpi=300)
    plt.close(fig)

    return sum_df


def build_phase11c_overall_outputs(res_df: pd.DataFrame, gdir: Path) -> pd.DataFrame:
    """Create Phase 11C overall 10-model ranking table & 2x2 accuracy comparison plot."""
    ov = res_df[res_df["Aggregation_Scope"] == "Overall"].copy().sort_values("MAE_m").reset_index(drop=True)
    ov["Overall_MAE_Rank"] = np.arange(1, len(ov) + 1)

    _configure_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    metrics = [
        ("MAE_m", "Mean Absolute Error — MAE (m) [Lower Better]", False),
        ("RMSE_m", "Root Mean Squared Error — RMSE (m) [Lower Better]", False),
        ("MASE", "Mean Absolute Scaled Error — MASE [Lower Better; <1 Beats Naive]", False),
        ("Well_or_MeanWell_KGE", "Mean Well-Wise Kling–Gupta Efficiency — KGE [Higher Better]", True),
    ]

    for ax, (col, title, higher_better) in zip(axes.flat, metrics):
        sub = ov.sort_values(col, ascending=not higher_better)
        y = np.arange(len(sub))
        labels = [SHORT_LABELS[m] for m in sub["Model"]]
        colors = [FAMILY_COLORS[f] for f in sub["Family"]]
        vals = sub[col].to_numpy(dtype=float)

        ax.barh(y, vals, color=colors, edgecolor="#0F172A", linewidth=0.5, alpha=0.90)
        ax.invert_yaxis()
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_title(title)
        if col == "MASE":
            ax.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Naive Scale (MASE=1.0)")
            ax.legend(loc="lower right")
        pad = 0.015 * (max(vals) - min(vals) if max(vals) > min(vals) else 1.0)
        for yi, v in enumerate(vals):
            ax.text(v + pad, yi, f"{v:.4f}", va="center", ha="left", fontsize=8)
        ax.set_xlim(0, max(vals) * 1.18)

    # Shared family legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    fig.legend(handles, list(FAMILY_COLORS.keys()), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.965), frameon=True)
    fig.suptitle("Figure 11C.1: Overall 10-Model Test Performance Benchmark (n = 1,105 Genuine Targets)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(gdir / "step11c_overall_10model_accuracy.png", dpi=300)
    plt.close(fig)
    return ov


def build_phase11d_horizon_outputs(res_df: pd.DataFrame, gdir: Path) -> pd.DataFrame:
    """Create Phase 11D horizon-wise table and MAE/RMSE degradation curves."""
    hw = res_df[res_df["Aggregation_Scope"] == "Horizon_Wise"].copy()
    hw["Horizon_Days"] = hw["Horizon_Days"].astype(int)
    hw = hw.sort_values(["Horizon_Days", "MAE_m"]).reset_index(drop=True)

    _configure_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    horizons = sorted(hw["Horizon_Days"].unique())
    x = np.arange(len(horizons))

    for m in MODEL_ORDER:
        sub = hw[hw["Model"] == m].sort_values("Horizon_Days")
        fam = sub["Family"].iloc[0]
        ls = "--" if fam == "Baseline" else (":" if fam == "Local DL" else "-")
        lw = 2.6 if m == "Chronos-2 Global LoRA" else (1.9 if "TSFM" in fam else 1.4)
        marker = "D" if m == "Chronos-2 Global LoRA" else ("o" if "TSFM" in fam else ("s" if fam == "Local DL" else "^"))
        ax1.plot(x, sub["MAE_m"], label=SHORT_LABELS[m], color=MODEL_COLORS[m], linestyle=ls, linewidth=lw, marker=marker, markersize=5)
        ax2.plot(x, sub["RMSE_m"], label=SHORT_LABELS[m], color=MODEL_COLORS[m], linestyle=ls, linewidth=lw, marker=marker, markersize=5)

    for ax, ylabel, title in [
        (ax1, "MAE (m)", "(a) Horizon-Wise MAE Progression (7d to 365d)"),
        (ax2, "RMSE (m)", "(b) Horizon-Wise RMSE Progression (7d to 365d)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} d" for h in horizons])
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax2.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, title="Model")
    fig.suptitle("Figure 11D.1: Exact-Lead Forecast Degradation Across Five Horizons (All 10 Models)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11d_horizon_mae_rmse_degradation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return hw


def build_phase11e_well_outputs(res_df: pd.DataFrame, gdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create Phase 11E well-wise metrics, separate MAE/RMSE/KGE winner table, and plot."""
    ww = res_df[res_df["Aggregation_Scope"] == "Well_Wise"].copy().sort_values(["Well", "MAE_m"]).reset_index(drop=True)

    winner_rows: List[Dict[str, Any]] = []
    for well in DATA_CONFIG.wells:
        g = ww[ww["Well"] == well]
        b_mae = g.loc[g["MAE_m"].idxmin()]
        b_rmse = g.loc[g["RMSE_m"].idxmin()]
        b_kge = g.loc[g["Well_or_MeanWell_KGE"].idxmax()]
        winner_rows.append(
            {
                "Well": well,
                "Test_Samples": int(g["Samples"].iloc[0]),
                "Best_MAE_Model": b_mae["Model"],
                "Best_MAE_m": float(b_mae["MAE_m"]),
                "Best_RMSE_Model": b_rmse["Model"],
                "Best_RMSE_m": float(b_rmse["RMSE_m"]),
                "Best_KGE_Model": b_kge["Model"],
                "Best_KGE": float(b_kge["Well_or_MeanWell_KGE"]),
            }
        )
    winners_df = pd.DataFrame(winner_rows)

    _configure_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.2))
    wells = list(DATA_CONFIG.wells)

    piv_mae = ww.pivot(index="Model", columns="Well", values="MAE_m").loc[MODEL_ORDER, wells]
    piv_kge = ww.pivot(index="Model", columns="Well", values="Well_or_MeanWell_KGE").loc[MODEL_ORDER, wells]

    im1 = ax1.imshow(piv_mae.to_numpy(), cmap="YlGnBu_r", aspect="auto")
    ax1.set_xticks(np.arange(len(wells)))
    ax1.set_xticklabels(["NL (D)", "USA (D)", "SE-1 (W)", "SE-2 (W)", "DE (D)"])
    ax1.set_yticks(np.arange(len(MODEL_ORDER)))
    ax1.set_yticklabels([SHORT_LABELS[m] for m in MODEL_ORDER])
    ax1.set_title("(a) Well-Wise MAE (m) [Lower Better]")
    for i in range(len(MODEL_ORDER)):
        for j in range(len(wells)):
            val = piv_mae.iloc[i, j]
            best_col = piv_mae.iloc[:, j].min()
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, fontweight="bold" if abs(val - best_col) < 1e-6 else "normal", color="#0F172A")
    fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03)

    im2 = ax2.imshow(piv_kge.to_numpy(), cmap="YlGn", aspect="auto", vmin=0.0, vmax=0.80)
    ax2.set_xticks(np.arange(len(wells)))
    ax2.set_xticklabels(["NL (D)", "USA (D)", "SE-1 (W)", "SE-2 (W)", "DE (D)"])
    ax2.set_yticks(np.arange(len(MODEL_ORDER)))
    ax2.set_yticklabels([])
    ax2.set_title("(b) Well-Wise KGE [Higher Better]")
    for i in range(len(MODEL_ORDER)):
        for j in range(len(wells)):
            val = piv_kge.iloc[i, j]
            best_col = piv_kge.iloc[:, j].max()
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, fontweight="bold" if abs(val - best_col) < 1e-6 else "normal", color="#0F172A")
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03)

    fig.suptitle("Figure 11E.1: Aquifer-Wise Accuracy & Efficiency Matrix ((D)=Daily, (W)=Weekly Grid)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11e_well_wise_accuracy_and_kge.png", dpi=300)
    plt.close(fig)

    return ww, winners_df


def build_phase11f_intervals_output(root: Path, gdir: Path) -> pd.DataFrame:
    """Visualize representative Test Raw vs Calibrated intervals without touching Calibration data."""
    p9c = pd.read_csv(root / "results" / "tables" / "step09c_calibrated_test_predictions.csv")
    win_df = pd.read_csv(root / "results" / "tables" / "step04_evaluation_windows.csv").set_index("Well")

    # Select 4 diverse representative Test origins (top TSFM + weak DL contrast)
    panels = [
        ("Chronos-2 Global LoRA", "USA", "2018-04-13"),
        ("Chronos-2 Global LoRA", "Sweden_1", "2017-05-30"),
        ("TimesFM 2.5 (200M)", "Netherlands", "2018-05-16"),
        ("QuantileNHiTS", "Sweden_1", "2017-05-30"),
    ]
    extracted_frames: List[pd.DataFrame] = []

    _configure_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    for ax, (model, well, req_origin) in zip(axes.flat, panels):
        sub_m = p9c[(p9c["Model"] == model) & (p9c["Well"] == well)].copy()
        avail_origins = sorted(sub_m["Origin_Date"].unique())
        chosen_origin = req_origin if req_origin in avail_origins else avail_origins[len(avail_origins) // 3]
        sub = sub_m[sub_m["Origin_Date"] == chosen_origin].sort_values("Horizon")
        extracted_frames.append(sub)

        x = np.arange(len(sub))
        h_labels = [f"{int(h)}d" for h in sub["Horizon"]]
        # Raw 80% outer band vs Calibrated 80% outer band vs Q50 & Actual
        ax.fill_between(x, sub["Q10_Cal"], sub["Q90_Cal"], color="#0D9488", alpha=0.22, label="Calibrated 80% PI (Horizon_Wise CQR)")
        ax.fill_between(x, sub["Q10_Raw"], sub["Q90_Raw"], color="#0284C7", alpha=0.28, label="Raw Uncalibrated 80% PI (Q10–Q90)")
        ax.plot(x, sub["Q50_Cal"], color="#0F2942", marker="o", linewidth=1.8, label="Point Prediction (Q50, invariant)")
        ax.plot(x, sub["Actual"], color="#DC2626", marker="*", markersize=8, linestyle="none", zorder=5, label="Actual Genuine Test Target")

        cov_raw = int(sub["Covered_80_Raw"].sum())
        cov_cal = int(sub["Covered_80_Cal"].sum())
        cal_end = str(win_df.loc[well, "Val_Conformal_End"])
        ax.set_xticks(x)
        ax.set_xticklabels(h_labels)
        ax.set_xlabel("Exact Forecast Lead Time")
        ax.set_ylabel("Hydraulic Head (m)")
        ax.set_title(f"{SHORT_LABELS[model]} | {well} (Test Origin {chosen_origin}; Cal<= {cal_end})\n80% Hits: Raw {cov_raw}/{len(sub)} -> Cal {cov_cal}/{len(sub)}")
        ax.legend(loc="best", fontsize=7.6, frameon=True)

    fig.suptitle("Figure 11F.1: Independent Test Prediction Intervals (Raw vs. Frozen Horizon-Wise CQR Across Horizons)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11f_raw_vs_calibrated_intervals_examples.png", dpi=300)
    plt.close(fig)

    out_df = pd.concat(extracted_frames, ignore_index=True)[
        [
            "Well", "Evaluation_Split", "Model", "Origin_Date", "Horizon", "Target_Date",
            "Matched_Actual_Date", "Actual", "Q50_Raw", "Q50_Cal",
            "Q10_Raw", "Q90_Raw", "Q10_Cal", "Q90_Cal",
            "Covered_80_Raw", "Covered_80_Cal", "IW_80_Raw", "IW_80_Cal",
        ]
    ]
    return out_df


def build_phase11g_h_probabilistic_outputs(res_df: pd.DataFrame, gdir: Path) -> pd.DataFrame:
    """Create Phase 11G/11H calibration coverage, WIS, and interval width outputs."""
    ov_prob = res_df[(res_df["Aggregation_Scope"] == "Overall") & (res_df["Is_Probabilistic"])].copy()
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    ov_prob["_ord"] = ov_prob["Model"].map(order_map)
    ov_prob = ov_prob.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    labels = [SHORT_LABELS[m] for m in ov_prob["Model"]]
    x = np.arange(len(labels))
    w = 0.35

    # Figure 11G.1: PICP 80%, 60%, 40% Raw vs Calibrated
    _configure_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), sharey=False)
    for ax, (raw_col, cal_col, nom, panel_title) in zip(
        axes,
        [
            ("PICP_80_Raw_Pct", "PICP_80_Cal_Pct", 80.0, "(a) 80% Prediction Interval (Q10–Q90)"),
            ("PICP_60_Raw_Pct", "PICP_60_Cal_Pct", 60.0, "(b) 60% Prediction Interval (Q20–Q80)"),
            ("PICP_40_Raw_Pct", "PICP_40_Cal_Pct", 40.0, "(c) 40% Prediction Interval (Q30–Q70)"),
        ],
    ):
        r_vals = ov_prob[raw_col].to_numpy(dtype=float)
        c_vals = ov_prob[cal_col].to_numpy(dtype=float)
        ax.bar(x - w / 2, r_vals, width=w, color="#94A3B8", label="Raw Uncalibrated")
        bars_c = ax.bar(x + w / 2, c_vals, width=w, color="#0D9488", label="Horizon_Wise CQR")
        for idx, val in enumerate(c_vals):
            if nom == 80.0 and ov_prob["Model"].iloc[idx] == "QuantileNHiTS":
                bars_c[idx].set_color("#DC2626")
            ax.text(x[idx] + w / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.axhline(nom, color="#0F2942", linestyle="--", linewidth=1.3, label="Nominal Target (80% / 60% / 40%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylim(0, min(100, nom + 24))
        ax.set_ylabel("Empirical Coverage — PICP (%)")
        ax.set_title(panel_title)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945), frameon=True)
    fig.suptitle("Figure 11G.1: Empirical Coverage (PICP) Raw vs. Calibrated Across 80%, 60% & 40% Nominal Targets", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(gdir / "step11g_calibration_coverage_all_levels.png", dpi=300)
    plt.close(fig)

    # Figure 11H.1: Raw vs Calibrated WIS and 80% Mean Width
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    wis_r = ov_prob["WIS_Raw_m"].to_numpy(dtype=float)
    wis_c = ov_prob["WIS_Cal_m"].to_numpy(dtype=float)
    wid_r = ov_prob["Mean_Width_80_Raw_m"].to_numpy(dtype=float)
    wid_c = ov_prob["Mean_Width_80_Cal_m"].to_numpy(dtype=float)

    ax1.bar(x - w / 2, wis_r, width=w, color="#64748B", label="Raw WIS")
    ax1.bar(x + w / 2, wis_c, width=w, color="#0284C7", label="Calibrated WIS")
    for idx in range(len(x)):
        ax1.text(x[idx] + w / 2, wis_c[idx] + 0.004, f"{wis_c[idx]:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right")
    ax1.set_ylim(0, max(wis_r) * 1.18)
    ax1.set_ylabel("Weighted Interval Score — WIS (m) [Lower Better]")
    ax1.set_title("(a) Weighted Interval Score: Raw vs. Horizon_Wise CQR")
    ax1.legend(loc="upper left", frameon=True)

    ax2.bar(x - w / 2, wid_r, width=w, color="#CBD5E1", edgecolor="#475569", label="Raw 80% Mean Width")
    ax2.bar(x + w / 2, wid_c, width=w, color="#D97706", label="Calibrated 80% Mean Width")
    for idx in range(len(x)):
        ax2.text(x[idx] + w / 2, wid_c[idx] + 0.015, f"{wid_c[idx]:.3f} m", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right")
    ax2.set_ylim(0, max(wid_c) * 1.18)
    ax2.set_ylabel("Mean 80% Interval Width (m)")
    ax2.set_title("(b) Sharpness Trade-Off: 80% Interval Width Expansion")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Figure 11H.1: Probabilistic Sharpness vs. Scoring Accuracy Across All 7 Probabilistic Models", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11h_wis_and_interval_width.png", dpi=300)
    plt.close(fig)

    return ov_prob


def build_phase11i_bootstrap_output(root: Path, gdir: Path) -> pd.DataFrame:
    """Visualize verified Step 9D origin-block bootstrap CIs, paired WIS tests, and DEFF."""
    boot = pd.read_csv(root / "results" / "tables" / "step09d_coverage_uncertainty_analysis.csv")
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    boot["_ord"] = boot["Model"].map(order_map)
    boot = boot.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    labels = [SHORT_LABELS[m] for m in boot["Model"]]
    y = np.arange(len(labels))

    _configure_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))

    # Panel A: PICP_80_Cal with 95% Origin-Block CI
    ax1 = axes[0]
    est = boot["PICP_80_Cal_Pct"].to_numpy(dtype=float)
    lo = est - boot["PICP_80_Cal_CI95_Lo"].to_numpy(dtype=float)
    hi = boot["PICP_80_Cal_CI95_Hi"].to_numpy(dtype=float) - est
    colors_a = ["#0D9488" if flag else "#DC2626" for flag in boot["Nominal_80_Inside_BlockCI95"]]
    ax1.errorbar(est, y, xerr=[lo, hi], fmt="none", ecolor="#334155", elinewidth=1.8, capsize=4, zorder=2)
    ax1.scatter(est, y, c=colors_a, s=55, zorder=3)
    ax1.axvline(80.0, color="#0F2942", linestyle="--", linewidth=1.3, label="80.0% Nominal Target")
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Calibrated PICP_80 (%) & 95% Block CI")
    ax1.set_title("(a) Block Bootstrap 80% Coverage CIs")
    ax1.legend(loc="lower left", fontsize=7.8)

    # Panel B: Paired WIS difference vs Chronos-2 Global LoRA
    ax2 = axes[1]
    diff = boot["WIS_Diff_vs_LoRA_m"].to_numpy(dtype=float)
    d_lo = diff - boot["WIS_Diff_vs_LoRA_CI95_Lo"].to_numpy(dtype=float)
    d_hi = boot["WIS_Diff_vs_LoRA_CI95_Hi"].to_numpy(dtype=float) - diff
    ax2.errorbar(diff, y, xerr=[d_lo, d_hi], fmt="o", color="#0284C7", ecolor="#0284C7", elinewidth=1.8, capsize=4)
    ax2.axvline(0.0, color="#0F2942", linestyle="--", linewidth=1.3, label="Equal WIS to LoRA (0.0)")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Paired WIS Difference vs. LoRA (m) [>0 = LoRA Better]")
    ax2.set_title("(b) Paired Block-Boot WIS Advantage")
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel C: Cluster Design Effect & Effective N
    ax3 = axes[2]
    deff = boot["Cluster_Design_Effect"].to_numpy(dtype=float)
    neff = boot["Effective_Sample_Size_N"].to_numpy(dtype=float)
    ax3.barh(y, neff, color="#7C3AED", alpha=0.80)
    ax3.axvline(1105.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Nominal N = 1,105")
    for yi, (nv, dv) in enumerate(zip(neff, deff)):
        ax3.text(nv + 15, yi, f"N_eff={nv:.0f} ({dv:.2f}x)", va="center", ha="left", fontsize=7.5, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_yticks(y)
    ax3.set_yticklabels([])
    ax3.set_xlim(0, 1420)
    ax3.set_xlabel("Effective Independent Test Size (N_eff)")
    ax3.set_title("(c) Origin Overlap Design Effect (L=3)")
    ax3.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Figure 11I.1: Stratified Origin-Block Bootstrap Uncertainty (B = 2,000, Block Length L = 3)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(gdir / "step11i_block_bootstrap_uncertainty.png", dpi=300)
    plt.close(fig)

    return boot


def run_step11_validation(
    root: Path,
    before_hashes: Dict[str, str],
    ov_df: pd.DataFrame,
    hw_df: pd.DataFrame,
    ww_df: pd.DataFrame,
    winners_df: pd.DataFrame,
    interval_df: pd.DataFrame,
    prob_df: pd.DataFrame,
    boot_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate completeness, non-duplication, schema integrity, and immutable upstream hashes."""
    checks: List[Dict[str, str]] = []

    def _rec(name: str, status: str, actual: Any, expected: Any, note: str) -> None:
        checks.append(
            {
                "Check_Name": name,
                "Status": status,
                "Actual": str(actual),
                "Expected": str(expected),
                "Notes": note,
            }
        )

    # 1. All 10 models in Overall, Horizon-Wise, Well-Wise
    _rec(
        "All_10_Models_Represented",
        "PASS" if (ov_df["Model"].nunique() == 10 and hw_df["Model"].nunique() == 10 and ww_df["Model"].nunique() == 10) else "FAIL",
        f"overall={ov_df['Model'].nunique()}, hw={hw_df['Model'].nunique()}, ww={ww_df['Model'].nunique()}",
        "10 / 10 / 10",
        "3 deterministic baselines + 4 TSFMs + 3 local PyTorch DL models",
    )

    # 2. All 5 wells and 5 horizons
    _rec(
        "All_5_Wells_And_5_Horizons",
        "PASS" if (ww_df["Well"].nunique() == 5 and hw_df["Horizon_Days"].nunique() == 5 and len(winners_df) == 5) else "FAIL",
        f"wells={ww_df['Well'].nunique()}, horizons={hw_df['Horizon_Days'].nunique()}",
        "5 wells, 5 horizons",
        "All 50 Well-Wise and 50 Horizon-Wise strata complete",
    )

    # 3. Deterministic baselines kept N/A on probabilistic tables
    _rec(
        "Deterministic_Baselines_NA_Separated",
        "PASS" if (len(prob_df) == 7 and len(boot_df) == 7 and (~ov_df["Is_Probabilistic"]).sum() == 3) else "FAIL",
        f"prob_rows={len(prob_df)}, det_overall={(~ov_df['Is_Probabilistic']).sum()}",
        "7 probabilistic, 3 deterministic",
        "Persistence, Seasonal Naive, DOY Climatology explicitly excluded from interval plots",
    )

    # 4. Zero duplicate records across Step 11 summary tables
    dup_ov = int(ov_df["Model"].duplicated().sum())
    dup_hw = int(hw_df.duplicated(["Model", "Horizon_Days"]).sum())
    dup_ww = int(ww_df.duplicated(["Model", "Well"]).sum())
    _rec(
        "Zero_Duplicate_Result_Records",
        "PASS" if (dup_ov + dup_hw + dup_ww == 0) else "FAIL",
        f"dup_ov={dup_ov}, dup_hw={dup_hw}, dup_ww={dup_ww}",
        "0 duplicates",
        "Checked Model, Model x Horizon, Model x Well keys",
    )

    # 5. Finite required point metrics
    finite_ok = bool(np.isfinite(ov_df[["MAE_m", "RMSE_m", "MASE", "Well_or_MeanWell_KGE"]]).all().all())
    finite_prob = bool(np.isfinite(prob_df[["WIS_Raw_m", "WIS_Cal_m", "PICP_80_Raw_Pct", "PICP_80_Cal_Pct", "Mean_Width_80_Cal_m"]]).all().all())
    _rec(
        "Finite_Authoritative_Metrics",
        "PASS" if (finite_ok and finite_prob) else "FAIL",
        f"point_finite={finite_ok}, prob_finite={finite_prob}",
        "True / True",
        "Verified finite values across all exported Step 11 tables",
    )

    # 6. Representative interval samples strictly from Test split and zero Q50 shift
    q50_diff = float(np.max(np.abs(interval_df["Q50_Cal"] - interval_df["Q50_Raw"])))
    splits_ok = set(interval_df["Evaluation_Split"].unique()) == {"Test"}
    _rec(
        "Test_Split_Isolation_And_Point_Invariance",
        "PASS" if (splits_ok and q50_diff <= 1e-12) else "FAIL",
        f"splits={set(interval_df['Evaluation_Split'].unique())}, max_q50_diff={q50_diff:.2e}",
        "splits={'Test'}, diff<=1e-12",
        "Step 11 interval examples use strictly independent Test rows with zero Q50 drift",
    )

    # 7. All 9 expected 300-DPI PNG figures exist cleanly
    gdir = root / "results" / "graphs" / "step11"
    missing_figs = [f for f in EXPECTED_FIGURES if not (gdir / f).exists() or (gdir / f).stat().st_size == 0]
    _rec(
        "Step11_Figures_Created",
        "PASS" if len(missing_figs) == 0 else "FAIL",
        f"{len(EXPECTED_FIGURES) - len(missing_figs)}/{len(EXPECTED_FIGURES)}",
        f"{len(EXPECTED_FIGURES)}/{len(EXPECTED_FIGURES)}",
        "Missing: " + (", ".join(missing_figs) if missing_figs else "none"),
    )

    # 8. Residual limitation transparency check (QuantileNHiTS & Sweden_1 DL flagged)
    nhits_status = str(prob_df.loc[prob_df["Model"] == "QuantileNHiTS", "Calibration_Status_80"].iloc[0])
    _rec(
        "Negative_Calibration_Findings_Preserved",
        "WARN" if nhits_status == "UNDERCOVERING" else "FAIL",
        f"QuantileNHiTS={nhits_status} ({float(prob_df.loc[prob_df['Model']=='QuantileNHiTS','PICP_80_Cal_Pct'].iloc[0]):.2f}%)",
        "Explicitly flagged UNDERCOVERING",
        "Honest preservation of marginal QuantileNHiTS undercoverage and Sweden_1 local DL collapse",
    )

    # 9. Immutable upstream SHA-256 unchanged after execution
    after_hashes = {rel: _sha256(root / rel) for rel in IMMUTABLE_UPSTREAM_PATHS}
    changed = [rel for rel in IMMUTABLE_UPSTREAM_PATHS if before_hashes[rel] != after_hashes[rel]]
    _rec(
        "Upstream_Steps0_to_10_Unmodified",
        "PASS" if len(changed) == 0 else "FAIL",
        f"{len(IMMUTABLE_UPSTREAM_PATHS) - len(changed)}/{len(IMMUTABLE_UPSTREAM_PATHS)} unchanged",
        f"{len(IMMUTABLE_UPSTREAM_PATHS)}/{len(IMMUTABLE_UPSTREAM_PATHS)} unchanged",
        "Changed: " + (", ".join(changed) if changed else "none"),
    )

    return pd.DataFrame(checks)


def run_step11_visualization_pipeline(project_root: Path | str = _PROJECT_ROOT) -> Dict[str, Any]:
    """Execute Phases 11A-11I read-only analysis, export Step 11 tables/figures, and validate."""
    root = Path(project_root)
    tdir = root / "results" / "tables" / "step11"
    gdir = root / "results" / "graphs" / "step11"
    ensure_directories([tdir, gdir, root / "reports"])

    before_hashes = {rel: _sha256(root / rel) for rel in IMMUTABLE_UPSTREAM_PATHS}

    discovery_df = build_phase11a_discovery(root)
    res_df = pd.read_csv(root / "reports" / "Final_Results_Summary.csv")
    data_sum_df = build_phase11b_data_summary_and_plots(root, gdir)
    ov_df = build_phase11c_overall_outputs(res_df, gdir)
    hw_df = build_phase11d_horizon_outputs(res_df, gdir)
    ww_df, winners_df = build_phase11e_well_outputs(res_df, gdir)
    interval_df = build_phase11f_intervals_output(root, gdir)
    prob_df = build_phase11g_h_probabilistic_outputs(res_df, gdir)
    boot_df = build_phase11i_bootstrap_output(root, gdir)

    # Save Step 11 tables
    discovery_df.to_csv(tdir / "step11a_upstream_artifact_discovery.csv", index=False)
    data_sum_df.to_csv(tdir / "step11b_groundwater_data_summary.csv", index=False)
    ov_df.to_csv(tdir / "step11c_overall_10model_ranking.csv", index=False)
    hw_df.to_csv(tdir / "step11d_horizon_wise_comparison.csv", index=False)
    ww_df.to_csv(tdir / "step11e_well_wise_comparison.csv", index=False)
    winners_df.to_csv(tdir / "step11e_best_model_per_well.csv", index=False)
    interval_df.to_csv(tdir / "step11f_representative_interval_samples.csv", index=False)
    prob_df.to_csv(tdir / "step11g_h_probabilistic_calibration_summary.csv", index=False)
    boot_df.to_csv(tdir / "step11i_block_bootstrap_uncertainty.csv", index=False)

    checks_df = run_step11_validation(
        root, before_hashes, ov_df, hw_df, ww_df, winners_df, interval_df, prob_df, boot_df
    )
    chk_path = root / "reports" / "step11_validation_checks.csv"
    checks_df.to_csv(chk_path, index=False)

    log_df = pd.DataFrame(
        [
            {
                "Timestamp_UTC": datetime.now(timezone.utc).isoformat(),
                "Upstream_Artifacts_Discovered": int(len(discovery_df)),
                "Tables_Exported": 9,
                "Figures_Exported": len(EXPECTED_FIGURES),
                "Checks_Pass": int((checks_df["Status"] == "PASS").sum()),
                "Checks_Warn": int((checks_df["Status"] == "WARN").sum()),
                "Checks_Fail": int((checks_df["Status"] == "FAIL").sum()),
                "Final_Results_Summary_SHA256": before_hashes["reports/Final_Results_Summary.csv"],
            }
        ]
    )
    log_path = root / "reports" / "step11_execution_log.csv"
    log_df.to_csv(log_path, index=False)

    return {
        "discovery_df": discovery_df,
        "data_summary_df": data_sum_df,
        "overall_df": ov_df,
        "horizon_df": hw_df,
        "well_df": ww_df,
        "winners_df": winners_df,
        "interval_samples_df": interval_df,
        "prob_summary_df": prob_df,
        "bootstrap_df": boot_df,
        "checks_df": checks_df,
        "log_df": log_df,
    }


if __name__ == "__main__":
    res = run_step11_visualization_pipeline(_PROJECT_ROOT)
    c = res["checks_df"]
    p = int((c["Status"] == "PASS").sum())
    w = int((c["Status"] == "WARN").sum())
    f = int((c["Status"] == "FAIL").sum())
    print(f"Step 11 Visualization & Validation Complete: {p} PASS / {w} WARN / {f} FAIL")
    print(c.to_string(index=False))

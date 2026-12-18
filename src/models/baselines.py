"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: baselines.py

METHODOLOGY STEP:
Step 5 — Baseline Forecasting

PURPOSE:
Implements and evaluates three traditional statistical groundwater forecasting
baselines—Persistence, Seasonal Naive, and Day-of-Year (DOY) Climatology—on the
verified Step 4 rolling-origin schedule (`222` valid test origins across five
wells and lead times `7, 30, 90, 180, 365` days).

WHY THIS FILE IS REQUIRED:
Establishes a fair, leak-free benchmark floor under the exact same valid origins,
causal history constraints, and `±3`-day weekly target matching rules used by
subsequent Time Series Foundation Models and deep learning models.

INPUTS:
- Step 2 processed daily-grid CSVs:
  `data/processed/{well}_calibration_processed.csv`
  `data/processed/{well}_full_processed.csv`
- Step 4 verified rolling-origin schedule:
  `results/tables/step04_origin_schedule.csv`

PROCESS:
1. Build Day-of-Year Climatology (`±7`-day cyclic window) strictly from the
   `Training` split (`Date < calibration_end - 2 years`, `observed == True`).
2. Compute training-only MASE denominators via `src.evaluation.point_metrics`.
3. For each valid test origin in `step04_origin_schedule.csv` and each lead time
   `[7, 30, 90, 180, 365]` d, generate causal forecasts using ONLY genuine
   `observed == True` values `<= origin`.
4. Match exact-lead targets (`±0` daily, `±3` weekly Swedish wells) strictly on
   `observed == True` measurements and log any unmatched target slots.
5. Score all models (`MAE`, `RMSE`, `MASE`, `KGE`), run leakage/integrity checks,
   export CSV tables, and generate 300-DPI comparison graphs.

EXPECTED OUTPUTS:
- `results/tables/step05_baseline_predictions.csv`
- `results/tables/step05_baseline_metrics.csv`
- `results/tables/step05_baseline_summary.csv`
- `results/tables/step05_baseline_validation_checks.csv`
- `results/graphs/step05_model_performance_comparison.png` (+ `presentation/figures/`)
- `results/graphs/step05_wellwise_forecast_comparison.png` (+ `presentation/figures/`)
- `results/graphs/step05_forecast_examples.png` (+ `presentation/figures/`)
- `results/graphs/step05_error_distribution.png` (+ `presentation/figures/`)

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.models.baselines
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Never uses `interpolated == True` points as historical baseline values or
  evaluation targets.
- At lead time `365` days, `target_date - 365 == origin`, so Seasonal Naive
  converges mathematically to Persistence on daily wells (and within `<= 6` days
  on weekly wells).
- `DOY Climatology` is fitted strictly on the pre-validation `Training` split so
  the 2-year validation/conformal window and test set never leak into climatology.

============================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import (
    DATA_CONFIG,
    EXPERIMENT_CONFIG,
    PATHS,
    ensure_directories,
)
from src.evaluation.experimental_design import (
    get_target_match_tolerance,
    load_processed_well_pair,
    match_observed_target,
)
from src.evaluation.point_metrics import (
    compute_training_mase_denominator,
    summarize_point_metrics,
)


BASELINE_MODELS: Tuple[str, ...] = (
    "Persistence",
    "Seasonal Naive",
    "Day-of-Year Climatology",
)


# ============================================================
# 1. TRAINING-ONLY CLIMATOLOGY & BASELINE PREDICTORS
# ============================================================

def build_training_doy_climatology(
    cal_df: pd.DataFrame,
    window_days: int = EXPERIMENT_CONFIG.climatology_doy_window_days,
    validation_years: int = EXPERIMENT_CONFIG.validation_years_from_calibration_end,
) -> Tuple[Dict[int, float], float]:
    """
    Fit Day-of-Year Climatology (`±window_days` cyclic DOY smoothing) strictly on
    genuine `Training` observations (`Date < cal_end - validation_years` and
    `observed == True`).
    """
    df = cal_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    cal_end = df["Date"].max()
    val_start = cal_end - pd.DateOffset(years=validation_years)

    train_obs = df.loc[(df["Date"] < val_start) & (df["observed"] == True), ["Date", "head"]].dropna()
    if train_obs.empty:
        raise ValueError("Training split contains zero genuine observations for climatology.")

    fallback_mean = float(train_obs["head"].mean())
    doy_means = train_obs.assign(doy=train_obs["Date"].dt.day_of_year).groupby("doy")["head"].mean()
    avail_doys = doy_means.index.to_numpy(dtype=int)

    doy_lookup: Dict[int, float] = {}
    for target_doy in range(1, 367):
        dist = np.minimum(np.abs(avail_doys - target_doy), 366 - np.abs(avail_doys - target_doy))
        nearby = doy_means.iloc[dist <= window_days]
        doy_lookup[target_doy] = float(nearby.mean()) if len(nearby) > 0 else fallback_mean

    return doy_lookup, fallback_mean


def predict_persistence(obs_history: pd.DataFrame) -> Tuple[float, pd.Timestamp]:
    """Return the latest genuine `observed == True` head at or before origin."""
    last_row = obs_history.iloc[-1]
    return float(last_row["head"]), pd.Timestamp(last_row["Date"])


def predict_seasonal_naive(
    obs_history: pd.DataFrame,
    target_date: pd.Timestamp,
) -> Tuple[float, Optional[pd.Timestamp]]:
    """
    Return the latest genuine `observed == True` measurement at or before
    `target_date - 365 days` (strictly `<= origin` inside `obs_history`).
    """
    seasonal_ref_date = pd.Timestamp(target_date) - pd.Timedelta(days=365)
    elig = obs_history.loc[obs_history["Date"] <= seasonal_ref_date]
    if elig.empty:
        return float("nan"), None
    ref_row = elig.iloc[-1]
    return float(ref_row["head"]), pd.Timestamp(ref_row["Date"])


def predict_doy_climatology(
    doy_lookup: Dict[int, float],
    fallback_mean: float,
    target_date: pd.Timestamp,
) -> float:
    """Return pre-computed training-only Day-of-Year Climatology for `target_date`."""
    doy = int(pd.Timestamp(target_date).day_of_year)
    return float(doy_lookup.get(doy, fallback_mean))


# ============================================================
# 2. ROLLING-ORIGIN BASELINE EXECUTION
# ============================================================

def run_step5_baselines(
    save_outputs: bool = True,
    evaluation_split: str = "Test",
) -> Dict[str, pd.DataFrame]:
    """
    Run Persistence, Seasonal Naive, and Day-of-Year Climatology across the
    verified Step 4 rolling-origin schedule (`222` valid test origins).
    """
    sched_path = PATHS.results_tables / "step04_origin_schedule.csv"
    if not sched_path.exists():
        raise FileNotFoundError(
            f"Step 4 schedule not found at {sched_path}. Run Step 4 first."
        )

    schedule_df = pd.read_csv(sched_path)
    valid_sched = schedule_df[
        (schedule_df["Evaluation_Split"] == evaluation_split)
        & (schedule_df["Status"] == "VALID")
    ].copy()

    pred_rows: List[dict] = []
    excluded_target_rows: List[dict] = []
    mase_denominators: Dict[str, float] = {}
    validation_rows: List[dict] = []

    for well in DATA_CONFIG.wells:
        cal_df, full_df = load_processed_well_pair(well)
        tol_days = get_target_match_tolerance(well)

        # Strict genuine observations only (never interpolated values)
        obs_full = (
            full_df.loc[full_df["observed"] == True, ["Date", "head"]]
            .dropna()
            .sort_values("Date")
            .reset_index(drop=True)
        )

        # Training-only scaling denominator & DOY climatology
        mase_denominators[well] = compute_training_mase_denominator(cal_df, well)
        doy_lookup, fallback_mean = build_training_doy_climatology(cal_df)

        well_origins = pd.to_datetime(
            valid_sched.loc[valid_sched["Well"] == well, "Origin_Date"]
        ).sort_values()

        well_pred_rows: List[dict] = []
        well_unmatched = 0
        max_hist_date_used = pd.Timestamp.min

        for origin in well_origins:
            origin_ts = pd.Timestamp(origin)
            obs_history = obs_full.loc[obs_full["Date"] <= origin_ts]
            if obs_history.empty:
                raise ValueError(f"Empty genuine history at origin {origin_ts} for {well}.")

            if obs_history["Date"].max() > max_hist_date_used:
                max_hist_date_used = obs_history["Date"].max()

            pers_pred, pers_src_date = predict_persistence(obs_history)

            for horizon in EXPERIMENT_CONFIG.lead_times_days:
                target_dt = origin_ts + pd.Timedelta(days=horizon)
                matched_dt, actual_val, offset_days, _ = match_observed_target(
                    obs_full, target_dt, tol_days
                )
                if matched_dt is None or not np.isfinite(actual_val):
                    well_unmatched += 1
                    excluded_target_rows.append(
                        {
                            "Well": well,
                            "Origin_Date": origin_ts.date(),
                            "Horizon": int(horizon),
                            "Target_Date": target_dt.date(),
                            "Reason": f"no_genuine_observed_target_within_±{tol_days}d",
                        }
                    )
                    continue

                sn_pred, sn_src_date = predict_seasonal_naive(obs_history, target_dt)
                clim_pred = predict_doy_climatology(doy_lookup, fallback_mean, target_dt)

                model_preds = {
                    "Persistence": (pers_pred, pers_src_date),
                    "Seasonal Naive": (sn_pred, sn_src_date),
                    "Day-of-Year Climatology": (clim_pred, None),
                }

                for model_name, (pred_val, src_dt) in model_preds.items():
                    err = float(pred_val - actual_val)
                    well_pred_rows.append(
                        {
                            "Well": well,
                            "Model": model_name,
                            "Origin_Date": origin_ts.date(),
                            "Horizon": int(horizon),
                            "Target_Date": target_dt.date(),
                            "Matched_Actual_Date": matched_dt.date(),
                            "Match_Offset_Days": int(offset_days),
                            "Actual": float(actual_val),
                            "Prediction": float(pred_val),
                            "Error": err,
                            "Abs_Error": abs(err),
                            "Squared_Error": err ** 2,
                            "Source_Obs_Date": src_dt.date() if src_dt is not None else None,
                            "Origin_Is_Observed": True,
                            "Target_Is_Observed": True,
                        }
                    )

        pred_rows.extend(well_pred_rows)

        # Per-well Step 5 verification assertions
        w_df = pd.DataFrame(well_pred_rows)
        no_future_source = True
        if not w_df.empty:
            src_dates = pd.to_datetime(w_df["Source_Obs_Date"].dropna())
            orig_for_src = pd.to_datetime(w_df.loc[w_df["Source_Obs_Date"].notna(), "Origin_Date"])
            no_future_source = bool((src_dates <= orig_for_src).all())

        # Verify identical target set across all 3 models
        counts_per_model = w_df.groupby("Model").size()
        identical_targets = bool(counts_per_model.nunique() == 1)

        validation_rows.append(
            {
                "Well": well,
                "Valid_Origins_Evaluated": int(len(well_origins)),
                "Target_Slots_Expected": int(len(well_origins) * len(EXPERIMENT_CONFIG.lead_times_days)),
                "Matched_Target_Slots": int(counts_per_model.iloc[0]) if not counts_per_model.empty else 0,
                "Unmatched_Target_Slots": int(well_unmatched),
                "Identical_Targets_Across_Models": identical_targets,
                "No_Future_Obs_Used": no_future_source,
                "No_Interpolated_Targets_Used": bool(w_df["Target_Is_Observed"].all()),
                "Training_MASE_Denominator_m": float(mase_denominators[well]),
                "Any_NaN_Predictions": bool(w_df["Prediction"].isna().any()),
            }
        )

    predictions_df = pd.DataFrame(pred_rows)
    excluded_targets_df = pd.DataFrame(excluded_target_rows)
    validation_df = pd.DataFrame(validation_rows)

    # Compute grouped metrics
    metrics_well_horizon = summarize_point_metrics(
        predictions_df, mase_denominators, group_cols=("Well", "Model", "Horizon")
    )
    metrics_well = summarize_point_metrics(
        predictions_df, mase_denominators, group_cols=("Well", "Model")
    )
    metrics_horizon = summarize_point_metrics(
        predictions_df, mase_denominators, group_cols=("Model", "Horizon")
    )
    metrics_overall = summarize_point_metrics(
        predictions_df, mase_denominators, group_cols=("Model",)
    )

    # Compute mean well-wise KGE (unbiased by cross-well elevation differences)
    well_kge_by_mh = (
        metrics_well_horizon.groupby(["Model", "Horizon"])["KGE"]
        .mean()
        .reset_index()
        .rename(columns={"KGE": "Mean_Well_KGE"})
    )
    metrics_horizon = metrics_horizon.merge(well_kge_by_mh, on=["Model", "Horizon"], how="left")

    well_kge_overall = (
        metrics_well.groupby("Model")["KGE"]
        .mean()
        .reset_index()
        .rename(columns={"KGE": "Mean_Well_KGE"})
    )
    metrics_overall = metrics_overall.merge(well_kge_overall, on="Model", how="left")

    # Best baseline per (Well, Horizon) by RMSE
    best_idx = metrics_well_horizon.groupby(["Well", "Horizon"])["RMSE"].idxmin()
    best_per_well_horizon = (
        metrics_well_horizon.loc[best_idx, ["Well", "Horizon", "Model", "Samples", "MAE", "RMSE", "MASE", "KGE"]]
        .rename(columns={"Model": "Best_Baseline_Model"})
        .sort_values(["Well", "Horizon"])
        .reset_index(drop=True)
    )

    # Combine summary tables cleanly for step05_baseline_summary.csv
    summary_parts = []
    for scope_name, df_part in (
        ("By_Model_Overall", metrics_overall),
        ("By_Model_Horizon", metrics_horizon),
        ("By_Well_Model", metrics_well),
        ("Best_Per_Well_Horizon", best_per_well_horizon),
    ):
        tmp = df_part.copy()
        tmp.insert(0, "Summary_Scope", scope_name)
        summary_parts.append(tmp)
    summary_df = pd.concat(summary_parts, ignore_index=True)

    if save_outputs:
        ensure_directories([PATHS.results_tables])
        predictions_df.to_csv(PATHS.results_tables / "step05_baseline_predictions.csv", index=False)
        metrics_well_horizon.to_csv(PATHS.results_tables / "step05_baseline_metrics.csv", index=False)
        summary_df.to_csv(PATHS.results_tables / "step05_baseline_summary.csv", index=False)
        validation_df.to_csv(PATHS.results_tables / "step05_baseline_validation_checks.csv", index=False)

    return {
        "predictions": predictions_df,
        "metrics_well_horizon": metrics_well_horizon,
        "metrics_well": metrics_well,
        "metrics_horizon": metrics_horizon,
        "metrics_overall": metrics_overall,
        "best_per_well_horizon": best_per_well_horizon,
        "summary": summary_df,
        "excluded_targets": excluded_targets_df,
        "validation_checks": validation_df,
    }


# ============================================================
# 3. PUBLICATION-QUALITY BASELINE VISUALIZATIONS
# ============================================================

def generate_step5_visualizations(
    step5_outputs: Dict[str, pd.DataFrame],
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate four slide-ready Step 5 baseline visualizations:
    1. `step05_model_performance_comparison.png`: Horizon-wise MASE, RMSE, and KGE
       across all 3 baseline models.
    2. `step05_wellwise_forecast_comparison.png`: 5-panel well-wise RMSE vs. Lead Time.
    3. `step05_forecast_examples.png`: Actual vs. Predicted series at 7d and 180d
       leads across rolling origins for representative wells (`USA`, `Germany`, `Sweden_2`).
    4. `step05_error_distribution.png`: Signed forecast error boxplots by model & lead time.
    """
    import matplotlib.pyplot as plt

    preds_df = step5_outputs["predictions"]
    m_wh = step5_outputs["metrics_well_horizon"]
    m_h = step5_outputs["metrics_horizon"]

    saved_paths: Dict[str, List[Path]] = {}
    target_dirs = [PATHS.results_graphs, PATHS.presentation_figures] if save_outputs else []
    if save_outputs:
        ensure_directories(target_dirs)

    def _save(fig: "plt.Figure", filename: str) -> None:
        if not save_outputs:
            return
        paths: List[Path] = []
        for d in target_dirs:
            out_file = d / filename
            fig.savefig(out_file, dpi=300, bbox_inches="tight")
            paths.append(out_file)
        saved_paths[filename] = paths

    model_styles = {
        "Persistence": ("#9e1b32", "o", "-"),
        "Seasonal Naive": ("#1f5a8a", "s", "-"),
        "Day-of-Year Climatology": ("#c98a12", "^", "-"),
    }
    leads = list(EXPERIMENT_CONFIG.lead_times_days)
    x_pos = np.arange(len(leads))

    # --- Plot 1: Overall Horizon-Wise Model Comparison (MASE, RMSE, Mean Well-Wise KGE) ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(14.5, 4.6))
    metric_specs = [
        ("MASE", "Mean Absolute Scaled Error (MASE)", "MASE Across Horizons", True),
        ("RMSE", "Pooled Test RMSE (m)", "RMSE Across Horizons", False),
        ("Mean_Well_KGE", "Mean Well-Wise KGE (higher = better)", "Mean Well-Wise KGE Across Horizons", False),
    ]
    for ax, (col, ylabel, title_txt, draw_one) in zip(axes1, metric_specs):
        for model in BASELINE_MODELS:
            c, mk, ls = model_styles[model]
            sub = m_h[m_h["Model"] == model].sort_values("Horizon")
            ax.plot(x_pos, sub[col], color=c, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=model)
        if draw_one:
            ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="MASE = 1.0")
        if col == "Mean_Well_KGE":
            ax.axhline(0.0, color="#555555", linestyle=":", linewidth=0.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads], fontsize=9.5)
        ax.set_xlabel("Forecast Lead Time", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title_txt, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, frameon=True)

    fig1.suptitle("Step 5: Baseline Model Performance Across Forecasting Horizons (222 Origins)", fontsize=12.5, fontweight="bold", y=1.02)
    fig1.tight_layout()
    _save(fig1, "step05_model_performance_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: 5-Panel Well-Wise RMSE Comparison Across Horizons ---
    fig2, axes2 = plt.subplots(1, 5, figsize=(16, 4.2), sharey=False)
    for ax, well in zip(axes2, DATA_CONFIG.wells):
        sub_w = m_wh[m_wh["Well"] == well]
        for model in BASELINE_MODELS:
            c, mk, ls = model_styles[model]
            sub_m = sub_w[sub_w["Model"] == model].sort_values("Horizon")
            ax.plot(x_pos, sub_m["RMSE"], color=c, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, label=model)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads], fontsize=9)
        ax.set_title(well, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Lead Time", fontsize=9)
        if well == "Netherlands":
            ax.set_ylabel("Test RMSE (m)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.4)

    handles, labels = axes2[0].get_legend_handles_labels()
    fig2.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, fontsize=9.5, frameon=True)
    fig2.suptitle("Step 5: Well-Wise Baseline Test RMSE Across Lead Times", fontsize=13, fontweight="bold", y=1.10)
    fig2.tight_layout()
    _save(fig2, "step05_wellwise_forecast_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: Forecast Examples (Actual vs Predicted at 7d vs 180d) ---
    fig3, axes3 = plt.subplots(3, 2, figsize=(13.5, 9.5), sharex=False)
    example_wells = ("USA", "Sweden_2", "Germany")
    example_leads = (7, 180)
    for r_idx, well in enumerate(example_wells):
        for c_idx, lead in enumerate(example_leads):
            ax = axes3[r_idx, c_idx]
            sub = preds_df[(preds_df["Well"] == well) & (preds_df["Horizon"] == lead)].copy()
            sub["Target_Date"] = pd.to_datetime(sub["Target_Date"])
            # Actual observations (identical across models)
            act = sub[sub["Model"] == "Persistence"].sort_values("Target_Date")
            ax.plot(act["Target_Date"], act["Actual"], color="#111111", linewidth=1.8, label="Actual (Observed)")
            for model in BASELINE_MODELS:
                c, _, _ = model_styles[model]
                m_sub = sub[sub["Model"] == model].sort_values("Target_Date")
                ax.plot(m_sub["Target_Date"], m_sub["Prediction"], color=c, linewidth=1.2, alpha=0.85, linestyle="--", label=model)
            ax.set_title(f"{well} — {lead}-Day Lead Exact Forecasts", fontsize=10, fontweight="bold")
            ax.set_ylabel("Head (m)", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.4)

    handles3, labels3 = axes3[0, 0].get_legend_handles_labels()
    fig3.legend(handles3, labels3, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=4, fontsize=9.5, frameon=True)
    axes3[-1, 0].set_xlabel("Target Date", fontsize=9.5)
    axes3[-1, 1].set_xlabel("Target Date", fontsize=9.5)
    fig3.suptitle("Step 5: Actual vs. Baseline Predicted Groundwater Levels (7-Day vs. 180-Day Lead)", fontsize=12.5, fontweight="bold", y=1.04)
    fig3.tight_layout()
    _save(fig3, "step05_forecast_examples.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    # --- Plot 4: Signed Error Distribution by Model & Horizon ---
    fig4, axes4 = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    for ax, model in zip(axes4, BASELINE_MODELS):
        c, _, _ = model_styles[model]
        sub_m = preds_df[preds_df["Model"] == model]
        data_by_lead = [sub_m.loc[sub_m["Horizon"] == h, "Error"].to_numpy() for h in leads]
        bp = ax.boxplot(
            data_by_lead,
            tick_labels=[f"{h}d" for h in leads],
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": ".", "markersize": 4, "alpha": 0.5},
            medianprops={"color": "#111111", "linewidth": 1.5},
        )
        for box in bp["boxes"]:
            box.set_facecolor(c)
            box.set_alpha(0.55)
        ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.set_title(model, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Forecast Lead Time", fontsize=9.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    axes4[0].set_ylabel("Forecast Error: Predicted − Actual (m)", fontsize=10)
    fig4.suptitle("Step 5: Baseline Forecast Error Distributions Across Lead Times", fontsize=12.5, fontweight="bold", y=1.02)
    fig4.tight_layout()
    _save(fig4, "step05_error_distribution.png")
    if show_plots:
        plt.show()
    plt.close(fig4)

    return saved_paths


if __name__ == "__main__":
    outputs = run_step5_baselines(save_outputs=True)
    plots = generate_step5_visualizations(outputs, save_outputs=True, show_plots=False)

    print("=" * 72)
    print("STEP 5 BASELINE FORECASTING SUMMARY (222 ORIGINS, EXACT-LEAD)")
    print("=" * 72)
    print("\n1. Overall Model Comparison (Reference Only; Inspect Well-Level Results):")
    print(outputs["metrics_overall"].round(4).to_string(index=False))
    print("\n2. Best Baseline Model per Well & Horizon (by RMSE):")
    print(outputs["best_per_well_horizon"].round(4).to_string(index=False))
    print("\n3. Excluded / Unmatched Target Slots:")
    print(outputs["excluded_targets"].to_string(index=False))
    print("\n4. Validation Checks:")
    print(outputs["validation_checks"].round(4).to_string(index=False))
    print("\nSaved plots:")
    for fname, plist in plots.items():
        print(f"  - {fname}: {[str(p) for p in plist]}")

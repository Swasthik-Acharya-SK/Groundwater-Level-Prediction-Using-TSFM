"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: tsfm_evaluation.py

METHODOLOGY STEP:
Step 6 — Zero-Shot Time Series Foundation Models (Shared Interface)

PURPOSE:
Provides a standardized, leak-free rolling-origin context loader, exact-lead
target matcher, point & quantile prediction formatter, automated validation
suite, Step 5 baseline comparison builder, and 300-DPI plotting pipeline shared
across TimesFM 2.5, Chronos-2, and Moirai 1.1-R Base.

WHY THIS FILE IS REQUIRED:
Steps 6B–6D execute three foundation models in separate notebooks and Python
environments. Centralizing task preparation, target matching, metrics,
leakage/quantile validation, and output formatting ensures an identical,
apples-to-apples evaluation on the verified Step 4 222-origin schedule and
prepares clean pre-test calibration quantiles for Step 9 conformal calibration.

INPUTS:
- `results/tables/step04_origin_schedule.csv` (Test & Conformal_Calibration)
- `data/processed/{well}_calibration_processed.csv`
- `data/processed/{well}_full_processed.csv`
- `results/tables/step05_baseline_predictions.csv` & `step05_baseline_metrics.csv`

PROCESS:
1. Build causal rolling-origin tasks (`Date <= origin`, max context `2,048` d,
   no crossing gaps `> 30` d, minimum `365` contiguous non-null days).
2. Keep `Conformal_Calibration` tasks strictly isolated to `_calibration_processed.csv`
   so zero test data ever enters calibration contexts or targets.
3. Convert `(365,)` point + `(365, 9)` quantile forecasts (`Q10..Q90`) into
   exact-lead rows (`[7, 30, 90, 180, 365]`) matched strictly on `observed == True`
   targets (`±0` d daily, `±3` d weekly Swedish wells).
4. Compute `MAE`, `RMSE`, training-only `MASE`, and `KGE` via `point_metrics.py`,
   run 11 programmatic validation checks, and export CSVs + 300-DPI figures.

EXPECTED OUTPUTS:
Per-model tables (`step06_{tag}_predictions.csv`, `metrics.csv`, `summary.csv`,
`validation_checks.csv`, `execution_log.csv`, plus pre-test conformal
predictions under `results/predictions/`) and 4 slide-ready 300-DPI graphs.

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
Imported by `src/models/{timesfm,chronos,moirai}_model.py` and notebooks `06`–`08`.
Run `python -m src.evaluation.tsfm_evaluation` locally to self-test task
extraction, Step 5 target alignment, and validation logic without a GPU.

IMPORTANT NOTES:
- Never modifies Steps 0–5 datasets, schedules, or baseline tables.
- Preserves internal `NaN` holes (`5..30` d gaps in `USA`) explicitly in
  `Context_Missing_Days` rather than silently overwriting raw context flags.
- Sets `Prediction = Q50` when `use_q50_as_point=True`, while preserving
  `Point_Forecast_Raw` for full auditability.

============================================================
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    get_contiguous_context,
    get_target_match_tolerance,
    load_processed_well_pair,
    match_observed_target,
)
from src.evaluation.point_metrics import (
    compute_training_mase_denominator,
    summarize_point_metrics,
)

QUANTILE_LEVELS: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QUANTILE_COLUMNS: Tuple[str, ...] = tuple(f"Q{int(round(q * 100))}" for q in QUANTILE_LEVELS)


# ============================================================
# 1. STANDARDIZED ROLLING-ORIGIN TASK PREPARATION
# ============================================================

@dataclass
class OriginTask:
    """Immutable-contract causal context & exact-lead target specification for one origin."""

    well: str
    evaluation_split: str
    candidate_index: int
    origin_date: pd.Timestamp
    context_start: pd.Timestamp
    context_end: pd.Timestamp
    context_values: np.ndarray
    context_length_days: int
    context_non_null_days: int
    context_observed_days: int
    context_interpolated_days: int
    context_missing_days: int
    origin_is_observed: bool
    calibration_end: pd.Timestamp
    max_lead_supported_days: int
    tolerance_days: int
    horizon_targets: Dict[int, Dict[str, Any]] = field(default_factory=dict)


def load_tsfm_origin_tasks(
    wells: Sequence[str] = DATA_CONFIG.wells,
    evaluation_splits: Sequence[str] = ("Test", "Conformal_Calibration"),
    max_context_days: int = 2048,
) -> Tuple[List[OriginTask], pd.DataFrame, Dict[str, float]]:
    """
    Build strictly causal rolling-origin tasks from `step04_origin_schedule.csv`.

    Returns
    -------
    tasks : List[OriginTask]
        Ordered list of valid origin tasks across `evaluation_splits`.
    excluded_slots_df : pd.DataFrame
        Target `(well, split, origin, horizon)` slots without a genuine observed target.
    mase_denominators : Dict[str, float]
        Training-only MASE scaling denominators per well.
    """
    sched_path = PATHS.results_tables / "step04_origin_schedule.csv"
    if not sched_path.exists():
        raise FileNotFoundError(
            f"Verified Step 4 schedule not found at {sched_path}. Run Step 4 first."
        )

    schedule_df = pd.read_csv(sched_path)
    valid_sched = schedule_df[
        (schedule_df["Status"] == "VALID")
        & (schedule_df["Evaluation_Split"].isin(list(evaluation_splits)))
        & (schedule_df["Well"].isin(list(wells)))
    ].copy()

    tasks: List[OriginTask] = []
    excluded_rows: List[dict] = []
    mase_denominators: Dict[str, float] = {}

    for well in wells:
        cal_df, full_df = load_processed_well_pair(well)
        cal_end = pd.Timestamp(cal_df["Date"].max())
        tol_days = get_target_match_tolerance(well)
        mase_denominators[well] = compute_training_mase_denominator(cal_df, well)

        obs_cal = (
            cal_df.loc[cal_df["observed"] == True, ["Date", "head"]]
            .dropna()
            .sort_values("Date")
            .reset_index(drop=True)
        )
        obs_full = (
            full_df.loc[full_df["observed"] == True, ["Date", "head"]]
            .dropna()
            .sort_values("Date")
            .reset_index(drop=True)
        )

        w_sched = valid_sched[valid_sched["Well"] == well].copy()
        w_sched["Origin_Date_ts"] = pd.to_datetime(w_sched["Origin_Date"])
        w_sched = w_sched.sort_values(["Evaluation_Split", "Origin_Date_ts"])

        for _, row in w_sched.iterrows():
            split_name = str(row["Evaluation_Split"])
            origin_ts = pd.Timestamp(row["Origin_Date_ts"])

            # Strict leak-free source selection: Conformal_Calibration never sees full_df
            source_df = cal_df if split_name == "Conformal_Calibration" else full_df
            target_obs_df = obs_cal if split_name == "Conformal_Calibration" else obs_full

            ctx_info = get_contiguous_context(
                source_df,
                origin=origin_ts,
                max_context_days=max_context_days,
                max_gap_days=EXPERIMENT_CONFIG.max_context_gap_days,
                min_context_days=EXPERIMENT_CONFIG.min_context_days,
            )
            if not ctx_info["eligible"]:
                raise RuntimeError(
                    f"Step 4 VALID origin {well} {split_name} {origin_ts.date()} "
                    f"failed context check: {ctx_info['reason']}"
                )

            ctx_df = ctx_info["context_df"]
            ctx_end = pd.Timestamp(ctx_info["context_end"])
            if ctx_end > origin_ts:
                raise AssertionError(f"Future context leakage in {well} @ {origin_ts.date()}")

            ctx_values = ctx_df["head"].to_numpy(dtype=np.float32)
            obs_days = int(ctx_df["observed"].astype(bool).sum())
            interp_days = int(ctx_df["interpolated"].astype(bool).sum())
            miss_days = int(ctx_df["head"].isna().sum())

            horizon_targets: Dict[int, Dict[str, Any]] = {}
            for h in EXPERIMENT_CONFIG.lead_times_days:
                target_dt = origin_ts + pd.Timedelta(days=int(h))

                # For Conformal_Calibration, targets must stay strictly <= calibration_end
                if split_name == "Conformal_Calibration" and target_dt > cal_end:
                    excluded_rows.append(
                        {
                            "Well": well,
                            "Evaluation_Split": split_name,
                            "Origin_Date": origin_ts.date(),
                            "Horizon": int(h),
                            "Target_Date": target_dt.date(),
                            "Reason": "target_exceeds_calibration_end",
                        }
                    )
                    continue

                matched_dt, actual_val, offset_d, _ = match_observed_target(
                    target_obs_df, target_dt, tol_days
                )
                if matched_dt is None or not np.isfinite(actual_val):
                    excluded_rows.append(
                        {
                            "Well": well,
                            "Evaluation_Split": split_name,
                            "Origin_Date": origin_ts.date(),
                            "Horizon": int(h),
                            "Target_Date": target_dt.date(),
                            "Reason": f"no_genuine_observed_target_within_±{tol_days}d",
                        }
                    )
                    continue

                horizon_targets[int(h)] = {
                    "target_date": target_dt,
                    "matched_date": matched_dt,
                    "offset_days": int(offset_d),
                    "actual": float(actual_val),
                }

            tasks.append(
                OriginTask(
                    well=well,
                    evaluation_split=split_name,
                    candidate_index=int(row["Candidate_Index"]),
                    origin_date=origin_ts,
                    context_start=pd.Timestamp(ctx_info["context_start"]),
                    context_end=ctx_end,
                    context_values=ctx_values,
                    context_length_days=int(len(ctx_df)),
                    context_non_null_days=int(ctx_info["non_null_days"]),
                    context_observed_days=obs_days,
                    context_interpolated_days=interp_days,
                    context_missing_days=miss_days,
                    origin_is_observed=bool(row["Origin_Is_Observed"]),
                    calibration_end=cal_end,
                    max_lead_supported_days=int(row["Max_Lead_Supported_Days"]),
                    tolerance_days=tol_days,
                    horizon_targets=horizon_targets,
                )
            )

    return tasks, pd.DataFrame(excluded_rows), mase_denominators


# ============================================================
# 2. PREDICTION EXTRACTION & ROW FORMATTING
# ============================================================

def extract_exact_lead_rows(
    task: OriginTask,
    point_trajectory: np.ndarray,
    quantile_trajectory: Optional[np.ndarray],
    model_name: str,
    checkpoint_id: str,
    device_str: str,
    use_q50_as_point: bool = True,
) -> List[dict]:
    """
    Slice exact lead horizons `[7, 30, 90, 180, 365]` from `(>=365,)` point and
    optional `(>=365, 9)` quantile forecasts (`Q10..Q90`) for one `OriginTask`.
    """
    pt_arr = np.asarray(point_trajectory, dtype=float).reshape(-1)
    max_h = EXPERIMENT_CONFIG.max_forecast_horizon_days
    if len(pt_arr) < max_h:
        raise ValueError(
            f"Point forecast length {len(pt_arr)} < required {max_h} for {task.well} @ {task.origin_date.date()}"
        )

    q_arr: Optional[np.ndarray] = None
    if quantile_trajectory is not None:
        q_arr = np.asarray(quantile_trajectory, dtype=float)
        if q_arr.ndim != 2 or q_arr.shape[0] < max_h or q_arr.shape[1] != len(QUANTILE_COLUMNS):
            raise ValueError(
                f"Expected quantile shape (>={max_h}, {len(QUANTILE_COLUMNS)}), got {q_arr.shape}"
            )

    rows: List[dict] = []
    for horizon, t_info in sorted(task.horizon_targets.items()):
        idx = horizon - 1
        raw_pt = float(pt_arr[idx])
        q_map: Dict[str, float] = {}
        if q_arr is not None:
            for q_idx, q_col in enumerate(QUANTILE_COLUMNS):
                q_map[q_col] = float(q_arr[idx, q_idx])
        else:
            for q_col in QUANTILE_COLUMNS:
                q_map[q_col] = float("nan")

        pred_val = q_map["Q50"] if (use_q50_as_point and np.isfinite(q_map["Q50"])) else raw_pt
        actual_val = float(t_info["actual"])
        err = float(pred_val - actual_val)

        q_vec = np.array([q_map[c] for c in QUANTILE_COLUMNS], dtype=float)
        if np.all(np.isfinite(q_vec)):
            monotonic = bool(np.all(np.diff(q_vec) >= -1e-6))
            iw_80 = float(q_map["Q90"] - q_map["Q10"])
            iw_60 = float(q_map["Q80"] - q_map["Q20"])
            iw_40 = float(q_map["Q70"] - q_map["Q30"])
            cov_80 = bool(q_map["Q10"] <= actual_val <= q_map["Q90"])
            cov_60 = bool(q_map["Q20"] <= actual_val <= q_map["Q80"])
            cov_40 = bool(q_map["Q30"] <= actual_val <= q_map["Q70"])
        else:
            monotonic = False
            iw_80 = iw_60 = iw_40 = float("nan")
            cov_80 = cov_60 = cov_40 = False

        row = {
            "Well": task.well,
            "Evaluation_Split": task.evaluation_split,
            "Model": model_name,
            "Checkpoint": checkpoint_id,
            "Origin_Date": task.origin_date.date(),
            "Horizon": int(horizon),
            "Target_Date": pd.Timestamp(t_info["target_date"]).date(),
            "Matched_Actual_Date": pd.Timestamp(t_info["matched_date"]).date(),
            "Match_Offset_Days": int(t_info["offset_days"]),
            "Actual": actual_val,
            "Prediction": float(pred_val),
            "Point_Forecast_Raw": raw_pt,
            **q_map,
            "Error": err,
            "Abs_Error": abs(err),
            "Squared_Error": err ** 2,
            "IW_80_Raw": iw_80,
            "IW_60_Raw": iw_60,
            "IW_40_Raw": iw_40,
            "Covered_80_Raw": cov_80,
            "Covered_60_Raw": cov_60,
            "Covered_40_Raw": cov_40,
            "Quantiles_Monotonic": monotonic,
            "Context_Start": task.context_start.date(),
            "Context_End": task.context_end.date(),
            "Context_Length_Days": task.context_length_days,
            "Context_NonNull_Days": task.context_non_null_days,
            "Context_Observed_Days": task.context_observed_days,
            "Context_Interpolated_Days": task.context_interpolated_days,
            "Context_Missing_Days": task.context_missing_days,
            "Origin_Is_Observed": task.origin_is_observed,
            "Target_Is_Observed": True,
            "Calibration_End": task.calibration_end.date(),
            "Device": device_str,
        }
        rows.append(row)

    return rows


# ============================================================
# 3. VALIDATION SUITE, METRICS & STEP 5 COMPARISON
# ============================================================

def run_tsfm_validation_checks(
    test_preds_df: pd.DataFrame,
    conformal_preds_df: pd.DataFrame,
    failed_origins_df: pd.DataFrame,
    runtime_meta: Dict[str, Any],
) -> pd.DataFrame:
    """
    Execute programmatic integrity, zero-leakage, quantile, and Step-5 target
    alignment checks. Every check records exact counts and PASS/FAIL status.
    """
    checks: List[dict] = []

    def _add(name: str, passed: bool, detail: str, scope: str = "Overall") -> None:
        checks.append(
            {
                "Check_Name": name,
                "Scope": scope,
                "Passed": bool(passed),
                "Status": "PASS" if passed else "FAIL",
                "Detail": detail,
            }
        )

    if test_preds_df.empty:
        _add("Non_Empty_Test_Predictions", False, "test_preds_df is empty")
        return pd.DataFrame(checks)

    # 1. Context causality (Context_End <= Origin_Date)
    all_df = pd.concat([test_preds_df, conformal_preds_df], ignore_index=True)
    ctx_end = pd.to_datetime(all_df["Context_End"])
    orig_dt = pd.to_datetime(all_df["Origin_Date"])
    _add(
        "No_Future_Context_Leakage",
        bool((ctx_end <= orig_dt).all()),
        f"Checked {len(all_df)} prediction rows; max(Context_End - Origin_Date) = {(ctx_end - orig_dt).dt.days.max()} d",
    )

    # 2. Context bounds [365, 2048] & no interpolated targets
    min_ctx = int(all_df["Context_NonNull_Days"].min())
    max_len = int(all_df["Context_Length_Days"].max())
    _add(
        "Context_Bounds_And_No_Interpolated_Targets",
        bool(min_ctx >= EXPERIMENT_CONFIG.min_context_days and max_len <= 2048 and all_df["Target_Is_Observed"].all()),
        f"min_non_null={min_ctx}d (>={EXPERIMENT_CONFIG.min_context_days}), max_len={max_len}d (<=2048), all_targets_observed={bool(all_df['Target_Is_Observed'].all())}",
    )

    # 3. Exact horizons & Target_Date == Origin_Date + Horizon
    horizons_ok = set(test_preds_df["Horizon"].astype(int).unique()) == set(EXPERIMENT_CONFIG.lead_times_days)
    t_dt = pd.to_datetime(all_df["Target_Date"])
    lead_diff_ok = bool(((t_dt - orig_dt).dt.days == all_df["Horizon"].astype(int)).all())
    _add(
        "Correct_Forecast_Horizons",
        bool(horizons_ok and lead_diff_ok),
        f"Horizons present={sorted(test_preds_df['Horizon'].astype(int).unique().tolist())}, exact_lead_delta={lead_diff_ok}",
    )

    # 4. Daily vs weekly matching tolerances
    daily_mask = all_df["Well"].isin(DATA_CONFIG.daily_wells)
    weekly_mask = all_df["Well"].isin(DATA_CONFIG.weekly_wells)
    daily_ok = bool((all_df.loc[daily_mask, "Match_Offset_Days"] == 0).all())
    weekly_ok = bool((all_df.loc[weekly_mask, "Match_Offset_Days"].abs() <= EXPERIMENT_CONFIG.weekly_observation_match_tolerance_days).all())
    _add(
        "Daily_And_Weekly_Target_Matching",
        bool(daily_ok and weekly_ok),
        f"daily_exact_0d={daily_ok}, weekly_within_±{EXPERIMENT_CONFIG.weekly_observation_match_tolerance_days}d={weekly_ok}",
    )

    # 5. Identical target set vs Step 5 Baseline (1,105 target slots across 222 origins)
    step5_path = PATHS.results_tables / "step05_baseline_predictions.csv"
    if step5_path.exists():
        s5 = pd.read_csv(step5_path)
        s5_ref = (
            s5[s5["Model"] == "Persistence"][["Well", "Origin_Date", "Horizon", "Target_Date", "Matched_Actual_Date", "Actual"]]
            .sort_values(["Well", "Origin_Date", "Horizon"])
            .reset_index(drop=True)
        )
        t_ref = (
            test_preds_df[["Well", "Origin_Date", "Horizon", "Target_Date", "Matched_Actual_Date", "Actual"]]
            .copy()
        )
        for col in ("Origin_Date", "Target_Date", "Matched_Actual_Date"):
            t_ref[col] = t_ref[col].astype(str)
            s5_ref[col] = s5_ref[col].astype(str)
        t_ref = t_ref.sort_values(["Well", "Origin_Date", "Horizon"]).reset_index(drop=True)

        same_shape = len(t_ref) == len(s5_ref)
        same_keys = bool(
            same_shape
            and (t_ref["Well"] == s5_ref["Well"]).all()
            and (t_ref["Origin_Date"] == s5_ref["Origin_Date"]).all()
            and (t_ref["Horizon"] == s5_ref["Horizon"]).all()
            and (t_ref["Target_Date"] == s5_ref["Target_Date"]).all()
            and np.allclose(t_ref["Actual"], s5_ref["Actual"], atol=1e-9)
        )
        _add(
            "Identical_Test_Targets_As_Step5",
            same_keys,
            f"TSFM test rows={len(t_ref)} vs Step 5 reference={len(s5_ref)}; exact key+actual match={same_keys}",
        )
    else:
        _add("Identical_Test_Targets_As_Step5", False, f"Missing {step5_path}")

    # 6. Strict separation between Conformal_Calibration and Test
    if not conformal_preds_df.empty:
        cal_matched = pd.to_datetime(conformal_preds_df["Matched_Actual_Date"])
        cal_end_col = pd.to_datetime(conformal_preds_df["Calibration_End"])
        cal_orig = pd.to_datetime(conformal_preds_df["Origin_Date"])
        no_test_in_cal = bool((cal_matched <= cal_end_col).all() and (cal_orig <= cal_end_col).all())

        # Per well: max(cal_orig) < min(test_orig)
        order_ok = True
        for well in test_preds_df["Well"].unique():
            w_cal = pd.to_datetime(conformal_preds_df.loc[conformal_preds_df["Well"] == well, "Origin_Date"])
            w_tst = pd.to_datetime(test_preds_df.loc[test_preds_df["Well"] == well, "Origin_Date"])
            if not w_cal.empty and not w_tst.empty and not (w_cal.max() < w_tst.min()):
                order_ok = False
        _add(
            "Calibration_Strictly_Before_Test",
            bool(no_test_in_cal and order_ok),
            f"Conformal_Calibration rows={len(conformal_preds_df)}, matched_dates<=cal_end={no_test_in_cal}, per_well_order={order_ok}",
        )
    else:
        _add("Calibration_Strictly_Before_Test", False, "conformal_preds_df is empty")

    # 7. Finite predictions & valid quantile ordering
    finite_pred = bool(np.isfinite(all_df["Prediction"]).all())
    finite_q = bool(np.isfinite(all_df[list(QUANTILE_COLUMNS)]).all().all())
    mono_rate = float(all_df["Quantiles_Monotonic"].mean()) if "Quantiles_Monotonic" in all_df else 0.0
    _add(
        "No_NaN_Or_Inf_Predictions",
        bool(finite_pred and finite_q),
        f"Prediction_finite={finite_pred}, Q10..Q90_finite={finite_q}",
    )
    _add(
        "Zero_Failed_Origins",
        bool(len(failed_origins_df) == 0),
        f"failed_origins={len(failed_origins_df)}",
    )
    _add(
        "Valid_Quantile_Ordering",
        bool(finite_q and mono_rate == 1.0),
        f"Monotonicity rate={mono_rate * 100:.2f}% across {len(all_df)} rows",
    )

    # 8. Runtime & device metadata verification
    dev = str(runtime_meta.get("device", "")).lower()
    _add(
        "Execution_Device_Explicitly_Verified",
        bool(dev.startswith("cuda") or dev == "cpu"),
        f"Device='{runtime_meta.get('device')}', Checkpoint='{runtime_meta.get('checkpoint')}'",
    )

    return pd.DataFrame(checks)


def evaluate_and_save_tsfm_outputs(
    test_preds_df: pd.DataFrame,
    conformal_preds_df: pd.DataFrame,
    failed_origins_df: pd.DataFrame,
    mase_denominators: Dict[str, float],
    model_name: str,
    model_tag: str,
    runtime_meta: Dict[str, Any],
    save_outputs: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Compute Step 6 metrics (`MAE`, `RMSE`, `MASE`, `KGE`, raw uncertainty coverage),
    compare directly against Step 5 baselines, run validation checks, and export
    standardized CSV artifacts under `results/tables/` & `results/predictions/`.
    """
    metrics_wh = summarize_point_metrics(
        test_preds_df, mase_denominators, group_cols=("Well", "Model", "Horizon")
    )
    metrics_w = summarize_point_metrics(
        test_preds_df, mase_denominators, group_cols=("Well", "Model")
    )
    metrics_h = summarize_point_metrics(
        test_preds_df, mase_denominators, group_cols=("Model", "Horizon")
    )
    metrics_overall = summarize_point_metrics(
        test_preds_df, mase_denominators, group_cols=("Model",)
    )

    # Mean Well-Wise KGE & uncalibrated interval stats per group
    interval_cols_wh = (
        test_preds_df.groupby(["Well", "Model", "Horizon"])
        .agg(
            Uncal_PICP_80=("Covered_80_Raw", "mean"),
            Uncal_PICP_60=("Covered_60_Raw", "mean"),
            Uncal_PICP_40=("Covered_40_Raw", "mean"),
            Uncal_Width_80=("IW_80_Raw", "mean"),
            Uncal_Width_60=("IW_60_Raw", "mean"),
            Uncal_Width_40=("IW_40_Raw", "mean"),
        )
        .reset_index()
    )
    metrics_wh = metrics_wh.merge(interval_cols_wh, on=["Well", "Model", "Horizon"], how="left")

    interval_cols_h = (
        test_preds_df.groupby(["Model", "Horizon"])
        .agg(
            Uncal_PICP_80=("Covered_80_Raw", "mean"),
            Uncal_Width_80=("IW_80_Raw", "mean"),
        )
        .reset_index()
    )
    well_kge_h = (
        metrics_wh.groupby(["Model", "Horizon"])["KGE"]
        .mean()
        .reset_index()
        .rename(columns={"KGE": "Mean_Well_KGE"})
    )
    metrics_h = metrics_h.merge(well_kge_h, on=["Model", "Horizon"], how="left").merge(
        interval_cols_h, on=["Model", "Horizon"], how="left"
    )

    well_kge_all = (
        metrics_w.groupby("Model")["KGE"]
        .mean()
        .reset_index()
        .rename(columns={"KGE": "Mean_Well_KGE"})
    )
    metrics_overall = metrics_overall.merge(well_kge_all, on="Model", how="left")
    metrics_overall["Uncal_PICP_80"] = float(test_preds_df["Covered_80_Raw"].mean())
    metrics_overall["Uncal_Width_80"] = float(test_preds_df["IW_80_Raw"].mean())

    # Comparison against Step 5 Baselines
    step5_metrics_path = PATHS.results_tables / "step05_baseline_metrics.csv"
    comparison_df = pd.DataFrame()
    if step5_metrics_path.exists():
        b_wh = pd.read_csv(step5_metrics_path)
        best_idx = b_wh.groupby(["Well", "Horizon"])["RMSE"].idxmin()
        best_b = (
            b_wh.loc[best_idx, ["Well", "Horizon", "Model", "MAE", "RMSE", "MASE", "KGE"]]
            .rename(
                columns={
                    "Model": "Best_Baseline_Model",
                    "MAE": "Best_Baseline_MAE",
                    "RMSE": "Best_Baseline_RMSE",
                    "MASE": "Best_Baseline_MASE",
                    "KGE": "Best_Baseline_KGE",
                }
            )
            .reset_index(drop=True)
        )
        comparison_df = metrics_wh[
            ["Well", "Horizon", "Samples", "MAE", "RMSE", "MASE", "KGE"]
        ].merge(best_b, on=["Well", "Horizon"], how="left")
        comparison_df["RMSE_Diff_vs_Best_Baseline"] = (
            comparison_df["RMSE"] - comparison_df["Best_Baseline_RMSE"]
        )
        comparison_df["RMSE_Skill_Pct_vs_Best_Baseline"] = (
            (comparison_df["Best_Baseline_RMSE"] - comparison_df["RMSE"])
            / comparison_df["Best_Baseline_RMSE"]
            * 100.0
        )
        comparison_df["Beats_Best_Baseline_RMSE"] = (
            comparison_df["RMSE"] < comparison_df["Best_Baseline_RMSE"]
        )

    summary_parts = []
    for scope_name, df_part in (
        ("By_Model_Overall", metrics_overall),
        ("By_Model_Horizon", metrics_h),
        ("By_Well_Model", metrics_w),
        ("Vs_Best_Baseline_Well_Horizon", comparison_df),
    ):
        if df_part is not None and not df_part.empty:
            tmp = df_part.copy()
            tmp.insert(0, "Summary_Scope", scope_name)
            summary_parts.append(tmp)
    summary_df = pd.concat(summary_parts, ignore_index=True)

    validation_df = run_tsfm_validation_checks(
        test_preds_df=test_preds_df,
        conformal_preds_df=conformal_preds_df,
        failed_origins_df=failed_origins_df,
        runtime_meta=runtime_meta,
    )

    exec_log_df = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Model_Tag": model_tag,
                "Checkpoint": runtime_meta.get("checkpoint", ""),
                "Device": runtime_meta.get("device", ""),
                "GPU_Name": runtime_meta.get("gpu_name", "N/A"),
                "VRAM_Total_MB": runtime_meta.get("vram_total_mb", np.nan),
                "VRAM_Peak_Allocated_MB": runtime_meta.get("vram_peak_allocated_mb", np.nan),
                "Python_Version": runtime_meta.get("python_version", ""),
                "PyTorch_Version": runtime_meta.get("torch_version", ""),
                "Model_Package": runtime_meta.get("package_name", ""),
                "Model_Package_Version": runtime_meta.get("package_version", ""),
                "Test_Origins_Attempted": runtime_meta.get("test_origins_attempted", 0),
                "Test_Predictions_Matched": int(len(test_preds_df)),
                "Conformal_Predictions_Matched": int(len(conformal_preds_df)),
                "Failed_Origins_Count": int(len(failed_origins_df)),
                "Inference_Seconds": runtime_meta.get("inference_seconds", np.nan),
                "Quantile_Head_Config": json.dumps(runtime_meta.get("model_config", {}), sort_keys=True),
            }
        ]
    )

    if save_outputs:
        ensure_directories([PATHS.results_tables, PATHS.results_predictions, PATHS.results_logs])
        test_preds_df.to_csv(PATHS.results_tables / f"step06_{model_tag}_predictions.csv", index=False)
        if not conformal_preds_df.empty:
            conformal_preds_df.to_csv(
                PATHS.results_predictions / f"step06_{model_tag}_conformal_predictions.csv", index=False
            )
        if not failed_origins_df.empty:
            failed_origins_df.to_csv(
                PATHS.results_logs / f"step06_{model_tag}_failed_origins.csv", index=False
            )
        metrics_wh.to_csv(PATHS.results_tables / f"step06_{model_tag}_metrics.csv", index=False)
        summary_df.to_csv(PATHS.results_tables / f"step06_{model_tag}_summary.csv", index=False)
        validation_df.to_csv(
            PATHS.results_tables / f"step06_{model_tag}_validation_checks.csv", index=False
        )
        exec_log_df.to_csv(PATHS.results_tables / f"step06_{model_tag}_execution_log.csv", index=False)

    return {
        "test_predictions": test_preds_df,
        "conformal_predictions": conformal_preds_df,
        "metrics_well_horizon": metrics_wh,
        "metrics_well": metrics_w,
        "metrics_horizon": metrics_h,
        "metrics_overall": metrics_overall,
        "comparison_vs_baseline": comparison_df,
        "summary": summary_df,
        "validation_checks": validation_df,
        "execution_log": exec_log_df,
        "failed_origins": failed_origins_df,
    }


# ============================================================
# 4. PUBLICATION-QUALITY 300-DPI TSFM VISUALIZATIONS
# ============================================================

def generate_tsfm_visualizations(
    eval_outputs: Dict[str, pd.DataFrame],
    model_name: str,
    model_tag: str,
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate four slide-ready 300-DPI diagnostic figures for one zero-shot TSFM:
    1. `step06_{model_tag}_vs_baselines.png`: MASE, RMSE, Mean Well-Wise KGE vs Step 5 baselines.
    2. `step06_{model_tag}_wellwise_comparison.png`: 5-panel well-wise RMSE vs lead time.
    3. `step06_{model_tag}_quantile_forecasts.png`: Q50 & Q10–Q90 / Q20–Q80 uncertainty bands
       vs actuals at 7d and 180d leads (`USA`, `Sweden_2`, `Germany`).
    4. `step06_{model_tag}_interval_diagnostics.png`: Uncalibrated raw PICP vs nominal
       levels (`80%`, `60%`, `40%`) and mean interval width across lead times.
    """
    import matplotlib.pyplot as plt

    preds_df = eval_outputs["test_predictions"]
    m_wh = eval_outputs["metrics_well_horizon"]
    m_h = eval_outputs["metrics_horizon"]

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

    leads = list(EXPERIMENT_CONFIG.lead_times_days)
    x_pos = np.arange(len(leads))

    # Load Step 5 baselines for comparison panels
    step5_metrics_path = PATHS.results_tables / "step05_baseline_metrics.csv"
    step5_summary_path = PATHS.results_tables / "step05_baseline_summary.csv"
    b_wh = pd.read_csv(step5_metrics_path) if step5_metrics_path.exists() else pd.DataFrame()
    b_sum = pd.read_csv(step5_summary_path) if step5_summary_path.exists() else pd.DataFrame()
    b_h = b_sum[b_sum["Summary_Scope"] == "By_Model_Horizon"] if not b_sum.empty else pd.DataFrame()

    # --- Plot 1: Horizon-Wise Performance vs Step 5 Baselines ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(15.0, 4.7))
    metric_specs = [
        ("MASE", "Mean Absolute Scaled Error (MASE)", "MASE Across Horizons", True),
        ("RMSE", "Pooled Test RMSE (m)", "RMSE Across Horizons", False),
        ("Mean_Well_KGE", "Mean Well-Wise KGE (higher = better)", "Mean Well-Wise KGE", False),
    ]
    baseline_styles = {
        "Persistence": ("#9e1b32", "o", "--"),
        "Seasonal Naive": ("#1f5a8a", "s", "--"),
        "Day-of-Year Climatology": ("#c98a12", "^", "--"),
    }
    for ax, (col, ylabel, title_txt, draw_one) in zip(axes1, metric_specs):
        if not b_h.empty:
            for b_mod, (c, mk, ls) in baseline_styles.items():
                sub_b = b_h[b_h["Model"] == b_mod].sort_values("Horizon")
                ax.plot(x_pos, sub_b[col], color=c, marker=mk, linestyle=ls, linewidth=1.6, alpha=0.85, label=b_mod)
        sub_t = m_h.sort_values("Horizon")
        ax.plot(
            x_pos, sub_t[col], color="#0b7a4b", marker="D", linestyle="-",
            linewidth=2.6, markersize=6.5, label=model_name, zorder=5,
        )
        if draw_one:
            ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0, label="MASE = 1.0")
        if col == "Mean_Well_KGE":
            ax.axhline(0.0, color="#555555", linestyle=":", linewidth=0.9)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads], fontsize=9.5)
        ax.set_xlabel("Forecast Lead Time", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title_txt, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, frameon=True)
    fig1.suptitle(f"Step 6: {model_name} (Zero-Shot) vs. Step 5 Baselines (222 Origins)", fontsize=13, fontweight="bold", y=1.02)
    fig1.tight_layout()
    _save(fig1, f"step06_{model_tag}_vs_baselines.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: 5-Panel Well-Wise RMSE Comparison ---
    fig2, axes2 = plt.subplots(1, 5, figsize=(16.5, 4.3), sharey=False)
    for ax, well in zip(axes2, DATA_CONFIG.wells):
        if not b_wh.empty:
            sub_bw = b_wh[b_wh["Well"] == well]
            for b_mod, (c, mk, ls) in baseline_styles.items():
                sub_bm = sub_bw[sub_bw["Model"] == b_mod].sort_values("Horizon")
                ax.plot(x_pos, sub_bm["RMSE"], color=c, marker=mk, linestyle=ls, linewidth=1.4, markersize=4.5, alpha=0.8, label=b_mod)
        sub_tw = m_wh[m_wh["Well"] == well].sort_values("Horizon")
        ax.plot(x_pos, sub_tw["RMSE"], color="#0b7a4b", marker="D", linestyle="-", linewidth=2.4, markersize=5.5, label=model_name, zorder=5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{h}d" for h in leads], fontsize=9)
        ax.set_title(well, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Lead Time", fontsize=9)
        if well == "Netherlands":
            ax.set_ylabel("Test RMSE (m)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.4)
    handles2, labels2 = axes2[0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.5, frameon=True)
    fig2.suptitle(f"Step 6: Well-Wise Test RMSE — {model_name} vs. Step 5 Baselines", fontsize=13, fontweight="bold", y=1.10)
    fig2.tight_layout()
    _save(fig2, f"step06_{model_tag}_wellwise_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: Quantile Fan Forecasts vs Actuals (7d vs 180d) ---
    fig3, axes3 = plt.subplots(3, 2, figsize=(14.0, 9.6), sharex=False)
    for r_idx, well in enumerate(("USA", "Sweden_2", "Germany")):
        for c_idx, lead in enumerate((7, 180)):
            ax = axes3[r_idx, c_idx]
            sub = preds_df[(preds_df["Well"] == well) & (preds_df["Horizon"] == lead)].copy()
            sub["Target_Date_dt"] = pd.to_datetime(sub["Target_Date"])
            sub = sub.sort_values("Target_Date_dt")
            ax.fill_between(sub["Target_Date_dt"], sub["Q10"], sub["Q90"], color="#0b7a4b", alpha=0.18, label="Q10–Q90 (Uncal. 80% PI)")
            ax.fill_between(sub["Target_Date_dt"], sub["Q20"], sub["Q80"], color="#0b7a4b", alpha=0.30, label="Q20–Q80 (Uncal. 60% PI)")
            ax.plot(sub["Target_Date_dt"], sub["Actual"], color="#111111", linewidth=1.8, label="Actual (Observed)")
            ax.plot(sub["Target_Date_dt"], sub["Q50"], color="#0b7a4b", linewidth=1.6, linestyle="--", label=f"{model_name} Q50")
            ax.set_title(f"{well} — {lead}-Day Lead Zero-Shot Forecast & Quantiles", fontsize=10, fontweight="bold")
            ax.set_ylabel("Head (m)", fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.4)
    handles3, labels3 = axes3[0, 0].get_legend_handles_labels()
    fig3.legend(handles3, labels3, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=4, fontsize=9.5, frameon=True)
    axes3[-1, 0].set_xlabel("Target Date", fontsize=9.5)
    axes3[-1, 1].set_xlabel("Target Date", fontsize=9.5)
    fig3.suptitle(f"Step 6: {model_name} Actual vs. Q50 & Uncalibrated Quantile Intervals (7d vs. 180d)", fontsize=12.5, fontweight="bold", y=1.04)
    fig3.tight_layout()
    _save(fig3, f"step06_{model_tag}_quantile_forecasts.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    # --- Plot 4: Uncalibrated Prediction-Interval Coverage & Width Diagnostics ---
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(13.5, 4.7))
    diag = (
        preds_df.groupby("Horizon")
        .agg(
            PICP_80=("Covered_80_Raw", "mean"),
            PICP_60=("Covered_60_Raw", "mean"),
            PICP_40=("Covered_40_Raw", "mean"),
            Width_80=("IW_80_Raw", "mean"),
            Width_60=("IW_60_Raw", "mean"),
            Width_40=("IW_40_Raw", "mean"),
        )
        .reindex(leads)
    )
    ax4a.plot(x_pos, diag["PICP_80"] * 100.0, marker="o", linewidth=2.2, color="#1b4f72", label="Empirical 80% PI (Q10–Q90)")
    ax4a.plot(x_pos, diag["PICP_60"] * 100.0, marker="s", linewidth=2.0, color="#2e86c1", label="Empirical 60% PI (Q20–Q80)")
    ax4a.plot(x_pos, diag["PICP_40"] * 100.0, marker="^", linewidth=1.8, color="#5dade2", label="Empirical 40% PI (Q30–Q70)")
    for nom, col in ((80, "#1b4f72"), (60, "#2e86c1"), (40, "#5dade2")):
        ax4a.axhline(nom, color=col, linestyle="--", linewidth=1.0, alpha=0.7)
    ax4a.set_xticks(x_pos)
    ax4a.set_xticklabels([f"{h}d" for h in leads])
    ax4a.set_ylim(0, 105)
    ax4a.set_xlabel("Forecast Lead Time")
    ax4a.set_ylabel("Empirical Coverage PICP (%)")
    ax4a.set_title("Uncalibrated Empirical Coverage vs. Nominal Targets", fontweight="bold")
    ax4a.grid(True, linestyle=":", alpha=0.4)
    ax4a.legend(fontsize=8.5, frameon=True)

    ax4b.plot(x_pos, diag["Width_80"], marker="o", linewidth=2.2, color="#0b7a4b", label="Mean Width 80% (Q90−Q10)")
    ax4b.plot(x_pos, diag["Width_60"], marker="s", linewidth=2.0, color="#27ae60", label="Mean Width 60% (Q80−Q20)")
    ax4b.plot(x_pos, diag["Width_40"], marker="^", linewidth=1.8, color="#7dcea0", label="Mean Width 40% (Q70−Q30)")
    ax4b.set_xticks(x_pos)
    ax4b.set_xticklabels([f"{h}d" for h in leads])
    ax4b.set_xlabel("Forecast Lead Time")
    ax4b.set_ylabel("Mean Interval Width (m)")
    ax4b.set_title("Uncalibrated Prediction-Interval Width Across Leads", fontweight="bold")
    ax4b.grid(True, linestyle=":", alpha=0.4)
    ax4b.legend(fontsize=8.5, frameon=True)

    fig4.suptitle(f"Step 6: {model_name} Uncalibrated Interval Diagnostics (Pre-Conformal Baseline)", fontsize=12.5, fontweight="bold", y=1.02)
    fig4.tight_layout()
    _save(fig4, f"step06_{model_tag}_interval_diagnostics.png")
    if show_plots:
        plt.show()
    plt.close(fig4)

    return saved_paths


if __name__ == "__main__":
    print("Running local Step 6 shared TSFM task extraction self-test...")
    tasks, excluded_df, mase_denoms = load_tsfm_origin_tasks()
    test_tasks = [t for t in tasks if t.evaluation_split == "Test"]
    cal_tasks = [t for t in tasks if t.evaluation_split == "Conformal_Calibration"]
    total_test_slots = sum(len(t.horizon_targets) for t in test_tasks)
    total_cal_slots = sum(len(t.horizon_targets) for t in cal_tasks)

    print(f"  Test valid origins loaded        : {len(test_tasks)} (matched slots={total_test_slots})")
    print(f"  Conformal valid origins loaded   : {len(cal_tasks)} (matched slots={total_cal_slots})")
    print(f"  Excluded/unmatched slots logged  : {len(excluded_df)}")
    print("  Training-only MASE denominators  :")
    for w, d in mase_denoms.items():
        print(f"    {w:12s}: {d:.4f} m")
    assert len(test_tasks) == EXPERIMENT_CONFIG.target_rolling_origins_reference
    assert total_test_slots == 1105
    print("Step 6 shared task extraction self-test PASSED.")

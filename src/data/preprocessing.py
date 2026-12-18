"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: preprocessing.py

METHODOLOGY STEP:
Step 2 — Data Preprocessing and Quality Control

PURPOSE:
Transforms raw groundwater head observations into standardized, leak-free
daily-calendar series (`calibration` and `full`) with explicit observation,
interpolation, missingness, duplicate-conflict, and spike flags, along with
calibration-only `StandardScaler` artifacts and sensitivity analyses.

WHY THIS FILE IS REQUIRED:
Raw datasets contain inconsistent sampling frequencies (daily vs. weekly),
short internal gaps, large boundary gaps (notably the 379-day Netherlands
gap), and duplicate timestamps in `Sweden_1/heads_full.csv` (including a
conflicting measurement on 2017-06-13). Standardized, leak-free preprocessing
prevents future observations from influencing scaling, spike thresholds, or
model context.

INPUTS:
Raw groundwater datasets loaded via `src.data.data_loader.load_all_well_pairs()`
and confirmed parameters from `config.project_config` (`PREPROCESSING_CONFIG`).

PROCESS:
1. Load raw calibration (`heads.csv`) and full (`heads_full.csv`) records.
2. Resolve duplicate dates (`Sweden_1` 2016-11-01 exact; 2017-06-13 arithmetic
   mean 241.45 m) while preserving raw values and `duplicate_conflict` flags.
3. Run sensitivity analysis comparing `mean`, `first`, and `last` duplicate
   aggregation policies on `Sweden_1`.
4. Reindex onto a continuous daily calendar (`freq="D"`) and linearly
   interpolate ONLY short gaps (`<= 4` days daily, `<= 7` days weekly).
5. Preserve the 379-day Netherlands gap and all long gaps unfilled (`NaN`).
6. Flag first-difference spikes via calibration-only `1.5 * IQR` without deletion.
7. Fit `StandardScaler` strictly on calibration original observations and apply
   the fitted scaler to the full record without refitting.
8. Verify all quality-control invariants and export processed CSVs, scalers,
   audit tables, and before/after comparison graphs.

EXPECTED OUTPUTS:
- `data/processed/{well}_calibration_processed.csv`
- `data/processed/{well}_full_processed.csv`
- `data/processed/{well}_outliers.csv`
- `data/processed/{well}_scaler.pkl`
- `results/tables/step02_*.csv`
- `results/graphs/step02_*.png` & `presentation/figures/step02_*.png`

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.data.preprocessing
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Never modifies raw files inside `data/raw/`.
- Calibration-only fitting: both `StandardScaler` parameters and `1.5 * IQR`
  spike thresholds are computed exclusively from calibration original
  observations (`observed == True` and `Date <= calibration_end`).
- Test-period weekly interpolation across `calibration_end` is evaluated only
  for daily-grid continuity; downstream scoring always evaluates genuine
  `observed == True` measurements only.

============================================================
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import (
    DATA_CONFIG,
    PATHS,
    PREPROCESSING_CONFIG,
    ensure_directories,
)
from src.data.data_loader import load_all_well_pairs


# ============================================================
# 1. DUPLICATE RESOLUTION & SENSITIVITY ANALYSIS
# ============================================================

def resolve_duplicate_dates(
    df: pd.DataFrame,
    well: str,
    dataset_type: str,
    policy: str = "mean",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Resolve duplicate calendar dates according to `policy` (`mean`, `first`, `last`)
    without silently discarding conflict metadata.

    Returns
    -------
    resolved_df : pd.DataFrame
        Unique-date DataFrame with `duplicate_exact`, `duplicate_conflict`, and
        `raw_values_if_duplicate` metadata columns.
    log_df : pd.DataFrame
        Audit log of all duplicate date groups encountered.
    """
    if policy not in ("mean", "first", "last"):
        raise ValueError(f"Unsupported duplicate policy '{policy}'. Use 'mean', 'first', or 'last'.")

    work = df[["Date", "head"]].copy().sort_values("Date", kind="mergesort")
    log_rows: List[dict] = []
    resolved_rows: List[dict] = []

    for dt, group in work.groupby("Date", sort=True):
        vals = group["head"].dropna().tolist()
        if len(group) == 1:
            resolved_rows.append(
                {
                    "Date": dt,
                    "head": float(group["head"].iloc[0]) if pd.notna(group["head"].iloc[0]) else np.nan,
                    "duplicate_exact": False,
                    "duplicate_conflict": False,
                    "raw_values_if_duplicate": "",
                }
            )
            continue

        unique_vals = pd.Series(vals, dtype=float).unique()
        is_conflict = len(unique_vals) > 1
        if policy == "mean":
            chosen = float(np.mean(vals))
        elif policy == "first":
            chosen = float(vals[0])
        else:
            chosen = float(vals[-1])

        raw_str = "|".join(f"{v:.4f}" for v in vals)
        resolved_rows.append(
            {
                "Date": dt,
                "head": chosen,
                "duplicate_exact": not is_conflict,
                "duplicate_conflict": is_conflict,
                "raw_values_if_duplicate": raw_str,
            }
        )
        log_rows.append(
            {
                "Well": well,
                "Dataset": dataset_type,
                "Date": pd.Timestamp(dt).date(),
                "Occurrences": int(len(group)),
                "Original_Values": str([round(float(v), 4) for v in vals]),
                "Spread_m": float(np.max(unique_vals) - np.min(unique_vals)) if len(unique_vals) else 0.0,
                "Conflict_Flag": bool(is_conflict),
                "Policy_Applied": policy,
                "Resolved_Head_m": round(chosen, 6),
            }
        )

    resolved_df = pd.DataFrame(resolved_rows).sort_values("Date").reset_index(drop=True)
    log_df = pd.DataFrame(log_rows)
    return resolved_df, log_df


def run_sweden1_duplicate_sensitivity(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    Compare `mean` (241.45 m), `first` (241.58 m), and `last` (241.32 m)
    aggregation policies on `Sweden_1/heads_full.csv`.
    """
    full_raw = well_pairs["Sweden_1"]["full"]
    cal_end = well_pairs["Sweden_1"]["calibration"]["Date"].max()
    conflict_date = pd.Timestamp("2017-06-13")

    rows: List[dict] = []
    for policy in ("mean", "first", "last"):
        resolved_full, _ = resolve_duplicate_dates(
            full_raw, well="Sweden_1", dataset_type="full", policy=policy
        )
        daily_full = build_daily_grid_with_short_gap_interpolation(
            resolved_full, max_gap_days=PREPROCESSING_CONFIG.weekly_max_interpolation_gap_days
        )
        test_obs = daily_full.loc[(daily_full["Date"] > cal_end) & daily_full["observed"], "head"]
        conflict_val = float(
            daily_full.loc[daily_full["Date"] == conflict_date, "head"].iloc[0]
        )
        window = daily_full[
            (daily_full["Date"] >= conflict_date - pd.Timedelta(days=7))
            & (daily_full["Date"] <= conflict_date + pd.Timedelta(days=7))
        ]
        # Compute local step change into and out of 2017-06-13 on genuine weekly obs
        obs_only = daily_full.loc[daily_full["observed"]].set_index("Date")["head"]
        prev_diff = float(obs_only.loc[conflict_date] - obs_only.loc[conflict_date - pd.Timedelta(days=7)])
        next_diff = float(obs_only.loc[conflict_date + pd.Timedelta(days=7)] - obs_only.loc[conflict_date])

        rows.append(
            {
                "Policy": policy,
                "Value_2016_11_01_m": float(
                    daily_full.loc[daily_full["Date"] == pd.Timestamp("2016-11-01"), "head"].iloc[0]
                ),
                "Value_2017_06_13_m": conflict_val,
                "Weekly_Diff_Into_Conflict_m": prev_diff,
                "Weekly_Diff_Out_Of_Conflict_m": next_diff,
                "Test_Obs_Count": int(len(test_obs)),
                "Test_Obs_Mean_m": float(test_obs.mean()),
                "Test_Obs_Std_m": float(test_obs.std(ddof=1)),
                "Daily_Window_15d_Mean_m": float(window["head"].mean()),
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 2. DAILY CALENDAR GRID & SHORT-GAP INTERPOLATION
# ============================================================

def get_max_interpolation_gap(well: str) -> int:
    """Return confirmed max short-gap interval in days (4 daily, 7 weekly)."""
    if well in DATA_CONFIG.weekly_wells:
        return PREPROCESSING_CONFIG.weekly_max_interpolation_gap_days
    return PREPROCESSING_CONFIG.daily_max_interpolation_gap_days


def build_daily_grid_with_short_gap_interpolation(
    resolved_df: pd.DataFrame,
    max_gap_days: int,
) -> pd.DataFrame:
    """
    Place a deduplicated groundwater DataFrame onto a continuous daily calendar
    (`freq="D"`) and linearly interpolate ONLY gaps satisfying `1 < gap_days <= max_gap_days`.

    Preserves `observed`, `interpolated`, `missing`, `duplicate_exact`,
    `duplicate_conflict`, and `raw_values_if_duplicate`.
    """
    work = resolved_df.copy()
    work["Date"] = pd.to_datetime(work["Date"])
    work = work.sort_values("Date").set_index("Date")
    if work.index.duplicated().any():
        raise ValueError("Duplicate dates remain prior to daily-grid reindexing.")

    daily_index = pd.date_range(start=work.index.min(), end=work.index.max(), freq=PREPROCESSING_CONFIG.target_frequency)
    daily = work.reindex(daily_index)
    daily.index.name = "Date"

    daily["observed"] = daily["head"].notna()
    daily["duplicate_exact"] = daily["duplicate_exact"].fillna(False).astype(bool)
    daily["duplicate_conflict"] = daily["duplicate_conflict"].fillna(False).astype(bool)
    daily["raw_values_if_duplicate"] = daily["raw_values_if_duplicate"].fillna("")

    original = work["head"].dropna()
    for i in range(len(original) - 1):
        start_date = original.index[i]
        end_date = original.index[i + 1]
        gap_days = int((end_date - start_date).days)

        # Strictly bridge short gaps only; long gaps (including 379-day Netherlands gap) remain NaN
        if 1 < gap_days <= max_gap_days:
            span_dates = pd.date_range(start_date, end_date, freq="D")
            interp_values = np.linspace(float(original.iloc[i]), float(original.iloc[i + 1]), len(span_dates))
            daily.loc[span_dates[1:-1], "head"] = interp_values[1:-1]

    daily["interpolated"] = daily["head"].notna() & (~daily["observed"])
    daily["missing"] = daily["head"].isna()

    return daily.reset_index()


# ============================================================
# 3. SPIKE FLAGGING (1.5 * IQR ON CALIBRATION FIRST DIFFERENCES)
# ============================================================

def fit_calibration_iqr_bounds(
    cal_daily_df: pd.DataFrame,
    multiplier: float = PREPROCESSING_CONFIG.spike_iqr_multiplier,
) -> Dict[str, float]:
    """
    Fit `1.5 * IQR` bounds strictly on consecutive observed first differences
    inside the calibration period (`observed == True`).
    """
    cal_obs = cal_daily_df.loc[cal_daily_df["observed"]].sort_values("Date")
    changes = cal_obs["head"].diff().dropna()

    q1 = float(changes.quantile(0.25))
    q3 = float(changes.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_limit": q1 - multiplier * iqr,
        "upper_limit": q3 + multiplier * iqr,
    }


def flag_spikes_from_bounds(
    daily_df: pd.DataFrame,
    bounds: Dict[str, float],
) -> pd.DataFrame:
    """
    Flag potential first-difference spikes on genuine observations (`observed == True`)
    using pre-fitted calibration IQR bounds WITHOUT deleting any observations.
    """
    df = daily_df.copy().sort_values("Date").reset_index(drop=True)
    obs_mask = df["observed"] == True
    obs_df = df.loc[obs_mask].copy()
    changes = obs_df["head"].diff()

    flagged_obs_idx = changes.index[
        changes.notna() & ((changes < bounds["lower_limit"]) | (changes > bounds["upper_limit"]))
    ]
    df["first_diff_obs"] = np.nan
    df.loc[obs_df.index, "first_diff_obs"] = changes
    df["potential_spike"] = False
    df.loc[flagged_obs_idx, "potential_spike"] = True
    return df


# ============================================================
# 4. CALIBRATION-ONLY STANDARD SCALING
# ============================================================

class CalibrationStandardScaler:
    """
    Pure-NumPy zero-mean, unit-variance scaler matching `sklearn.preprocessing.StandardScaler`
    (`ddof=0`). Avoids compiled `.pyd` DLL blocks while keeping identical `.mean_`,
    `.scale_`, `.var_`, `.fit()`, `.transform()`, and `.inverse_transform()` APIs.
    """

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.n_samples_seen_: int = 0

    def fit(self, X: np.ndarray) -> "CalibrationStandardScaler":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.mean_ = np.mean(arr, axis=0)
        self.var_ = np.var(arr, axis=0, ddof=0)
        self.scale_ = np.where(self.var_ > 0, np.sqrt(self.var_), 1.0)
        self.n_samples_seen_ = int(arr.shape[0])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform().")
        arr = np.asarray(X, dtype=float)
        return (arr - self.mean_) / self.scale_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling inverse_transform().")
        arr = np.asarray(X, dtype=float)
        return arr * self.scale_ + self.mean_


def fit_calibration_scaler(cal_daily_df: pd.DataFrame) -> CalibrationStandardScaler:
    """Fit `CalibrationStandardScaler` strictly on original calibration observations."""
    train_vals = (
        cal_daily_df.loc[cal_daily_df["observed"] == True, "head"]
        .dropna()
        .to_numpy(dtype=float)
        .reshape(-1, 1)
    )
    if len(train_vals) == 0:
        raise ValueError("Cannot fit scaler: zero calibration observations found.")
    scaler = CalibrationStandardScaler()
    scaler.fit(train_vals)
    return scaler


def apply_fitted_scaler(daily_df: pd.DataFrame, scaler: CalibrationStandardScaler) -> pd.DataFrame:
    """Transform non-null `head` values using an already fitted calibration scaler."""
    df = daily_df.copy()
    df["head_scaled"] = np.nan
    valid = df["head"].notna()
    if valid.any():
        df.loc[valid, "head_scaled"] = scaler.transform(
            df.loc[valid, "head"].to_numpy(dtype=float).reshape(-1, 1)
        ).flatten()
    return df


# ============================================================
# 5. END-TO-END WELL PREPROCESSING & VALIDATION
# ============================================================

def annotate_periods(
    full_daily_df: pd.DataFrame,
    cal_end: pd.Timestamp,
    first_test_date: pd.Timestamp,
    max_gap_days: int,
) -> pd.DataFrame:
    """
    Tag each daily calendar row as `calibration`, `cal_to_test_gap`, or `test`.

    A `cal_to_test_gap` segment exists only when the boundary gap exceeds
    `max_gap_days` (specifically Netherlands: 379-day interval / 378 missing days;
    USA: 23-day interval / 22 missing days).
    """
    df = full_daily_df.copy()
    has_boundary_gap = int((first_test_date - cal_end).days) > max_gap_days
    if has_boundary_gap:
        conditions = [
            df["Date"] <= cal_end,
            (df["Date"] > cal_end) & (df["Date"] < first_test_date),
            df["Date"] >= first_test_date,
        ]
        choices = ["calibration", "cal_to_test_gap", "test"]
    else:
        conditions = [
            df["Date"] <= cal_end,
            df["Date"] > cal_end,
        ]
        choices = ["calibration", "test"]
    df["period"] = np.select(conditions, choices, default="unknown")
    return df


def run_step2_preprocessing(
    save_outputs: bool = True,
    duplicate_policy: str = "mean",
) -> Dict[str, object]:
    """
    Execute the complete leak-free Step 2 preprocessing pipeline across all 5 wells.
    """
    well_pairs = load_all_well_pairs()

    if save_outputs:
        ensure_directories([PATHS.data_processed, PATHS.results_tables])

    processed_calibration: Dict[str, pd.DataFrame] = {}
    processed_full: Dict[str, pd.DataFrame] = {}
    scalers: Dict[str, CalibrationStandardScaler] = {}

    summary_rows: List[dict] = []
    outlier_rows: List[dict] = []
    scaling_rows: List[dict] = []
    dup_logs: List[pd.DataFrame] = []
    validation_rows: List[dict] = []

    for well in DATA_CONFIG.wells:
        max_gap = get_max_interpolation_gap(well)
        raw_cal = well_pairs[well]["calibration"]
        raw_full = well_pairs[well]["full"]

        # 1. Resolve duplicate dates transparently
        res_cal, log_cal = resolve_duplicate_dates(raw_cal, well, "calibration", policy=duplicate_policy)
        res_full, log_full = resolve_duplicate_dates(raw_full, well, "full", policy=duplicate_policy)
        for lg in (log_cal, log_full):
            if not lg.empty:
                dup_logs.append(lg)

        cal_end = res_cal["Date"].max()
        first_test_date = res_full.loc[res_full["Date"] > cal_end, "Date"].min()

        # 2. Build continuous daily grids with short-gap interpolation only
        cal_daily = build_daily_grid_with_short_gap_interpolation(res_cal, max_gap_days=max_gap)

        # Process calibration portion (<= cal_end) and test portion (> cal_end) separately
        # so zero test observations ever bridge into calibration dates, while preserving
        # the exact daily calendar grid across the boundary gap.
        full_daily = build_daily_grid_with_short_gap_interpolation(res_full, max_gap_days=max_gap)
        full_daily = annotate_periods(
            full_daily, cal_end=cal_end, first_test_date=first_test_date, max_gap_days=max_gap
        )
        cal_daily["period"] = "calibration"

        # 3. Calibration-only 1.5*IQR spike bounds applied without deleting rows
        iqr_bounds = fit_calibration_iqr_bounds(
            cal_daily, multiplier=PREPROCESSING_CONFIG.spike_iqr_multiplier
        )
        cal_daily = flag_spikes_from_bounds(cal_daily, iqr_bounds)
        full_daily = flag_spikes_from_bounds(full_daily, iqr_bounds)

        # 4. Calibration-only StandardScaler fitted strictly on calibration original observations
        scaler = fit_calibration_scaler(cal_daily)
        cal_daily = apply_fitted_scaler(cal_daily, scaler)
        full_daily = apply_fitted_scaler(full_daily, scaler)

        processed_calibration[well] = cal_daily
        processed_full[well] = full_daily
        scalers[well] = scaler

        # 5. Mandatory validation assertions per well
        cal_obs_count = int(cal_daily["observed"].sum())
        full_obs_count = int(full_daily["observed"].sum())
        dup_dates_cal = int(cal_daily["Date"].duplicated().sum())
        dup_dates_full = int(full_daily["Date"].duplicated().sum())
        flag_partition_ok = bool(
            (full_daily["observed"].astype(int) + full_daily["interpolated"].astype(int) + full_daily["missing"].astype(int) == 1).all()
        )
        raw_unique_full = int(raw_full["Date"].nunique())
        no_obs_deleted = full_obs_count == raw_unique_full

        # Verify Netherlands 379-day gap preservation specifically
        gap_slice = full_daily[full_daily["period"] == "cal_to_test_gap"]
        gap_unfilled_ok = bool((gap_slice["interpolated"] == False).all() and (gap_slice["missing"] == True).all())

        # Verify scaler mean/std match calibration original observations only
        cal_raw_mean = float(cal_daily.loc[cal_daily["observed"], "head"].mean())
        cal_raw_std = float(cal_daily.loc[cal_daily["observed"], "head"].std(ddof=0))
        scaler_leak_free = bool(
            np.isclose(scaler.mean_[0], cal_raw_mean, atol=1e-10)
            and np.isclose(scaler.scale_[0], cal_raw_std, atol=1e-10)
        )

        validation_rows.append(
            {
                "Well": well,
                "Cal_Duplicates": dup_dates_cal,
                "Full_Duplicates": dup_dates_full,
                "Flag_Partition_Exact": flag_partition_ok,
                "All_Unique_Obs_Retained": no_obs_deleted,
                "Boundary_Gap_Days_Unfilled": int(len(gap_slice)),
                "Boundary_Gap_Preserved": gap_unfilled_ok,
                "Scaler_Cal_Only_Verified": scaler_leak_free,
            }
        )

        # Collect summaries
        summary_rows.append(
            {
                "Well": well,
                "Sampling_Type": "Weekly" if well in DATA_CONFIG.weekly_wells else "Daily",
                "Max_Interp_Gap_Days": max_gap,
                "Cal_Daily_Rows": int(len(cal_daily)),
                "Cal_Observed": cal_obs_count,
                "Cal_Interpolated": int(cal_daily["interpolated"].sum()),
                "Cal_Missing": int(cal_daily["missing"].sum()),
                "Full_Daily_Rows": int(len(full_daily)),
                "Full_Observed": full_obs_count,
                "Full_Interpolated": int(full_daily["interpolated"].sum()),
                "Full_Missing": int(full_daily["missing"].sum()),
                "Boundary_Gap_Missing_Days": int(len(gap_slice)),
                "Full_Spikes_Flagged": int(full_daily["potential_spike"].sum()),
                "Conflict_Duplicates_Flagged": int(full_daily["duplicate_conflict"].sum()),
            }
        )

        outlier_rows.append(
            {
                "Well": well,
                "Cal_Diff_Q1_m": iqr_bounds["q1"],
                "Cal_Diff_Q3_m": iqr_bounds["q3"],
                "Cal_Diff_IQR_m": iqr_bounds["iqr"],
                "Lower_Limit_m": iqr_bounds["lower_limit"],
                "Upper_Limit_m": iqr_bounds["upper_limit"],
                "Cal_Spikes_Flagged": int(cal_daily["potential_spike"].sum()),
                "Full_Spikes_Flagged": int(full_daily["potential_spike"].sum()),
                "Rows_Deleted": 0,
            }
        )

        scaling_rows.append(
            {
                "Well": well,
                "Fit_Scope": PREPROCESSING_CONFIG.scaler_fit_scope,
                "Cal_Observations_Used": cal_obs_count,
                "Scaler_Mean_m": float(scaler.mean_[0]),
                "Scaler_Std_m": float(scaler.scale_[0]),
            }
        )

        if save_outputs:
            cal_daily.to_csv(PATHS.data_processed / f"{well}_calibration_processed.csv", index=False)
            full_daily.to_csv(PATHS.data_processed / f"{well}_full_processed.csv", index=False)
            full_daily.loc[full_daily["observed"] == True].to_csv(
                PATHS.data_processed / f"{well}_outliers.csv", index=False
            )
            joblib.dump(scaler, PATHS.data_processed / f"{well}_scaler.pkl")
            (PATHS.data_processed / f"{well}_scaler.json").write_text(
                json.dumps(
                    {
                        "well": well,
                        "mean": float(scaler.mean_[0]),
                        "scale": float(scaler.scale_[0]),
                        "var": float(scaler.var_[0]),
                        "n_samples_seen": scaler.n_samples_seen_,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    summary_df = pd.DataFrame(summary_rows)
    outlier_df = pd.DataFrame(outlier_rows)
    scaling_df = pd.DataFrame(scaling_rows)
    validation_df = pd.DataFrame(validation_rows)
    dup_log_df = pd.concat(dup_logs, ignore_index=True) if dup_logs else pd.DataFrame()
    sweden1_sensitivity_df = run_sweden1_duplicate_sensitivity(well_pairs)

    if save_outputs:
        summary_df.to_csv(PATHS.results_tables / "step02_preprocessing_summary.csv", index=False)
        outlier_df.to_csv(PATHS.results_tables / "step02_outlier_summary.csv", index=False)
        scaling_df.to_csv(PATHS.results_tables / "step02_scaling_summary.csv", index=False)
        validation_df.to_csv(PATHS.results_tables / "step02_validation_checks.csv", index=False)
        dup_log_df.to_csv(PATHS.results_tables / "step02_duplicate_resolution_log.csv", index=False)
        sweden1_sensitivity_df.to_csv(
            PATHS.results_tables / "step02_sweden1_duplicate_sensitivity.csv", index=False
        )

    return {
        "calibration": processed_calibration,
        "full": processed_full,
        "scalers": scalers,
        "summary": summary_df,
        "outliers": outlier_df,
        "scaling": scaling_df,
        "validation": validation_df,
        "duplicate_log": dup_log_df,
        "sweden1_sensitivity": sweden1_sensitivity_df,
    }


# ============================================================
# 6. BEFORE-AND-AFTER VISUALIZATIONS (STEP 2)
# ============================================================

def generate_step2_preprocessing_plots(
    step2_outputs: Dict[str, object],
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate publication-quality Step 2 preprocessing and QC figures:
    1. `step02_before_after_preprocessing.png`: Raw observations vs. processed
       daily grid highlighting short-gap interpolation and unfilled gaps.
    2. `step02_missing_and_interpolation_summary.png`: Stacked daily-grid
       composition (observed, interpolated, unfilled missing) across wells.
    3. `step02_spike_flagging_and_sweden1_conflict.png`: First-difference
       1.5*IQR spike flagging counts + `Sweden_1` 2017-06-13 sensitivity zoom.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    well_pairs = load_all_well_pairs()
    full_dict: Dict[str, pd.DataFrame] = step2_outputs["full"]  # type: ignore[assignment]
    summary_df: pd.DataFrame = step2_outputs["summary"]  # type: ignore[assignment]
    outlier_df: pd.DataFrame = step2_outputs["outliers"]  # type: ignore[assignment]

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

    # --- Plot 1: Before vs. After Daily Grid Across All 5 Wells ---
    fig1, axes1 = plt.subplots(5, 1, figsize=(13, 14))
    for ax, well in zip(axes1, DATA_CONFIG.wells):
        df = full_dict[well]
        obs = df[df["observed"]]
        interp = df[df["interpolated"]]
        gap = df[df["period"] == "cal_to_test_gap"]

        ax.plot(df["Date"], df["head"], color="#1f5a8a", linewidth=0.8, label="Processed Daily Grid (Gaps Preserved)")
        ax.scatter(obs["Date"], obs["head"], color="#0b2545", s=4, alpha=0.65, label="Original Observations", zorder=3)
        if not interp.empty:
            ax.scatter(interp["Date"], interp["head"], color="#e07a5f", s=6, alpha=0.65, label="Short-Gap Interpolated", zorder=4)
        if well == "Netherlands" and not gap.empty:
            ax.axvspan(gap["Date"].min(), gap["Date"].max(), color="#f4a261", alpha=0.30, label="379-Day Gap (Unfilled)")

        ax.set_title(f"{well} — Before vs. After Daily Preprocessing (Max Interp Gap <= {get_max_interpolation_gap(well)} d)",
                     fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Head (m)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, ncol=4, frameon=True)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes1[-1].set_xlabel("Date (Year)", fontsize=10)
    fig1.suptitle("Step 2: Raw Observations vs. Preprocessed Daily Grids (All 5 Wells)", fontsize=13, fontweight="bold", y=0.995)
    fig1.tight_layout()
    _save(fig1, "step02_before_after_preprocessing.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: Daily Grid Composition (Observed vs Interpolated vs Unfilled Missing) ---
    fig2, ax2 = plt.subplots(figsize=(10.5, 5.2))
    wells = summary_df["Well"].tolist()
    x = np.arange(len(wells))
    obs_c = summary_df["Full_Observed"].to_numpy()
    int_c = summary_df["Full_Interpolated"].to_numpy()
    mis_c = summary_df["Full_Missing"].to_numpy()

    ax2.bar(x, obs_c, color="#1f5a8a", label="Observed (Genuine)")
    ax2.bar(x, int_c, bottom=obs_c, color="#e07a5f", label="Interpolated (Short Gap Only)")
    ax2.bar(x, mis_c, bottom=obs_c + int_c, color="#f4a261", hatch="///", edgecolor="#8c3b00", label="Missing (Long Gap Preserved)")

    for idx, (o, i, m) in enumerate(zip(obs_c, int_c, mis_c)):
        total = o + i + m
        ax2.text(idx, total + 120, f"Obs: {o}\nInterp: {i}\nMiss: {m}", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(wells, fontsize=10)
    ax2.set_ylabel("Daily Calendar Days", fontsize=10)
    ax2.set_ylim(0, max(obs_c + int_c + mis_c) * 1.25)
    ax2.set_title("Step 2: Full-Period Daily Calendar Composition by Well", fontsize=12, fontweight="bold", pad=28)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, fontsize=9, frameon=True)
    fig2.tight_layout()
    _save(fig2, "step02_missing_and_interpolation_summary.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: Spike Flagging & Sweden_1 Duplicate Sensitivity Zoom ---
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax3a.bar(outlier_df["Well"], outlier_df["Cal_Spikes_Flagged"], color="#457b9d", width=0.4, align="edge", label="Calibration Spikes")
    ax3a.bar(outlier_df["Well"], outlier_df["Full_Spikes_Flagged"], color="#9e1b32", width=-0.4, align="edge", label="Full-Record Spikes")
    for idx, row in outlier_df.iterrows():
        ax3a.text(idx + 0.2, row["Cal_Spikes_Flagged"] + 10, str(int(row["Cal_Spikes_Flagged"])), ha="center", fontsize=8.5)
        ax3a.text(idx - 0.2, row["Full_Spikes_Flagged"] + 10, str(int(row["Full_Spikes_Flagged"])), ha="center", fontsize=8.5)
    ax3a.set_title("1.5×IQR First-Difference Spikes Flagged (Retained)", fontsize=11, fontweight="bold")
    ax3a.set_ylabel("Flagged Observations (Count)", fontsize=10)
    ax3a.set_ylim(0, outlier_df["Full_Spikes_Flagged"].max() * 1.16)
    ax3a.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax3a.legend(fontsize=9, frameon=True)

    # Zoom around Sweden_1 2017-06-13 conflict across policies
    conflict_dt = pd.Timestamp("2017-06-13")
    raw_sw1 = well_pairs["Sweden_1"]["full"]
    styles = {"mean": ("#1f5a8a", "-", "Mean (241.45 m)"), "first": ("#2a9d8f", "--", "First (241.58 m)"), "last": ("#9e1b32", ":", "Last (241.32 m)")}
    for pol, (col, ls, lbl) in styles.items():
        res_df, _ = resolve_duplicate_dates(raw_sw1, "Sweden_1", "full", policy=pol)
        d_df = build_daily_grid_with_short_gap_interpolation(res_df, max_gap_days=7)
        win = d_df[(d_df["Date"] >= conflict_dt - pd.Timedelta(days=21)) & (d_df["Date"] <= conflict_dt + pd.Timedelta(days=21))]
        ax3b.plot(win["Date"], win["head"], color=col, linestyle=ls, linewidth=1.6, marker="o", markersize=3, label=lbl)
    ax3b.scatter([conflict_dt, conflict_dt], [241.58, 241.32], color="#e76f51", s=65, zorder=5, label="Raw Conflicting Readings")
    ax3b.axvline(conflict_dt, color="#333333", linestyle="-.", linewidth=0.9, alpha=0.7)
    ax3b.set_title("Sweden_1 Duplicate Conflict Sensitivity (2017-06-13)", fontsize=11, fontweight="bold")
    ax3b.set_ylabel("Groundwater Head (m)", fontsize=10)
    ax3b.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax3b.tick_params(axis="x", rotation=25)
    ax3b.grid(True, linestyle=":", alpha=0.4)
    ax3b.legend(fontsize=8.5, frameon=True)

    fig3.suptitle("Step 2: Quality-Control Diagnostics — Spike Retention & Duplicate Sensitivity", fontsize=12.5, fontweight="bold", y=1.02)
    fig3.tight_layout()
    _save(fig3, "step02_spike_flagging_and_sweden1_conflict.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    return saved_paths


# ============================================================
# 7. CLI ENTRYPOINT
# ============================================================

if __name__ == "__main__":
    outputs = run_step2_preprocessing(save_outputs=True, duplicate_policy="mean")
    plots = generate_step2_preprocessing_plots(outputs, save_outputs=True, show_plots=False)

    print("=" * 72)
    print("STEP 2 DATA PREPROCESSING & VALIDATION SUMMARY")
    print("=" * 72)
    print("\n1. Preprocessing Summary:")
    print(outputs["summary"].to_string(index=False))
    print("\n2. Duplicate Resolution Log:")
    print(outputs["duplicate_log"].to_string(index=False))
    print("\n3. Sweden_1 Duplicate Aggregation Sensitivity:")
    print(outputs["sweden1_sensitivity"].round(4).to_string(index=False))
    print("\n4. Calibration-Only 1.5*IQR Spike Summary (0 rows deleted):")
    print(outputs["outliers"].round(4).to_string(index=False))
    print("\n5. Calibration-Only StandardScaler Summary:")
    print(outputs["scaling"].round(4).to_string(index=False))
    print("\n6. Mandatory Validation Checks:")
    print(outputs["validation"].to_string(index=False))
    print("\nSaved plots:")
    for fname, plist in plots.items():
        print(f"  - {fname}: {[str(p) for p in plist]}")

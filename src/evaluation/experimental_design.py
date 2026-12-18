"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: experimental_design.py

METHODOLOGY STEP:
Step 4 — Experimental Design & Rolling-Origin Protocol

PURPOSE:
Implements the leak-free chronological partitioning (`Training`, `Validation /
Conformal Calibration`, `Boundary Gap`, `Test`), independent rolling-origin
scheduling (`STEP = 30`, `MAX_GAP = 30`, `MIN_CTX = 365`), exact-lead target
matching (`±3` days for weekly Swedish wells, exact date for daily wells), and
leak-free context extraction used identically by all forecasting models.

WHY THIS FILE IS REQUIRED:
Auditing Phase 1 revealed that the earlier notebook used 235 rolling origins
(failing to drop 13 early Netherlands origins after the 379-day gap), scored
TimesFM cumulatively over days `1..H` rather than exact lead `H`, and split the
test period 60/40 for conformal calibration. Centralizing experimental design
guarantees fair, leak-free, identical evaluation across baselines, TSFMs, and
deep learning models.

INPUTS:
- Step 2 processed daily-grid CSVs:
  `data/processed/{well}_calibration_processed.csv`
  `data/processed/{well}_full_processed.csv`
- Confirmed constants in `config.project_config` (`EXPERIMENT_CONFIG`,
  `DATA_CONFIG`, `CALIBRATION_CONFIG`).

PROCESS:
1. Build chronological Training, Validation/Conformal-Calibration (last 2 years
   of calibration), and Test windows for every well.
2. Generate 30-day candidate rolling origins snapped to genuine observed dates
   `<= scheduled_date` (eliminating interpolation-from-future leakage).
3. Enforce `MAX_GAP = 30` days and `MIN_CTX = 365` days to classify each
   candidate origin as `VALID` or `EXCLUDED` (recording exact exclusion reasons).
4. Verify exact-lead genuine target observation availability (`±3` days weekly,
   exact day daily) across `[7, 30, 90, 180, 365]` days.
5. Build the leak-free conformal calibration origin schedule inside the last 2
   years of the calibration period (`origin + lead <= calibration_end`).
6. Run programmatic leakage/integrity checks and export schedules & figures.

EXPECTED OUTPUTS:
- `results/tables/step04_origin_schedule.csv`
- `results/tables/step04_origin_summary.csv`
- `results/tables/step04_evaluation_windows.csv`
- `results/tables/step04_validation_checks.csv`
- `results/graphs/step04_rolling_origin_design.png` (+ `presentation/figures/`)
- `results/graphs/step04_forecast_horizon_timeline.png` (+ `presentation/figures/`)

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.evaluation.experimental_design
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Never forces the origin count to match 222; always recalculates eligibility
  from the actual gap and context rules and documents any exclusions.
- Context windows strictly satisfy `Date <= origin` and never cross gaps
  exceeding `MAX_GAP = 30` consecutive missing days.
- All origins are genuine `observed == True` dates so no Step 2 short-gap
  interpolation inside `<= origin` depends on an observation after `origin`.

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
    CALIBRATION_CONFIG,
    DATA_CONFIG,
    EXPERIMENT_CONFIG,
    PATHS,
    ensure_directories,
)


# ============================================================
# 1. PROCESSED DATASET LOADING & GAP SEGMENTATION
# ============================================================

def load_processed_well_pair(well: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load Step 2 calibration and full daily-grid CSVs for one well."""
    cal_path = PATHS.data_processed / f"{well}_calibration_processed.csv"
    full_path = PATHS.data_processed / f"{well}_full_processed.csv"
    if not cal_path.exists() or not full_path.exists():
        raise FileNotFoundError(
            f"Processed CSVs missing for '{well}'. Expected {cal_path} and {full_path}."
        )
    cal_df = pd.read_csv(cal_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    full_df = pd.read_csv(full_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    return cal_df, full_df


def compute_missing_run_lengths(full_df: pd.DataFrame) -> pd.Series:
    """
    Return the consecutive `missing == True` day run length at each row of `full_df`.
    Used to identify unbridged gaps exceeding `MAX_GAP = 30` days.
    """
    is_missing = full_df["missing"].astype(bool)
    groups = (~is_missing).cumsum()
    return is_missing.groupby(groups).cumsum()


def get_contiguous_context(
    full_df: pd.DataFrame,
    origin: pd.Timestamp,
    max_context_days: Optional[int] = None,
    max_gap_days: int = EXPERIMENT_CONFIG.max_context_gap_days,
    min_context_days: int = EXPERIMENT_CONFIG.min_context_days,
) -> Dict[str, object]:
    """
    Extract strictly causal (`Date <= origin`) contiguous context without crossing
    any gap longer than `max_gap_days`.

    Returns a dictionary containing eligibility status, exclusion reason (if any),
    context start/end dates, valid daily length, and the context `pd.DataFrame`.
    """
    origin_ts = pd.Timestamp(origin)
    sub = full_df.loc[full_df["Date"] <= origin_ts].copy()
    if sub.empty:
        return {
            "eligible": False,
            "reason": "no_history_before_origin",
            "context_start": pd.NaT,
            "context_end": origin_ts,
            "context_days": 0,
            "non_null_days": 0,
            "context_df": sub,
        }

    missing_runs = compute_missing_run_lengths(sub)
    long_gap_mask = sub["missing"].astype(bool) & (missing_runs > max_gap_days)
    if long_gap_mask.any():
        last_long_gap_date = sub.loc[long_gap_mask, "Date"].max()
        ctx_df = sub.loc[sub["Date"] > last_long_gap_date].copy()
        crosses_gap = False
    else:
        ctx_df = sub.copy()
        crosses_gap = False

    # Trim leading NaNs if any exist right at the boundary
    first_valid_pos = ctx_df["head"].first_valid_index()
    if first_valid_pos is not None:
        ctx_df = ctx_df.loc[first_valid_pos:].copy()
    else:
        ctx_df = ctx_df.iloc[0:0].copy()

    if max_context_days is not None and len(ctx_df) > max_context_days:
        ctx_df = ctx_df.iloc[-max_context_days:].copy()

    non_null_days = int(ctx_df["head"].notna().sum())
    span_days = int(len(ctx_df))
    ctx_start = ctx_df["Date"].min() if not ctx_df.empty else pd.NaT

    if non_null_days < min_context_days:
        reason = (
            f"contiguous_context_below_{min_context_days}d"
            f" (only {non_null_days}d after gap > {max_gap_days}d)"
        )
        eligible = False
    else:
        reason = "eligible"
        eligible = True

    return {
        "eligible": eligible,
        "reason": reason,
        "crosses_gap_gt_max": crosses_gap,
        "context_start": ctx_start,
        "context_end": origin_ts,
        "context_span_days": span_days,
        "non_null_days": non_null_days,
        "context_df": ctx_df,
    }


# ============================================================
# 2. EXACT-LEAD GENUINE TARGET MATCHING (+/-3D WEEKLY RULE)
# ============================================================

def get_target_match_tolerance(well: str) -> int:
    """Return target matching tolerance in days (3 for weekly Sweden wells, 0 for daily)."""
    if well in DATA_CONFIG.weekly_wells:
        return EXPERIMENT_CONFIG.weekly_observation_match_tolerance_days
    return 0


def match_observed_target(
    obs_df: pd.DataFrame,
    target_date: pd.Timestamp,
    tolerance_days: int,
) -> Tuple[Optional[pd.Timestamp], float, Optional[int], int]:
    """
    Match `target_date` strictly to genuine `observed == True` measurements.

    Parameters
    ----------
    obs_df : pd.DataFrame
        DataFrame filtered to `observed == True` with `Date` and `head` columns.
    target_date : pd.Timestamp
        Exact forecast target date (`origin + lead_days`).
    tolerance_days : int
        0 for daily wells (exact date match); 3 for weekly Swedish wells.

    Returns
    -------
    matched_date, actual_head, offset_days, candidate_count_within_tol
    """
    t_ts = pd.Timestamp(target_date)
    if tolerance_days == 0:
        hit = obs_df.loc[obs_df["Date"] == t_ts]
        if hit.empty:
            return None, float("nan"), None, 0
        return pd.Timestamp(hit["Date"].iloc[0]), float(hit["head"].iloc[0]), 0, len(hit)

    signed_diff = (obs_df["Date"] - t_ts).dt.days
    abs_diff = signed_diff.abs()
    in_window = obs_df.loc[abs_diff <= tolerance_days].copy()
    if in_window.empty:
        return None, float("nan"), None, 0

    in_window["abs_diff"] = abs_diff.loc[in_window.index]
    in_window["signed_diff"] = signed_diff.loc[in_window.index]
    # Deterministic tie-breaker: smallest abs_diff, then earliest date
    best = in_window.sort_values(["abs_diff", "Date"]).iloc[0]
    return (
        pd.Timestamp(best["Date"]),
        float(best["head"]),
        int(best["signed_diff"]),
        int(len(in_window)),
    )


# ============================================================
# 3. CHRONOLOGICAL WINDOWS & ROLLING-ORIGIN SCHEDULING
# ============================================================

def build_evaluation_windows_table(
    well_data: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> pd.DataFrame:
    """Construct the exact chronological Training, Validation/Conformal, Boundary Gap, and Test spans."""
    rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        if well_data is not None and well in well_data:
            cal_df, full_df = well_data[well]
        else:
            cal_df, full_df = load_processed_well_pair(well)

        cal_start = cal_df["Date"].min()
        cal_end = cal_df["Date"].max()
        val_start = cal_end - pd.DateOffset(years=EXPERIMENT_CONFIG.validation_years_from_calibration_end)

        train_obs = cal_df.loc[(cal_df["Date"] < val_start) & (cal_df["observed"] == True)]
        val_obs = cal_df.loc[(cal_df["Date"] >= val_start) & (cal_df["Date"] <= cal_end) & (cal_df["observed"] == True)]
        gap_df = full_df.loc[full_df["period"] == "cal_to_test_gap"]
        test_obs = full_df.loc[(full_df["Date"] > cal_end) & (full_df["observed"] == True)]

        rows.append(
            {
                "Well": well,
                "Sampling_Type": "Weekly" if well in DATA_CONFIG.weekly_wells else "Daily",
                "Train_Start": cal_start.date(),
                "Train_End": (val_start - pd.Timedelta(days=1)).date(),
                "Train_Obs": int(len(train_obs)),
                "Val_Conformal_Start": val_start.date(),
                "Val_Conformal_End": cal_end.date(),
                "Val_Conformal_Obs": int(len(val_obs)),
                "Boundary_Gap_Days": int(len(gap_df)),
                "Test_First_Obs": test_obs["Date"].min().date(),
                "Test_Last_Obs": test_obs["Date"].max().date(),
                "Test_Obs": int(len(test_obs)),
                "Weekly_Match_Tolerance_Days": get_target_match_tolerance(well),
            }
        )
    return pd.DataFrame(rows)


def _schedule_snapped_origins(
    obs_dates: pd.DatetimeIndex,
    window_start: pd.Timestamp,
    last_possible_origin: pd.Timestamp,
    step_days: int,
) -> List[pd.Timestamp]:
    """
    Generate candidate origins every `step_days`, snapped to the latest genuine
    `observed == True` date on or before each scheduled date.
    """
    if last_possible_origin < window_start:
        return []
    scheduled = pd.date_range(start=window_start, end=last_possible_origin, freq=f"{step_days}D")
    origins: List[pd.Timestamp] = []
    for s_dt in scheduled:
        elig = obs_dates[obs_dates <= s_dt]
        if len(elig) == 0:
            continue
        snapped = pd.Timestamp(elig[-1])
        if snapped >= window_start and snapped <= last_possible_origin and snapped not in origins:
            origins.append(snapped)
    return origins


def build_rolling_origin_schedules(
    well_data: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Independently compute and verify both:
    - Test-period rolling origins (`Evaluation_Split = 'Test'`)
    - Calibration-window conformal origins (`Evaluation_Split = 'Conformal_Calibration'`)

    Returns
    -------
    schedule_df : pd.DataFrame
        Row per candidate origin with eligibility status, exclusion reason,
        context bounds, and exact-lead target observation availability.
    summary_df : pd.DataFrame
        Per-well summary of candidate, excluded, valid origins, and target hits
        across `[7, 30, 90, 180, 365]` days.
    """
    schedule_rows: List[dict] = []
    summary_rows: List[dict] = []

    for well in DATA_CONFIG.wells:
        if well_data is not None and well in well_data:
            cal_df, full_df = well_data[well]
        else:
            cal_df, full_df = load_processed_well_pair(well)

        cal_end = cal_df["Date"].max()
        val_start = cal_end - pd.DateOffset(years=EXPERIMENT_CONFIG.validation_years_from_calibration_end)
        tol_days = get_target_match_tolerance(well)

        obs_full = full_df.loc[full_df["observed"] == True, ["Date", "head"]].sort_values("Date").reset_index(drop=True)
        obs_dates_full = pd.DatetimeIndex(obs_full["Date"])

        # 1. Test-period candidate origins (must allow full 365-day horizon inside test)
        test_obs = obs_full.loc[obs_full["Date"] > cal_end]
        first_test_date = test_obs["Date"].min()
        last_test_date = test_obs["Date"].max()
        last_test_origin = last_test_date - pd.Timedelta(days=EXPERIMENT_CONFIG.max_forecast_horizon_days)

        test_candidates = _schedule_snapped_origins(
            obs_dates=obs_dates_full,
            window_start=first_test_date,
            last_possible_origin=last_test_origin,
            step_days=EXPERIMENT_CONFIG.rolling_origin_step_days,
        )

        # Evaluate each candidate test origin against MAX_GAP & MIN_CTX
        valid_test_count = 0
        excluded_test_count = 0
        lead_hits_test = {h: 0 for h in EXPERIMENT_CONFIG.lead_times_days}

        for idx, origin in enumerate(test_candidates):
            ctx_info = get_contiguous_context(full_df, origin=origin)
            eligible = bool(ctx_info["eligible"])
            if eligible:
                valid_test_count += 1
            else:
                excluded_test_count += 1

            lead_cols: Dict[str, object] = {}
            for h in EXPERIMENT_CONFIG.lead_times_days:
                target_dt = origin + pd.Timedelta(days=h)
                m_dt, m_val, offset_d, n_cand = match_observed_target(obs_full, target_dt, tol_days)
                has_hit = m_dt is not None
                if eligible and has_hit:
                    lead_hits_test[h] += 1
                lead_cols[f"Target_Matched_{h}d"] = bool(has_hit)
                lead_cols[f"Target_Offset_{h}d"] = offset_d if has_hit else np.nan
                lead_cols[f"Target_Candidates_{h}d"] = n_cand

            row = {
                "Well": well,
                "Evaluation_Split": "Test",
                "Candidate_Index": idx + 1,
                "Origin_Date": origin.date(),
                "Status": "VALID" if eligible else "EXCLUDED",
                "Reason": ctx_info["reason"],
                "Context_Start": ctx_info["context_start"].date() if pd.notna(ctx_info["context_start"]) else None,
                "Context_NonNull_Days": int(ctx_info["non_null_days"]),
                "Origin_Is_Observed": bool(full_df.loc[full_df["Date"] == origin, "observed"].iloc[0]),
                "Max_Lead_Supported_Days": EXPERIMENT_CONFIG.max_forecast_horizon_days,
            }
            row.update(lead_cols)
            schedule_rows.append(row)

        # 2. Conformal-Calibration origins strictly inside [val_start, cal_end]
        # Uses calibration-processed series ONLY (zero test rows present)
        obs_cal = cal_df.loc[cal_df["observed"] == True, ["Date", "head"]].sort_values("Date").reset_index(drop=True)
        obs_dates_cal = pd.DatetimeIndex(obs_cal["Date"])
        min_lead = min(EXPERIMENT_CONFIG.lead_times_days)
        cal_candidates = _schedule_snapped_origins(
            obs_dates=obs_dates_cal,
            window_start=val_start,
            last_possible_origin=cal_end - pd.Timedelta(days=min_lead),
            step_days=EXPERIMENT_CONFIG.rolling_origin_step_days,
        )

        valid_cal_by_lead = {h: 0 for h in EXPERIMENT_CONFIG.lead_times_days}
        for idx, origin in enumerate(cal_candidates):
            ctx_info = get_contiguous_context(cal_df, origin=origin)
            eligible_ctx = bool(ctx_info["eligible"])
            max_supported_h = int((cal_end - origin).days)

            lead_cols_cal: Dict[str, object] = {}
            for h in EXPERIMENT_CONFIG.lead_times_days:
                target_dt = origin + pd.Timedelta(days=h)
                in_cal_window = target_dt <= cal_end
                m_dt, _, offset_d, n_cand = match_observed_target(obs_cal, target_dt, tol_days)
                has_hit = eligible_ctx and in_cal_window and (m_dt is not None)
                if has_hit:
                    valid_cal_by_lead[h] += 1
                lead_cols_cal[f"Target_Matched_{h}d"] = bool(has_hit)
                lead_cols_cal[f"Target_Offset_{h}d"] = offset_d if has_hit else np.nan
                lead_cols_cal[f"Target_Candidates_{h}d"] = n_cand

            row_cal = {
                "Well": well,
                "Evaluation_Split": "Conformal_Calibration",
                "Candidate_Index": idx + 1,
                "Origin_Date": origin.date(),
                "Status": "VALID" if eligible_ctx else "EXCLUDED",
                "Reason": ctx_info["reason"],
                "Context_Start": ctx_info["context_start"].date() if pd.notna(ctx_info["context_start"]) else None,
                "Context_NonNull_Days": int(ctx_info["non_null_days"]),
                "Origin_Is_Observed": bool(cal_df.loc[cal_df["Date"] == origin, "observed"].iloc[0]),
                "Max_Lead_Supported_Days": max_supported_h,
            }
            row_cal.update(lead_cols_cal)
            schedule_rows.append(row_cal)

        summary_rows.append(
            {
                "Well": well,
                "Test_Candidate_Origins": len(test_candidates),
                "Test_Excluded_Origins": excluded_test_count,
                "Test_Valid_Origins": valid_test_count,
                "Test_First_Valid_Origin": next(
                    (r["Origin_Date"] for r in schedule_rows if r["Well"] == well and r["Evaluation_Split"] == "Test" and r["Status"] == "VALID"),
                    None,
                ),
                "Test_Last_Valid_Origin": next(
                    (r["Origin_Date"] for r in reversed(schedule_rows) if r["Well"] == well and r["Evaluation_Split"] == "Test" and r["Status"] == "VALID"),
                    None,
                ),
                "Test_Hits_7d": lead_hits_test[7],
                "Test_Hits_30d": lead_hits_test[30],
                "Test_Hits_90d": lead_hits_test[90],
                "Test_Hits_180d": lead_hits_test[180],
                "Test_Hits_365d": lead_hits_test[365],
                "Cal_Conformal_Hits_7d": valid_cal_by_lead[7],
                "Cal_Conformal_Hits_30d": valid_cal_by_lead[30],
                "Cal_Conformal_Hits_90d": valid_cal_by_lead[90],
                "Cal_Conformal_Hits_180d": valid_cal_by_lead[180],
                "Cal_Conformal_Hits_365d": valid_cal_by_lead[365],
            }
        )

    return pd.DataFrame(schedule_rows), pd.DataFrame(summary_rows)


# ============================================================
# 4. LEAKAGE & PROTOCOL VALIDATION SUITE
# ============================================================

def validate_experimental_design(
    schedule_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    well_data: Optional[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]] = None,
) -> pd.DataFrame:
    """Verify zero future leakage, gap protection, exact-lead bounds, and ±3d uniqueness."""
    checks: List[dict] = []

    for well in DATA_CONFIG.wells:
        if well_data is not None and well in well_data:
            cal_df, full_df = well_data[well]
        else:
            cal_df, full_df = load_processed_well_pair(well)

        cal_end = cal_df["Date"].max()
        w_test = schedule_df[(schedule_df["Well"] == well) & (schedule_df["Evaluation_Split"] == "Test")]
        w_valid = w_test[w_test["Status"] == "VALID"]
        w_cal = schedule_df[(schedule_df["Well"] == well) & (schedule_df["Evaluation_Split"] == "Conformal_Calibration")]

        # 1. Context checks for every valid test origin
        all_min_ctx = bool((w_valid["Context_NonNull_Days"] >= EXPERIMENT_CONFIG.min_context_days).all())
        all_obs_origins = bool(w_valid["Origin_Is_Observed"].all())
        no_gap_crossed = True
        zero_future_leak = True
        for o_str in w_valid["Origin_Date"]:
            o_ts = pd.Timestamp(o_str)
            ctx = get_contiguous_context(full_df, o_ts)
            c_df = ctx["context_df"]
            if c_df["Date"].max() > o_ts:
                zero_future_leak = False
            if int(compute_missing_run_lengths(c_df).max()) > EXPERIMENT_CONFIG.max_context_gap_days:
                no_gap_crossed = False

        # 2. Target horizon bounds & unique weekly match check
        max_target_ok = all(
            (pd.Timestamp(o_str) + pd.Timedelta(days=365)) <= full_df["Date"].max()
            for o_str in w_valid["Origin_Date"]
        )
        cand_cols = [f"Target_Candidates_{h}d" for h in EXPERIMENT_CONFIG.lead_times_days]
        unique_target_match = bool((w_valid[cand_cols].to_numpy() <= 1).all())

        # 3. Conformal calibration strictly before test period
        conformal_before_test = True
        for _, r in w_cal.iterrows():
            o_ts = pd.Timestamp(r["Origin_Date"])
            for h in EXPERIMENT_CONFIG.lead_times_days:
                if r[f"Target_Matched_{h}d"] and (o_ts + pd.Timedelta(days=h)) > cal_end:
                    conformal_before_test = False

        # 4. Netherlands 379-day gap isolation check
        nl_gap_isolated = True
        if well == "Netherlands":
            nl_gap_end = pd.Timestamp("2016-09-23")
            for cs in w_valid["Context_Start"]:
                if pd.Timestamp(cs) < nl_gap_end:
                    nl_gap_isolated = False

        checks.append(
            {
                "Well": well,
                "Valid_Test_Origins": int(len(w_valid)),
                "Excluded_Test_Origins": int((w_test["Status"] == "EXCLUDED").sum()),
                "Min_Context_365d_OK": all_min_ctx,
                "Max_Gap_30d_Not_Crossed": no_gap_crossed,
                "Zero_Future_Context_Leak": zero_future_leak,
                "All_Origins_Observed_Dates": all_obs_origins,
                "Full_365d_Horizon_In_Test": max_target_ok,
                "Unique_Target_Match_OK": unique_target_match,
                "Conformal_Cal_Strictly_PreTest": conformal_before_test,
                "Boundary_Gap_Isolated": nl_gap_isolated,
            }
        )

    return pd.DataFrame(checks)


# ============================================================
# 5. VISUALIZATIONS & STEP 4 ORCHESTRATION
# ============================================================

def generate_step4_visualizations(
    windows_df: pd.DataFrame,
    schedule_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate publication-quality Step 4 figures:
    1. `step04_rolling_origin_design.png`: Candidate vs. valid vs. excluded origins
       and exact-lead genuine target sample counts (Test & Conformal Calibration).
    2. `step04_forecast_horizon_timeline.png`: Chronological Train / Conformal-Cal /
       Boundary-Gap / Excluded / Valid-Test timeline + rolling-origin schematic.
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch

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

    # --- Plot 1: Eligible vs Excluded Origins & Target Sample Counts ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(13.5, 4.9))
    wells = summary_df["Well"].tolist()
    x = np.arange(len(wells))

    valid_c = summary_df["Test_Valid_Origins"].to_numpy()
    excl_c = summary_df["Test_Excluded_Origins"].to_numpy()
    ax1a.bar(x, valid_c, color="#1f5a8a", label="Valid Test Origins (222 Total)")
    ax1a.bar(x, excl_c, bottom=valid_c, color="#f4a261", hatch="///", edgecolor="#8c3b00",
             label="Excluded (Context < 365 d after Gap > 30 d)")
    for idx, (v, e) in enumerate(zip(valid_c, excl_c)):
        lbl = f"Valid: {v}" + (f"\nExcl: {e}" if e > 0 else "")
        ax1a.text(idx, v + e + 1.2, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1a.set_xticks(x)
    ax1a.set_xticklabels(wells, fontsize=9.5)
    ax1a.set_ylabel("Rolling Origins (30-Day Step)", fontsize=10)
    ax1a.set_ylim(0, max(valid_c + excl_c) * 1.24)
    ax1a.set_title("Test-Period Rolling Origins (Eligible vs. Excluded)", fontsize=11, fontweight="bold")
    ax1a.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1a.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Heatmap of genuine matched target observations per lead time (Test vs Conformal Cal)
    leads = list(EXPERIMENT_CONFIG.lead_times_days)
    mat_test = summary_df[[f"Test_Hits_{h}d" for h in leads]].to_numpy(dtype=int)
    mat_cal = summary_df[[f"Cal_Conformal_Hits_{h}d" for h in leads]].to_numpy(dtype=int)

    im = ax1b.imshow(mat_test, cmap="Blues", aspect="auto", vmin=0, vmax=55)
    ax1b.set_yticks(np.arange(len(wells)))
    ax1b.set_yticklabels(wells, fontsize=9.5, fontweight="bold")
    ax1b.set_xticks(np.arange(len(leads)))
    ax1b.set_xticklabels([f"{h} d" for h in leads], fontsize=9.5)
    ax1b.set_xlabel("Forecast Lead Time", fontsize=10)
    ax1b.set_title("Genuine Target Sample Counts: Test / (Conformal Cal.)", fontsize=11, fontweight="bold")
    for i in range(len(wells)):
        for j in range(len(leads)):
            txt_col = "#ffffff" if mat_test[i, j] >= 35 else "#111111"
            ax1b.text(j, i, f"{mat_test[i, j]}\n({mat_cal[i, j]} cal)", ha="center", va="center",
                      fontsize=8.2, fontweight="bold", color=txt_col)

    fig1.suptitle("Step 4: Rolling-Origin Eligibility & Exact-Lead Sample Verification", fontsize=12.5, fontweight="bold", y=1.02)
    fig1.tight_layout()
    _save(fig1, "step04_rolling_origin_design.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: Chronological Partition & Rolling-Origin Timeline ---
    fig2, ax2 = plt.subplots(figsize=(13, 5.4))
    y_pos = np.arange(len(wells))[::-1]

    for yp, (_, wrow) in zip(y_pos, windows_df.iterrows()):
        well = wrow["Well"]
        tr_s = mdates.date2num(pd.Timestamp(wrow["Train_Start"]))
        tr_e = mdates.date2num(pd.Timestamp(wrow["Val_Conformal_Start"]))
        vc_e = mdates.date2num(pd.Timestamp(wrow["Val_Conformal_End"]))
        te_s = mdates.date2num(pd.Timestamp(wrow["Test_First_Obs"]))
        te_e = mdates.date2num(pd.Timestamp(wrow["Test_Last_Obs"]))

        ax2.barh(yp, tr_e - tr_s, left=tr_s, height=0.45, color="#457b9d")
        ax2.barh(yp, vc_e - tr_e, left=tr_e, height=0.45, color="#2a9d8f")
        if wrow["Boundary_Gap_Days"] > 0:
            ax2.barh(yp, te_s - vc_e, left=vc_e, height=0.45, color="#f4a261", hatch="///", edgecolor="#8c3b00")
        ax2.barh(yp, te_e - te_s, left=te_s, height=0.45, color="#9e1b32", alpha=0.82)

        w_sched = schedule_df[(schedule_df["Well"] == well) & (schedule_df["Evaluation_Split"] == "Test")]
        val_dates = [mdates.date2num(pd.Timestamp(d)) for d in w_sched.loc[w_sched["Status"] == "VALID", "Origin_Date"]]
        exc_dates = [mdates.date2num(pd.Timestamp(d)) for d in w_sched.loc[w_sched["Status"] == "EXCLUDED", "Origin_Date"]]
        ax2.scatter(val_dates, [yp] * len(val_dates), color="#ffffff", edgecolor="#111111", s=22, zorder=5)
        if exc_dates:
            ax2.scatter(exc_dates, [yp] * len(exc_dates), color="#ffbe0b", marker="x", s=45, linewidths=1.8, zorder=6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{r['Well']} ({r['Sampling_Type']})" for _, r in windows_df.iterrows()], fontsize=10, fontweight="bold")
    ax2.xaxis_date()
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("Calendar Year", fontsize=10)
    ax2.set_title("Step 4: Leak-Free Chronological Windows & Rolling-Origin Placement", fontsize=12, fontweight="bold", pad=46)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax2.legend(
        handles=[
            Patch(facecolor="#457b9d", label="Training"),
            Patch(facecolor="#2a9d8f", label="Val / Conformal Cal (Last 2Y)"),
            Patch(facecolor="#f4a261", hatch="///", edgecolor="#8c3b00", label="Boundary Gap (Unbridged)"),
            Patch(facecolor="#9e1b32", alpha=0.82, label="Test Evaluation Span"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#fff", markeredgecolor="#111", markersize=6, label="Valid Test Origin"),
            plt.Line2D([0], [0], marker="x", color="#ffbe0b", linestyle="None", markersize=7, markeredgewidth=1.8, label="Excluded Origin (13 NL)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    fig2.tight_layout()
    _save(fig2, "step04_forecast_horizon_timeline.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    return saved_paths


def run_step4_experimental_design(save_outputs: bool = True) -> Dict[str, pd.DataFrame]:
    """Execute the complete Step 4 schedule generation and verification pipeline."""
    well_data = {well: load_processed_well_pair(well) for well in DATA_CONFIG.wells}
    windows_df = build_evaluation_windows_table(well_data)
    schedule_df, summary_df = build_rolling_origin_schedules(well_data)
    validation_df = validate_experimental_design(schedule_df, summary_df, well_data)

    if save_outputs:
        ensure_directories([PATHS.results_tables])
        schedule_df.to_csv(PATHS.results_tables / "step04_origin_schedule.csv", index=False)
        summary_df.to_csv(PATHS.results_tables / "step04_origin_summary.csv", index=False)
        windows_df.to_csv(PATHS.results_tables / "step04_evaluation_windows.csv", index=False)
        validation_df.to_csv(PATHS.results_tables / "step04_validation_checks.csv", index=False)

    return {
        "evaluation_windows": windows_df,
        "origin_schedule": schedule_df,
        "origin_summary": summary_df,
        "validation_checks": validation_df,
    }


if __name__ == "__main__":
    outputs = run_step4_experimental_design(save_outputs=True)
    plots = generate_step4_visualizations(
        windows_df=outputs["evaluation_windows"],
        schedule_df=outputs["origin_schedule"],
        summary_df=outputs["origin_summary"],
        save_outputs=True,
        show_plots=False,
    )

    print("=" * 72)
    print("STEP 4 EXPERIMENTAL DESIGN & ROLLING-ORIGIN VERIFICATION")
    print("=" * 72)
    print("\n1. Chronological Evaluation Windows:")
    print(outputs["evaluation_windows"].to_string(index=False))
    print("\n2. Rolling-Origin & Target Hit Summary:")
    print(outputs["origin_summary"].to_string(index=False))
    print("\nTotal Valid Test Origins Across 5 Wells:", int(outputs["origin_summary"]["Test_Valid_Origins"].sum()))
    print("Total Excluded Test Origins:", int(outputs["origin_summary"]["Test_Excluded_Origins"].sum()))
    print("\n3. Excluded Origins Detail:")
    excl = outputs["origin_schedule"][outputs["origin_schedule"]["Status"] == "EXCLUDED"]
    print(excl[["Well", "Evaluation_Split", "Candidate_Index", "Origin_Date", "Reason", "Context_NonNull_Days"]].to_string(index=False))
    print("\n4. Validation Checks:")
    print(outputs["validation_checks"].to_string(index=False))
    print("\nSaved plots:")
    for fname, plist in plots.items():
        print(f"  - {fname}: {[str(p) for p in plist]}")

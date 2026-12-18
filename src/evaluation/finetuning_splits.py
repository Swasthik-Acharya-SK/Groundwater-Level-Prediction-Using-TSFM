"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: finetuning_splits.py

METHODOLOGY STEP:
Step 7B-1 — Shared Fine-Tuning Data Preparation & Leakage Guards

PURPOSE:
Implements the strictly leak-free four-way chronological partitioning
(`Train_Fit`, `Train_Val`, `Val_Conformal`, `Test`) established in Step 7A,
fits `StandardScaler` statistics strictly on genuine `Train_Fit` observations
(`observed == True`), constructs per-well non-mixing sliding-window / sequence
inputs that mask all interpolated and missing targets, preserves Step 3 aquifer
metadata, and enforces programmatic zero-leakage validation checks.

WHY THIS FILE IS REQUIRED:
Reserving Step 4's 2-year `Val_Conformal` window exclusively for Step 9
conformal calibration requires an earlier validation holdout (`Train_Val`) inside
`Training` for early stopping and hyperparameter tuning. Furthermore, `Sweden_1`
and `Sweden_2` daily grids contain ~86% linearly interpolated rows; failing to
mask interpolated targets during training would optimize interpolation artifacts
instead of real aquifer observations.

INPUTS:
- Step 2 processed daily-grid CSVs:
  `data/processed/{well}_calibration_processed.csv`
  `data/processed/{well}_full_processed.csv`
- Step 3 aquifer metadata tables:
  `results/tables/step03_aquifer_metadata_categorical.csv`
  `results/tables/step03_aquifer_metadata_numerical.csv`
- Confirmed constants in `config.project_config`

PROCESS:
1. Partition each well chronologically into:
   - `Train_Fit`: `[cal_start, val_conformal_start - 1 year)`
   - `Train_Val`: `[val_conformal_start - 1 year, val_conformal_start)`
   - `Val_Conformal`: `[val_conformal_start, cal_end]` (reserved untouched)
   - `Test`: `(cal_end, full_end]` (untouched evaluation set)
2. Split `Train_Fit` / `Train_Fit + Train_Val` strictly on gaps `> 30` days.
3. Fit per-well `Train_Fit` mean/std scalers on `observed == True` rows only.
4. Build `target_observed_only` (`head` where `observed == True`, else `np.nan`)
   so gradient updates never train on interpolated values.
5. Verify 6 automated zero-leakage & integrity checks across all 5 wells.

EXPECTED OUTPUTS:
Reusable `WellPartition` objects, independent per-well Chronos-2 training &
validation sequence inputs, `Train_Val` observed origin evaluation tasks, and
a leakage-verification report DataFrame.

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.evaluation.finetuning_splits
(prints partition summary and runs all 6 programmatic leakage checks)

IMPORTANT NOTES:
- Never concatenates multiple monitoring wells into one continuous series.
- Never uses `Val_Conformal` or `Test` rows in scalers, training inputs, or
  early-stopping validation sequences.

============================================================
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, PATHS
from src.evaluation.experimental_design import (
    compute_missing_run_lengths,
    get_target_match_tolerance,
    load_processed_well_pair,
    match_observed_target,
)


# ============================================================
# 1. WELL PARTITION & METADATA STRUCTURES
# ============================================================

@dataclass
class WellPartition:
    """Chronological 4-way split, Train_Fit-only scaler, and Step 3 metadata for one well."""

    well: str
    sampling_type: str
    tolerance_days: int
    aquifer_metadata: Dict[str, Any]
    train_fit_df: pd.DataFrame
    train_val_df: pd.DataFrame
    val_conformal_df: pd.DataFrame
    test_df: pd.DataFrame
    train_fit_mean_m: float
    train_fit_std_m: float
    train_fit_obs_count: int
    train_val_obs_count: int
    val_conformal_obs_count: int
    test_obs_count: int
    train_fit_end: pd.Timestamp
    train_val_start: pd.Timestamp
    train_val_end: pd.Timestamp
    val_conformal_start: pd.Timestamp
    val_conformal_end: pd.Timestamp


def load_aquifer_metadata_map() -> Dict[str, Dict[str, Any]]:
    """Load Step 3 verified aquifer categorical & numerical descriptors per well."""
    cat_path = PATHS.results_tables / "step03_aquifer_metadata_categorical.csv"
    num_path = PATHS.results_tables / "step03_aquifer_metadata_numerical.csv"
    meta_map: Dict[str, Dict[str, Any]] = {w: {"Well": w} for w in DATA_CONFIG.wells}

    if cat_path.exists():
        cat_df = pd.read_csv(cat_path)
        for _, row in cat_df.iterrows():
            w = str(row["Well"])
            if w in meta_map:
                meta_map[w].update(row.to_dict())

    if num_path.exists():
        num_df = pd.read_csv(num_path)
        for _, row in num_df.iterrows():
            w = str(row["Well"])
            if w in meta_map:
                meta_map[w].update(row.to_dict())

    return meta_map


def _add_causal_target_columns(
    df: pd.DataFrame,
    scaler_mean: float,
    scaler_std: float,
) -> pd.DataFrame:
    """
    Append `target_observed_only` (`NaN` on interpolated/missing days) and
    `head_train_fit_scaled` standardized strictly using `Train_Fit` stats.
    """
    out = df.copy()
    is_obs = out["observed"].astype(bool)
    head_vals = out["head"].to_numpy(dtype=np.float32)
    out["target_observed_only"] = np.where(is_obs, head_vals, np.nan).astype(np.float32)
    safe_std = scaler_std if scaler_std > 1e-8 else 1.0
    out["head_train_fit_scaled"] = ((out["head"] - scaler_mean) / safe_std).astype(np.float32)
    out["target_observed_only_scaled"] = np.where(
        is_obs, (head_vals - scaler_mean) / safe_std, np.nan
    ).astype(np.float32)
    return out


def build_four_way_partitions(
    wells: Sequence[str] = DATA_CONFIG.wells,
    train_val_years: int = 1,
    conformal_val_years: int = EXPERIMENT_CONFIG.validation_years_from_calibration_end,
) -> Dict[str, WellPartition]:
    """
    Construct strictly non-overlapping `Train_Fit`, `Train_Val`, `Val_Conformal`,
    and `Test` partitions across all requested wells.
    """
    aquifer_meta_map = load_aquifer_metadata_map()
    partitions: Dict[str, WellPartition] = {}

    for well in wells:
        cal_df, full_df = load_processed_well_pair(well)
        cal_end = pd.Timestamp(cal_df["Date"].max())
        val_conformal_start = cal_end - pd.DateOffset(years=conformal_val_years)

        train_all = cal_df.loc[cal_df["Date"] < val_conformal_start].copy().reset_index(drop=True)
        if train_all.empty:
            raise ValueError(f"Empty Training partition before {val_conformal_start.date()} for {well}.")

        train_end = pd.Timestamp(train_all["Date"].max())
        train_val_start = train_end - pd.DateOffset(years=train_val_years) + pd.Timedelta(days=1)

        raw_fit = train_all.loc[train_all["Date"] < train_val_start].copy().reset_index(drop=True)
        raw_val = train_all.loc[train_all["Date"] >= train_val_start].copy().reset_index(drop=True)
        raw_conf = cal_df.loc[cal_df["Date"] >= val_conformal_start].copy().reset_index(drop=True)
        raw_test = full_df.loc[full_df["Date"] > cal_end].copy().reset_index(drop=True)

        # Fit scaler strictly on genuine Train_Fit observed values
        fit_obs_vals = raw_fit.loc[raw_fit["observed"].astype(bool), "head"].dropna().to_numpy(dtype=float)
        if len(fit_obs_vals) < 30:
            raise ValueError(f"Insufficient genuine Train_Fit observations for {well}: {len(fit_obs_vals)}")
        fit_mean = float(np.mean(fit_obs_vals))
        fit_std = float(np.std(fit_obs_vals, ddof=0))

        fit_df = _add_causal_target_columns(raw_fit, fit_mean, fit_std)
        val_df = _add_causal_target_columns(raw_val, fit_mean, fit_std)
        conf_df = _add_causal_target_columns(raw_conf, fit_mean, fit_std)
        test_df = _add_causal_target_columns(raw_test, fit_mean, fit_std)

        partitions[well] = WellPartition(
            well=well,
            sampling_type="Weekly" if well in DATA_CONFIG.weekly_wells else "Daily",
            tolerance_days=get_target_match_tolerance(well),
            aquifer_metadata=aquifer_meta_map.get(well, {"Well": well}),
            train_fit_df=fit_df,
            train_val_df=val_df,
            val_conformal_df=conf_df,
            test_df=test_df,
            train_fit_mean_m=fit_mean,
            train_fit_std_m=fit_std,
            train_fit_obs_count=int(fit_df["observed"].astype(bool).sum()),
            train_val_obs_count=int(val_df["observed"].astype(bool).sum()),
            val_conformal_obs_count=int(conf_df["observed"].astype(bool).sum()),
            test_obs_count=int(test_df["observed"].astype(bool).sum()),
            train_fit_end=pd.Timestamp(fit_df["Date"].max()),
            train_val_start=pd.Timestamp(val_df["Date"].min()),
            train_val_end=pd.Timestamp(val_df["Date"].max()),
            val_conformal_start=pd.Timestamp(conf_df["Date"].min()),
            val_conformal_end=cal_end,
        )

    return partitions


# ============================================================
# 2. CONTIGUOUS SEGMENTATION & INDEPENDENT PER-WELL INPUTS
# ============================================================

def extract_contiguous_segments(
    df: pd.DataFrame,
    max_gap_days: int = EXPERIMENT_CONFIG.max_context_gap_days,
    min_segment_days: int = EXPERIMENT_CONFIG.min_context_days,
) -> List[pd.DataFrame]:
    """
    Split a chronological DataFrame strictly at gaps exceeding `max_gap_days`
    (`missing == True` run > 30 days) so no model ever bridges long missing gaps.
    """
    ordered = df.sort_values("Date").reset_index(drop=True)
    if ordered.empty:
        return []

    miss_runs = compute_missing_run_lengths(ordered)
    break_mask = ordered["missing"].astype(bool) & (miss_runs > max_gap_days)
    seg_ids = break_mask.cumsum()

    segments: List[pd.DataFrame] = []
    for _, grp in ordered.loc[~break_mask].groupby(seg_ids):
        fv = grp["target_observed_only"].first_valid_index()
        lv = grp["target_observed_only"].last_valid_index()
        if fv is None or lv is None or lv < fv:
            continue
        sub = grp.loc[fv:lv].copy().reset_index(drop=True)
        if len(sub) >= min_segment_days and int(sub["observed"].astype(bool).sum()) >= 30:
            segments.append(sub)
    return segments


def build_chronos_training_corpus(
    partitions: Dict[str, WellPartition],
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    max_gap_days: int = EXPERIMENT_CONFIG.max_context_gap_days,
    min_context_days: int = EXPERIMENT_CONFIG.min_context_days,
    use_observed_only_targets: bool = True,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], pd.DataFrame]:
    """
    Construct independent per-well sequence inputs for `Chronos2Pipeline.fit()`:
    - `train_inputs`: contiguous `Train_Fit` segments ONLY (`Date <= Train_Fit_End`).
    - `val_inputs`: contiguous causal `Train_Fit + Train_Val` segments ending strictly
      at `Train_Val_End` (`< Val_Conformal_Start`), where the trailing `prediction_length`
      days lie inside `Train_Val` and earlier history stays `<= Train_Fit_End`.

    Notes
    -----
    - Independent monitoring wells are NEVER concatenated into one continuous array.
    - When `use_observed_only_targets=True` (default), non-observed rows (`interpolated`
      and `missing`) are `np.nan` so Chronos-2 masks out all interpolated target values.
    """
    target_col = "target_observed_only" if use_observed_only_targets else "head"
    train_inputs: List[Dict[str, np.ndarray]] = []
    val_inputs: List[Dict[str, np.ndarray]] = []
    audit_rows: List[dict] = []

    min_train_len = min_context_days + prediction_length

    for well, part in partitions.items():
        # 1. Training sequences strictly <= Train_Fit_End
        fit_segs = extract_contiguous_segments(
            part.train_fit_df, max_gap_days=max_gap_days, min_segment_days=min_train_len
        )
        for seg_idx, seg in enumerate(fit_segs, start=1):
            arr = seg[target_col].to_numpy(dtype=np.float32)
            assert int(np.isfinite(arr).sum()) > 0
            train_inputs.append({"target": arr})
            audit_rows.append(
                {
                    "Well": well,
                    "Split": "Train_Fit",
                    "Segment_Index": seg_idx,
                    "Start_Date": seg["Date"].min().date(),
                    "End_Date": seg["Date"].max().date(),
                    "Sequence_Length_Days": int(len(arr)),
                    "Genuine_Observed_Points": int(np.isfinite(arr).sum()),
                    "Interpolated_Points_In_Target": 0 if use_observed_only_targets else int(seg["interpolated"].sum()),
                }
            )

        # 2. Validation sequences ending at Train_Val_End (< Val_Conformal_Start)
        # Contains causal history + trailing Train_Val evaluation tail
        combined_train = pd.concat([part.train_fit_df, part.train_val_df], ignore_index=True)
        val_segs = extract_contiguous_segments(
            combined_train, max_gap_days=max_gap_days, min_segment_days=min_train_len
        )
        if val_segs:
            # Take the latest contiguous segment ending inside Train_Val
            tail_seg = val_segs[-1]
            # Keep causal lookback up to max_context_days + prediction_length
            max_val_span = 2048 + prediction_length
            if len(tail_seg) > max_val_span:
                tail_seg = tail_seg.iloc[-max_val_span:].copy().reset_index(drop=True)
            val_arr = tail_seg[target_col].to_numpy(dtype=np.float32)
            val_inputs.append({"target": val_arr})
            audit_rows.append(
                {
                    "Well": well,
                    "Split": "Train_Val",
                    "Segment_Index": len(val_segs),
                    "Start_Date": tail_seg["Date"].min().date(),
                    "End_Date": tail_seg["Date"].max().date(),
                    "Sequence_Length_Days": int(len(val_arr)),
                    "Genuine_Observed_Points": int(np.isfinite(val_arr).sum()),
                    "Interpolated_Points_In_Target": 0 if use_observed_only_targets else int(tail_seg["interpolated"].sum()),
                }
            )

    return train_inputs, val_inputs, pd.DataFrame(audit_rows)


def build_train_val_observed_eval_tasks(
    partitions: Dict[str, WellPartition],
    horizon: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    step_days: int = 30,
    max_context_days: int = 2048,
) -> List[Dict[str, Any]]:
    """
    Build causal evaluation origins strictly inside `Train_Val` where
    `origin + horizon <= train_val_end` (or supporting exact leads `[7..365]` d
    inside `Train_Val` ONLY, never crossing into `Val_Conformal`).
    """
    eval_tasks: List[Dict[str, Any]] = []
    for well, part in partitions.items():
        combined_train = pd.concat([part.train_fit_df, part.train_val_df], ignore_index=True)
        obs_train = (
            combined_train.loc[combined_train["observed"].astype(bool), ["Date", "head"]]
            .dropna()
            .sort_values("Date")
            .reset_index(drop=True)
        )
        obs_dates = pd.DatetimeIndex(obs_train["Date"])
        # Origins strictly >= train_fit_end - horizon? Better: origins inside [train_val_start, train_val_end - 7d]
        last_orig = part.train_val_end - pd.Timedelta(days=7)
        if last_orig < part.train_val_start:
            continue
        sched = pd.date_range(start=part.train_val_start, end=last_orig, freq=f"{step_days}D")
        seen: List[pd.Timestamp] = []
        for s_dt in sched:
            elig = obs_dates[obs_dates <= s_dt]
            if len(elig) == 0:
                continue
            orig = pd.Timestamp(elig[-1])
            if orig < part.train_val_start or orig in seen:
                continue
            seen.append(orig)

            ctx_df = combined_train.loc[combined_train["Date"] <= orig].tail(max_context_days)
            if len(ctx_df) < EXPERIMENT_CONFIG.min_context_days:
                continue

            targets: Dict[int, Dict[str, Any]] = {}
            for h in EXPERIMENT_CONFIG.lead_times_days:
                t_dt = orig + pd.Timedelta(days=int(h))
                if t_dt > part.train_val_end:
                    continue
                m_dt, val, off_d, _ = match_observed_target(obs_train, t_dt, part.tolerance_days)
                if m_dt is not None and np.isfinite(val):
                    targets[int(h)] = {
                        "target_date": t_dt,
                        "matched_date": m_dt,
                        "offset_days": int(off_d),
                        "actual": float(val),
                    }
            if targets:
                eval_tasks.append(
                    {
                        "well": well,
                        "origin_date": orig,
                        "context_start": pd.Timestamp(ctx_df["Date"].min()),
                        "context_end": pd.Timestamp(ctx_df["Date"].max()),
                        "context_values": ctx_df["target_observed_only"].to_numpy(dtype=np.float32),
                        "horizon_targets": targets,
                    }
                )
    return eval_tasks


# ============================================================
# 3. PROGRAMMATIC LEAKAGE & INTEGRITY VALIDATION SUITE
# ============================================================

def validate_finetuning_splits(
    partitions: Dict[str, WellPartition],
    corpus_audit_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Verify all Step 7B-1 Phase 2 data-preparation invariants:
    1. Chronological order across all 4 splits
    2. Zero date overlaps across splits
    3. Gaps > 30 days not bridged inside training/validation splits
    4. No interpolated targets inside `target_observed_only`
    5. Scaler fitted strictly on `Train_Fit` genuine observations
    6. Independent well histories preserved (`Train_Fit` <= `Train_Fit_End`, no conformal/test dates)
    """
    checks: List[dict] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        checks.append(
            {
                "Check_Name": name,
                "Passed": bool(passed),
                "Status": "PASS" if passed else "FAIL",
                "Detail": detail,
            }
        )

    order_ok = True
    overlap_ok = True
    gap_ok = True
    no_interp_target_ok = True
    scaler_ok = True

    for well, p in partitions.items():
        if not (p.train_fit_end < p.train_val_start <= p.train_val_end < p.val_conformal_start <= p.val_conformal_end < pd.Timestamp(p.test_df["Date"].min())):
            order_ok = False

        sets = [
            set(p.train_fit_df["Date"]),
            set(p.train_val_df["Date"]),
            set(p.val_conformal_df["Date"]),
            set(p.test_df["Date"]),
        ]
        total_union = set().union(*sets)
        if len(total_union) != sum(len(s) for s in sets):
            overlap_ok = False

        # Check no gaps > 30d inside Train_Fit / Train_Val contiguous segments
        for sub_df in (p.train_fit_df, p.train_val_df):
            runs = compute_missing_run_lengths(sub_df)
            if (sub_df["missing"].astype(bool) & (runs > EXPERIMENT_CONFIG.max_context_gap_days)).any():
                gap_ok = False

        # Check target_observed_only is strictly NaN whenever observed == False
        for sub_df in (p.train_fit_df, p.train_val_df):
            non_obs = sub_df.loc[~sub_df["observed"].astype(bool), "target_observed_only"]
            if not non_obs.isna().all():
                no_interp_target_ok = False

        # Recompute scaler strictly from Train_Fit genuine observations
        fit_vals = p.train_fit_df.loc[p.train_fit_df["observed"].astype(bool), "head"].dropna().to_numpy(dtype=float)
        if not (
            np.isclose(p.train_fit_mean_m, np.mean(fit_vals), atol=1e-9)
            and np.isclose(p.train_fit_std_m, np.std(fit_vals, ddof=0), atol=1e-9)
        ):
            scaler_ok = False

    _add("Chronological_Four_Way_Ordering", order_ok, f"Verified across {len(partitions)} wells")
    _add("Zero_Partition_Date_Overlaps", overlap_ok, "Disjoint Date sets across Train_Fit, Train_Val, Val_Conformal, Test")
    _add("No_Gaps_Gt_30d_In_Train_Or_Val", gap_ok, "Max consecutive missing run <= 30d inside Train_Fit & Train_Val")
    _add("No_Interpolated_Targets_In_Loss_Array", no_interp_target_ok, "All interpolated & missing rows masked to NaN in target_observed_only")
    _add("Scaler_Fit_Strictly_On_Train_Fit", scaler_ok, "Per-well mean/std match Train_Fit observed values within 1e-9")

    if corpus_audit_df is not None and not corpus_audit_df.empty:
        fit_rows = corpus_audit_df[corpus_audit_df["Split"] == "Train_Fit"]
        val_rows = corpus_audit_df[corpus_audit_df["Split"] == "Train_Val"]
        max_fit_ok = all(
            pd.Timestamp(r["End_Date"]) <= partitions[r["Well"]].train_fit_end
            for _, r in fit_rows.iterrows()
        )
        max_val_ok = all(
            pd.Timestamp(r["End_Date"]) < partitions[r["Well"]].val_conformal_start
            for _, r in val_rows.iterrows()
        )
        zero_interp = int(corpus_audit_df["Interpolated_Points_In_Target"].sum()) == 0
        no_mix = len(fit_rows) == len(partitions) and fit_rows["Well"].nunique() == len(partitions)
        _add(
            "No_ValConformal_Or_Test_In_Corpus",
            bool(max_fit_ok and max_val_ok and zero_interp and no_mix),
            f"fit_max_ok={max_fit_ok}, val_before_conformal={max_val_ok}, interp_targets=0 ({zero_interp}), per_well_separate={no_mix}",
        )

    return pd.DataFrame(checks)


def summarize_partitions_table(partitions: Dict[str, WellPartition]) -> pd.DataFrame:
    """Return a clean inspection table covering all 4 partitions and aquifer traits."""
    rows = []
    for well, p in partitions.items():
        rows.append(
            {
                "Well": well,
                "Sampling": p.sampling_type,
                "Confinement": p.aquifer_metadata.get("Aquifer_Confinement", "Unknown"),
                "Train_Fit_End": p.train_fit_end.date(),
                "Train_Fit_Obs": p.train_fit_obs_count,
                "Train_Val_Span": f"{p.train_val_start.date()}..{p.train_val_end.date()}",
                "Train_Val_Obs": p.train_val_obs_count,
                "Val_Conformal_Span": f"{p.val_conformal_start.date()}..{p.val_conformal_end.date()}",
                "Val_Conformal_Obs": p.val_conformal_obs_count,
                "Test_Obs": p.test_obs_count,
                "Scaler_Mean_m": round(p.train_fit_mean_m, 4),
                "Scaler_Std_m": round(p.train_fit_std_m, 4),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("=" * 72)
    print("STEP 7B-1 SHARED FINE-TUNING SPLIT & LEAKAGE VERIFICATION")
    print("=" * 72)
    parts = build_four_way_partitions()
    train_in, val_in, corpus_df = build_chronos_training_corpus(parts)
    val_checks = validate_finetuning_splits(parts, corpus_df)

    print("\n1. Partition & Aquifer Summary:")
    print(summarize_partitions_table(parts).to_string(index=False))
    print("\n2. Chronos Global Training Corpus Audit (Independent Per-Well Sequences):")
    print(corpus_df.to_string(index=False))
    print("\n3. Leakage & Integrity Checks:")
    print(val_checks[["Check_Name", "Status", "Detail"]].to_string(index=False))

    eval_tasks = build_train_val_observed_eval_tasks(parts)
    print(f"\n4. Causal Train_Val Evaluation Origins Available: {len(eval_tasks)}")
    assert bool(val_checks["Passed"].all())
    print("\nALL STEP 7B-1 DATA PREPARATION CHECKS PASSED.")

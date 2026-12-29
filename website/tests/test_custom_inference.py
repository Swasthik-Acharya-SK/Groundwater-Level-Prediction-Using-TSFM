"""Stage F3 automated verification tests for Chronos-2 Zero-Shot inference, causal backtesting, and metrics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_WEBSITE_ROOT = Path(__file__).resolve().parent.parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from config import PATHS
from utils.chronos_worker import QUANTILE_COLUMNS
from utils.custom_inference import (
    InferenceEnvironmentInfo,
    compute_grid_mase_denominator,
    compute_wis_array,
    detect_inference_environment,
    run_custom_chronos_forecast,
    score_backtest_predictions,
)
from utils.custom_upload import parse_and_diagnose_upload
from utils.custom_validation import validate_custom_upload


def _validate_df(df: pd.DataFrame, freq: str, horizon: int, filename: str, unit: str = "m"):
    parsed = parse_and_diagnose_upload(
        raw_df=df,
        filename=filename,
        file_size_bytes=512,
        date_column="Date",
        measurement_column="head",
        unit=unit,
        confirmed_frequency=freq,
    )
    return validate_custom_upload(parsed, duplicate_policy="reject_conflicts", horizon_steps=horizon)


def test_manual_metrics_and_leakage_isolation() -> None:
    """Verify MAE, RMSE, MASE, WIS, PICP80, and NaN target exclusion against hand-computed arithmetic."""
    pre_dates = pd.date_range("2022-01-01", periods=10, freq="D")
    pre_df = pd.DataFrame(
        {
            "period_date": pre_dates,
            "raw_observation_date": pre_dates,
            "value": [1.0, 2.0, 4.0, 7.0, 11.0, 11.0, 12.0, 14.0, 14.0, 15.0],
            "observed": [True] * 10,
            "interpolated": [False] * 10,
            "missing": [False] * 10,
            "period_status": ["genuine_observed"] * 10,
        }
    )
    # Diffs = [1, 2, 3, 4, 0, 1, 2, 0, 1] -> mean = 14 / 9 = 1.555555...
    scale, method = compute_grid_mase_denominator(pre_df, frequency="Daily")
    assert scale is not None and abs(scale - (14.0 / 9.0)) < 1e-9
    assert "lag_1" in method

    held_dates = pd.date_range("2022-01-11", periods=3, freq="D")
    held_df = pd.DataFrame(
        {
            "period_date": held_dates,
            "raw_observation_date": [held_dates[0], pd.NaT, held_dates[2]],
            "value": [10.0, np.nan, 20.0],  # middle row missing -> MUST BE EXCLUDED!
            "observed": [True, False, True],
            "interpolated": [False, False, False],
            "missing": [False, True, False],
            "period_status": ["genuine_observed", "missing_calendar_gap", "genuine_observed"],
        }
    )
    # Row 0: Actual=10, Q10=9..Q50=11..Q90=13 -> covered (10 in [9,13]), |err|=1.0
    # Row 1: missing NaN (excluded!)
    # Row 2: Actual=20, Q10=16..Q50=18..Q90=19 -> uncovered (20 > 19), |err|=2.0
    q_mat = np.array(
        [
            [9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0],
            [14.0, 14.2, 14.5, 14.8, 15.0, 15.2, 15.5, 15.8, 16.0],
            [16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 18.7, 18.9, 19.0],
        ],
        dtype=float,
    )
    bt_df, bt_metrics = score_backtest_predictions(
        heldout_target_df=held_df,
        q_matrix=q_mat,
        pre_origin_aligned_df=pre_df,
        frequency="Daily",
        origin_date_str="2022-01-10",
        horizon_steps=3,
    )
    assert bt_metrics.available
    assert bt_metrics.evaluation_type == "Single-Origin Causal Holdout"
    assert bt_metrics.matched_observed_count == 2
    assert bt_metrics.excluded_missing_count == 1
    assert pd.isna(bt_df.loc[1, "Abs_Error"])
    assert abs(bt_metrics.mae - 1.5) < 1e-9  # (1 + 2)/2
    assert abs(bt_metrics.rmse - np.sqrt(2.5)) < 1e-9  # sqrt((1 + 4)/2)
    assert abs(bt_metrics.mase - (1.5 / (14.0 / 9.0))) < 1e-9
    assert abs(bt_metrics.picp80_pct - 50.0) < 1e-9  # 1/2 covered
    expected_wis = float(np.mean(compute_wis_array(np.array([10.0, 20.0]), q_mat[[0, 2]])))
    assert abs(bt_metrics.wis - expected_wis) < 1e-9

    # Zero genuine targets -> N/A
    held_empty = held_df.copy()
    held_empty["observed"] = False
    held_empty["value"] = np.nan
    _, bt_na = score_backtest_predictions(held_empty, q_mat, pre_df, "Daily", "2022-01-10", 3)
    assert not bt_na.available
    assert bt_na.mae is None and bt_na.wis is None and "N/A" in bt_na.note


def test_unavailable_environment_never_simulates() -> None:
    d_dates = pd.date_range("2023-01-01", periods=110, freq="D")
    df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": np.linspace(5.0, 6.0, 110)})
    val = _validate_df(df, "Daily", 7, "daily_110.csv")
    fake_missing_env = InferenceEnvironmentInfo(
        inprocess_available=False,
        isolated_worker_python=None,
        worker_script=Path("missing_worker.py"),
        ready=False,
        execution_mode="unavailable",
        reason="Simulated test: torch and chronos missing.",
    )
    res = run_custom_chronos_forecast(val, horizon_steps=7, env_override=fake_missing_env)
    assert not res.ok
    assert res.future_df.empty
    assert "chronos" in (res.error or "").lower()


def test_real_daily_weekly_monthly_benchmark_and_horizons() -> None:
    """Execute genuine Chronos-2 inference across Daily (benchmark Netherlands + short/long), Weekly (Sweden_1), Monthly, and gaps."""
    env_info = detect_inference_environment()
    assert env_info.ready, f"Expected local Chronos environment ready, got: {env_info.reason}"
    print(f"[INFO] Active inference environment: {env_info.execution_mode} ({env_info.reason})")

    # 1. Genuine Netherlands Daily Slice (latest 900 observed rows with gaps kept as NaN) @ 7d and 365d
    nld_full = pd.read_csv(PATHS.processed_well_file("Netherlands"))
    nld_obs = nld_full[nld_full["observed"].astype(bool)][["Date", "head"]].tail(900).copy()
    val_daily_365 = _validate_df(nld_obs, "Daily", 365, "Netherlands_tail900.csv")
    assert val_daily_365.is_valid

    t0 = time.perf_counter()
    res_d365 = run_custom_chronos_forecast(val_daily_365, horizon_steps=365, prefer_gpu=False)
    print(
        f"[TIMING Daily-365 CPU] wall={time.perf_counter()-t0:.2f}s | meta={res_d365.runtime_meta}"
    )
    assert res_d365.ok, res_d365.error
    assert len(res_d365.future_df) == 365
    assert res_d365.backtest_metrics.available
    assert res_d365.backtest_metrics.matched_observed_count > 100
    assert (res_d365.future_df["Prediction_Q50"] == res_d365.future_df["Q50"]).all()
    q_fut = res_d365.future_df[list(QUANTILE_COLUMNS)].to_numpy(dtype=float)
    assert np.isfinite(q_fut).all()
    assert res_d365.backtest_metrics.quantile_crossing_count == 0
    assert int(np.sum(np.any(np.diff(q_fut, axis=1) < -1e-6, axis=1))) == 0

    # Short horizon Daily 7d check
    val_daily_7 = _validate_df(nld_obs, "Daily", 7, "Netherlands_tail900.csv")
    res_d7 = run_custom_chronos_forecast(val_daily_7, horizon_steps=7, prefer_gpu=False)
    assert res_d7.ok and len(res_d7.future_df) == 7
    assert res_d7.backtest_metrics.mae is not None

    # 2. Genuine Sweden_1 Weekly Slice @ 52w (plus 4w verification)
    sw_full = pd.read_csv(PATHS.processed_well_file("Sweden_1"))
    sw_obs = sw_full[sw_full["observed"].astype(bool)][["Date", "head"]].copy()
    val_weekly_52 = _validate_df(sw_obs, "Weekly", 52, "Sweden_1_obs.csv")
    assert val_weekly_52.is_valid
    res_w52 = run_custom_chronos_forecast(val_weekly_52, horizon_steps=52, prefer_gpu=False)
    print(
        f"[TIMING Weekly-52 CPU] backtest_N={res_w52.backtest_metrics.matched_observed_count}/52 "
        f"MAE={res_w52.backtest_metrics.mae:.4f} WIS={res_w52.backtest_metrics.wis:.4f} PICP80={res_w52.backtest_metrics.picp80_pct:.1f}%"
    )
    assert res_w52.ok and len(res_w52.future_df) == 52
    assert res_w52.frequency == "Weekly"
    assert res_w52.backtest_metrics.available and res_w52.backtest_metrics.matched_observed_count >= 40

    # 3. Monthly Groundwater Series with missing internal calendar gap & held-out gap -> 24 months
    m_dates = pd.date_range("2016-01-01", periods=96, freq="MS")
    m_vals = 15.0 + 1.2 * np.sin(2.0 * np.pi * np.arange(96) / 12.0) + np.linspace(0, 0.5, 96)
    m_df = pd.DataFrame({"Date": m_dates.strftime("%Y-%m-%d"), "head": m_vals})
    # Drop 2 interior months in context + 1 month inside held-out tail
    m_df = m_df.drop(index=[25, 26, 85]).reset_index(drop=True)
    val_monthly_24 = _validate_df(m_df, "Monthly", 24, "monthly_96.csv", unit="ft")
    assert val_monthly_24.is_valid
    res_m24 = run_custom_chronos_forecast(val_monthly_24, horizon_steps=24, prefer_gpu=False)
    print(
        f"[TIMING Monthly-24 CPU] unit={res_m24.unit} backtest_N={res_m24.backtest_metrics.matched_observed_count}/24 "
        f"excluded={res_m24.backtest_metrics.excluded_missing_count} MAE={res_m24.backtest_metrics.mae:.4f}"
    )
    assert res_m24.ok and len(res_m24.future_df) == 24
    assert res_m24.unit == "ft"
    assert res_m24.backtest_metrics.matched_observed_count == 23
    assert res_m24.backtest_metrics.excluded_missing_count == 1
    assert res_m24.future_context_nans == 3  # 3 missing calendar months preserved as NaN!


if __name__ == "__main__":
    test_manual_metrics_and_leakage_isolation()
    test_unavailable_environment_never_simulates()
    test_real_daily_weekly_monthly_benchmark_and_horizons()
    print("[PASS] All Stage F3 inference & causal backtest tests passed (3/3 suites).")

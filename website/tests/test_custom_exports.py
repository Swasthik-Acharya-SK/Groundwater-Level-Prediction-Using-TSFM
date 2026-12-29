"""Stage F5 automated verification tests: Forecast CSV, Forecast Summary JSON, and Validation Report exports."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WEBSITE_ROOT = Path(__file__).resolve().parent.parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from utils.chronos_worker import QUANTILE_COLUMNS
from utils.custom_exports import (
    build_export_filenames,
    build_forecast_csv_bytes,
    build_forecast_export_df,
    build_forecast_summary_dict,
    build_forecast_summary_json_bytes,
    build_validation_report_csv_bytes,
    build_validation_report_json_bytes,
)
from utils.custom_inference import run_custom_chronos_forecast
from utils.custom_upload import parse_and_diagnose_upload
from utils.custom_validation import validate_custom_upload


def test_exports_daily_weekly_monthly_and_missing_preservation() -> None:
    # 1. Daily with preserved 3-day missing gap -> verify Forecast CSV + Summary JSON + Validation JSON/CSV
    d_dates = pd.date_range("2022-01-01", periods=140, freq="D")
    d_df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": 14.0 + np.cos(np.linspace(0, 6, 140))})
    d_df = d_df.drop(index=[40, 41, 130]).reset_index(drop=True)  # 2 context gaps + 1 backtest gap

    parsed_d = parse_and_diagnose_upload(
        raw_df=d_df,
        filename="My Site (Daily).csv",
        file_size_bytes=512,
        date_column="Date",
        measurement_column="head",
        unit="m",
        confirmed_frequency="Daily",
    )
    val_d = validate_custom_upload(parsed_d, duplicate_policy="reject_conflicts", horizon_steps=14)
    fc_d = run_custom_chronos_forecast(val_d, horizon_steps=14, prefer_gpu=False)
    assert fc_d.ok

    names = build_export_filenames(parsed_d.filename, "Daily", 14)
    assert names["forecast_csv"] == "My_Site_Daily_daily_h14_chronos2_forecast.csv"
    assert names["validation_json"] == "My_Site_Daily_daily_validation_report.json"

    csv_bytes = build_forecast_csv_bytes(val_d, fc_d)
    exported_df = pd.read_csv(io.BytesIO(csv_bytes))

    expected_cols = [
        "Split",
        "Date",
        "Origin_Date",
        "Actual_Observed",
        "Predicted_Q50",
        *QUANTILE_COLUMNS,
        "Unit",
        "Measurement_Convention",
        "Frequency",
        "Forecast_Horizon",
        "Model",
        "Observed",
        "Interpolated",
    ]
    assert list(exported_df.columns) == expected_cols
    assert set(exported_df["Split"].unique()) == {"Historical", "Backtest", "Future"}
    assert (exported_df["Unit"] == "m").all()
    assert (exported_df["Frequency"] == "Daily").all()
    assert (exported_df["Forecast_Horizon"] == 14).all()
    assert (exported_df["Model"] == "Chronos-2 Zero-Shot").all()
    assert not bool(exported_df["Interpolated"].any())

    # Future rows MUST NEVER label predictions as actual measurements
    fut_rows = exported_df[exported_df["Split"] == "Future"]
    assert len(fut_rows) == 14
    assert fut_rows["Actual_Observed"].isna().all()
    assert (~fut_rows["Observed"].astype(bool)).all()
    assert fut_rows["Predicted_Q50"].notna().all()

    # Missing gap rows in Historical & Backtest must preserve NaN + Observed=False
    hist_gaps = exported_df[(exported_df["Split"] == "Historical") & (~exported_df["Observed"].astype(bool))]
    assert len(hist_gaps) == 2 and hist_gaps["Actual_Observed"].isna().all()
    bt_gaps = exported_df[(exported_df["Split"] == "Backtest") & (~exported_df["Observed"].astype(bool))]
    assert len(bt_gaps) == 1 and bt_gaps["Actual_Observed"].isna().all()

    # Non-overlapping dates across Historical + Backtest + Future
    assert exported_df["Date"].nunique() == len(exported_df)

    # Forecast Summary JSON verification
    summary = json.loads(build_forecast_summary_json_bytes(parsed_d, val_d, fc_d).decode("utf-8"))
    assert summary["model"]["name"] == "Chronos-2 Zero-Shot"
    assert summary["model"]["checkpoint"] == "amazon/chronos-2"
    assert summary["dataset"]["unit"] == "m"
    assert summary["forecast_configuration"]["frequency"] == "Daily"
    assert summary["forecast_configuration"]["horizon_steps"] == 14
    assert summary["backtest_evaluation"]["backtest_type"] == "Single-Origin Causal Holdout"
    assert summary["backtest_evaluation"]["matched_observed_count"] == 13
    assert summary["backtest_evaluation"]["excluded_missing_count"] == 1
    assert summary["uncertainty_disclosure"]["intervals_calibrated"] is False

    # Validation Report JSON & CSV verification
    val_json = json.loads(build_validation_report_json_bytes(val_d.report).decode("utf-8"))
    assert val_json["original_row_count"] == 137
    assert val_json["valid_observation_count"] == 137
    assert val_json["missing_calendar_periods"] == 3
    assert val_json["longest_consecutive_gap"] == 2
    assert len(val_json["checks"]) >= 6

    val_csv = pd.read_csv(io.BytesIO(build_validation_report_csv_bytes(val_d.report)))
    assert {"Section", "Item", "Status", "Detail"}.issubset(val_csv.columns)
    assert "Summary" in val_csv["Section"].values and "Validation Check" in val_csv["Section"].values

    # 2. Weekly (cm) & Monthly (ft) exports preserve cadence and units accurately
    w_df = pd.DataFrame(
        {"Date": pd.date_range("2022-01-02", periods=60, freq="7D").strftime("%Y-%m-%d"), "head": np.linspace(1.0, 2.0, 60)}
    )
    parsed_w = parse_and_diagnose_upload(w_df, "wk.csv", 128, "Date", "head", unit="cm", confirmed_frequency="Weekly")
    val_w = validate_custom_upload(parsed_w, horizon_steps=8)
    fc_w = run_custom_chronos_forecast(val_w, horizon_steps=8, prefer_gpu=False)
    df_w = build_forecast_export_df(val_w, fc_w)
    assert (df_w["Unit"] == "cm").all() and (df_w["Frequency"] == "Weekly").all()

    m_df = pd.DataFrame(
        {"Date": pd.date_range("2020-01-01", periods=36, freq="MS").strftime("%Y-%m-%d"), "head": np.linspace(20.0, 22.0, 36)}
    )
    parsed_m = parse_and_diagnose_upload(
        m_df,
        "mo.csv",
        128,
        "Date",
        "head",
        unit="ft",
        convention="Depth to Water Below Ground Surface (higher = deeper water table)",
        confirmed_frequency="Monthly",
    )
    val_m = validate_custom_upload(parsed_m, horizon_steps=6)
    fc_m = run_custom_chronos_forecast(val_m, horizon_steps=6, prefer_gpu=False)
    df_m = build_forecast_export_df(val_m, fc_m)
    assert (df_m["Unit"] == "ft").all() and (df_m["Frequency"] == "Monthly").all()
    assert "Depth to Water" in str(df_m["Measurement_Convention"].iloc[0])


def test_failed_validation_still_exports_report_but_blocks_forecast_export() -> None:
    bad_df = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=20, freq="D").strftime("%Y-%m-%d"), "head": np.ones(20)})
    parsed_bad = parse_and_diagnose_upload(bad_df, "too_short.csv", 100, "Date", "head", unit="m", confirmed_frequency="Daily")
    val_bad = validate_custom_upload(parsed_bad, horizon_steps=7)
    assert not val_bad.is_valid
    assert val_bad.report.overall_status == "FAIL"

    # Validation report JSON & CSV export must still work cleanly on FAIL datasets
    rep_json = json.loads(build_validation_report_json_bytes(val_bad.report).decode("utf-8"))
    assert rep_json["overall_status"] == "FAIL"
    rep_csv = pd.read_csv(io.BytesIO(build_validation_report_csv_bytes(val_bad.report)))
    assert len(rep_csv) >= 15

    # Forecast export MUST refuse unsuccessful forecast result
    fc_bad = run_custom_chronos_forecast(val_bad, horizon_steps=7, prefer_gpu=False)
    assert not fc_bad.ok
    try:
        build_forecast_csv_bytes(val_bad, fc_bad)
        raise AssertionError("Expected ValueError for failed forecast CSV export")
    except ValueError:
        pass
    try:
        build_forecast_summary_json_bytes(parsed_bad, val_bad, fc_bad)
        raise AssertionError("Expected ValueError for failed forecast summary export")
    except ValueError:
        pass


if __name__ == "__main__":
    test_exports_daily_weekly_monthly_and_missing_preservation()
    test_failed_validation_still_exports_report_but_blocks_forecast_export()
    print("[PASS] All Stage F5 export tests passed (2/2 suites).")

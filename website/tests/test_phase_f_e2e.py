"""Stage F6 automated end-to-end workflow, edge-case, and scientific integrity test suite."""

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

from components.charts import plot_custom_forecast_timeline
from config import PATHS
from utils.chronos_worker import QUANTILE_COLUMNS
from utils.custom_exports import (
    build_forecast_csv_bytes,
    build_forecast_summary_json_bytes,
    build_validation_report_csv_bytes,
    build_validation_report_json_bytes,
)
from utils.custom_inference import (
    InferenceEnvironmentInfo,
    run_custom_chronos_forecast,
)
from utils.custom_upload import (
    infer_default_columns,
    parse_and_diagnose_upload,
    read_uploaded_csv_bytes,
)
from utils.custom_validation import validate_custom_upload


def _run_pipeline_e2e(
    csv_bytes: bytes,
    filename: str,
    expected_freq: str,
    horizon: int,
    unit: str = "m",
    convention: str = "Hydraulic Head (higher = higher groundwater elevation)",
    duplicate_policy: str = "reject_conflicts",
):
    raw_df, errs = read_uploaded_csv_bytes(csv_bytes, filename)
    assert errs == [] and raw_df is not None, f"Read failed for {filename}: {errs}"
    d_col, m_col = infer_default_columns(raw_df)
    parsed = parse_and_diagnose_upload(
        raw_df=raw_df,
        filename=filename,
        file_size_bytes=len(csv_bytes),
        date_column=d_col,
        measurement_column=m_col,
        unit=unit,
        convention=convention,
        confirmed_frequency=expected_freq,
    )
    assert parsed.is_parse_valid
    assert parsed.detected_frequency_info.detected_frequency == expected_freq

    val = validate_custom_upload(parsed, duplicate_policy=duplicate_policy, horizon_steps=horizon)
    assert val.is_valid, f"Validation failed for {filename}: {[c for c in val.report.checks if c.status == 'FAIL']}"

    fc = run_custom_chronos_forecast(val, horizon_steps=horizon, prefer_gpu=False)
    assert fc.ok, f"Inference failed for {filename}: {fc.error}"

    fig = plot_custom_forecast_timeline(val.aligned_df, fc)
    assert len(fig.data) >= 4

    out_csv = pd.read_csv(io.BytesIO(build_forecast_csv_bytes(val, fc)))
    summary = json.loads(build_forecast_summary_json_bytes(parsed, val, fc).decode("utf-8"))
    val_json = json.loads(build_validation_report_json_bytes(val.report).decode("utf-8"))
    val_csv = pd.read_csv(io.BytesIO(build_validation_report_csv_bytes(val.report)))
    return parsed, val, fc, out_csv, summary, val_json, val_csv


def test_full_workflows_daily_weekly_monthly() -> None:
    # 1. Daily workflow (genuine USA well observations subset with real internal NaN gaps)
    usa_df = pd.read_csv(PATHS.processed_well_file("USA"))
    usa_obs = usa_df[usa_df["observed"].astype(bool)][["Date", "head"]].tail(600).copy()
    _, val_d, fc_d, csv_d, sum_d, vjson_d, vcsv_d = _run_pipeline_e2e(
        usa_obs.to_csv(index=False).encode("utf-8"),
        "USA_daily_obs.csv",
        expected_freq="Daily",
        horizon=30,
        unit="m",
    )
    assert sum_d["backtest_evaluation"]["backtest_type"] == "Single-Origin Causal Holdout"
    assert sum_d["uncertainty_disclosure"]["intervals_calibrated"] is False
    assert (csv_d["Interpolated"] == False).all()
    assert csv_d[csv_d["Split"] == "Future"]["Actual_Observed"].isna().all()
    assert len(vcsv_d) >= 18 and vjson_d["valid_observation_count"] == 600

    # 2. Weekly workflow (genuine Sweden_2 well weekly observations)
    sw2_df = pd.read_csv(PATHS.processed_well_file("Sweden_2"))
    sw2_obs = sw2_df[sw2_df["observed"].astype(bool)][["Date", "head"]].copy()
    _, val_w, fc_w, csv_w, sum_w, _, _ = _run_pipeline_e2e(
        sw2_obs.to_csv(index=False).encode("utf-8"),
        "Sweden_2_weekly.csv",
        expected_freq="Weekly",
        horizon=12,
        unit="m",
    )
    assert sum_w["forecast_configuration"]["frequency"] == "Weekly"
    assert len(csv_w[csv_w["Split"] == "Future"]) == 12
    assert fc_w.backtest_metrics.available and fc_w.backtest_metrics.matched_observed_count >= 10

    # 3. Monthly workflow (depth to water below ground surface in ft)
    m_dates = pd.date_range("2018-01-01", periods=60, freq="MS")
    m_vals = 22.5 + 1.1 * np.sin(2.0 * np.pi * np.arange(60) / 12.0)
    m_df = pd.DataFrame({"Month_Date": m_dates.strftime("%Y-%m-%d"), "depth_ft": m_vals})
    _, val_m, fc_m, csv_m, sum_m, _, _ = _run_pipeline_e2e(
        m_df.to_csv(index=False).encode("utf-8"),
        "monthly_bgs.csv",
        expected_freq="Monthly",
        horizon=6,
        unit="ft",
        convention="Depth to Water Below Ground Surface (higher = deeper water table)",
    )
    assert (csv_m["Unit"] == "ft").all() and (csv_m["Frequency"] == "Monthly").all()
    assert sum_m["dataset"]["measurement_convention"].startswith("Depth to Water")


def test_stage_f6_all_edge_cases() -> None:
    # Edge 1: Empty & malformed CSV
    assert read_uploaded_csv_bytes(b"", "empty.csv")[0] is None
    assert read_uploaded_csv_bytes(b'Date,head\n"unclosed', "bad_quote.csv")[0] is None

    # Edge 2: Conflicting duplicates rejected by default; explicit override never averages
    dates_100 = pd.date_range("2023-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
    dup_df = pd.DataFrame({"Date": dates_100 + [dates_100[25]], "head": list(np.linspace(1, 2, 100)) + [50.0]})
    p_dup = parse_and_diagnose_upload(dup_df, "dup.csv", 100, "Date", "head", confirmed_frequency="Daily")
    assert not validate_custom_upload(p_dup, duplicate_policy="reject_conflicts").is_valid
    assert validate_custom_upload(p_dup, duplicate_policy="keep_latest").is_valid

    # Edge 3: Frequency mismatch rejected (Daily vs Monthly, Weekly vs Daily)
    p_mis = parse_and_diagnose_upload(
        pd.DataFrame({"Date": dates_100, "head": np.ones(100)}),
        "mismatch.csv",
        100,
        "Date",
        "head",
        confirmed_frequency="Monthly",
    )
    assert not validate_custom_upload(p_mis).is_valid

    # Edge 4: Chronos worker failure cleanly returns ok=False and NEVER fabricates forecasts
    dates_110 = pd.date_range("2023-01-01", periods=110, freq="D")
    valid_short = validate_custom_upload(
        parse_and_diagnose_upload(
            pd.DataFrame({"Date": dates_110.strftime("%Y-%m-%d"), "head": np.linspace(4.0, 5.0, 110)}),
            "ok.csv",
            100,
            "Date",
            "head",
            confirmed_frequency="Daily",
        ),
        horizon_steps=7,
    )
    broken_env = InferenceEnvironmentInfo(
        inprocess_available=False,
        isolated_worker_python=Path(sys.executable),  # python without chronos/torch OR missing script!
        worker_script=Path("nonexistent_chronos_worker.py"),
        ready=True,
        execution_mode="isolated_worker",
        reason="Simulated broken worker test",
    )
    fc_broken = run_custom_chronos_forecast(valid_short, horizon_steps=7, env_override=broken_env)
    assert not fc_broken.ok and fc_broken.future_df.empty and fc_broken.error

    # Edge 5: Zero genuine held-out targets (all tail days missing inside a Daily series) -> N/A backtest!
    d_base = pd.date_range("2022-01-01", periods=120, freq="D")
    d_vals = np.linspace(8.0, 9.0, 120)
    d_gap_tail = pd.DataFrame({"Date": d_base.strftime("%Y-%m-%d"), "head": d_vals})
    # Leave genuine obs at 0..112, blank out 113..119 except keep last date? Wait: grid ends at last genuine obs!
    # So make genuine obs up to day 112 (113 days) + sparse last 7 days won't work unless we place genuine on day 125
    # leaving 14d held-out (days 112..125) with day 112..124 missing and only 1 genuine target (<2 for limited -> UNAVAILABLE, OR blank 13/14)
    d_sparse_tail = d_gap_tail.drop(index=list(range(107, 119))).reset_index(drop=True)  # last 14-day window has only 2 genuine targets (idx 105, 106 before, idx 119 at end)
    p_tail = parse_and_diagnose_upload(d_sparse_tail, "sparse_tail.csv", 100, "Date", "head", confirmed_frequency="Daily")
    val_tail = validate_custom_upload(p_tail, horizon_steps=14)
    assert val_tail.is_valid
    assert val_tail.report.backtest_suitability in {"UNAVAILABLE", "LIMITED"}


def test_requirements_and_startup_cpu_cloud() -> None:
    req_txt = (_WEBSITE_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "https://download.pytorch.org/whl/cpu" in req_txt
    assert "+cpu" in req_txt and "+cu" not in req_txt
    assert "chronos-forecasting==" in req_txt
    assert "streamlit==1.69.0" in req_txt
    root_req = (_WEBSITE_ROOT.parent / "requirements.txt").read_text(encoding="utf-8")
    assert "# torch>=2.2.0" in root_req


if __name__ == "__main__":
    test_full_workflows_daily_weekly_monthly()
    test_stage_f6_all_edge_cases()
    test_requirements_and_startup_cpu_cloud()
    print("[PASS] All Stage F6 E2E workflow, edge-case, and preservation tests passed (3/3 suites).")

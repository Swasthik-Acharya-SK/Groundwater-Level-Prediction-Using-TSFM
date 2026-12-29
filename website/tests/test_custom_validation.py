"""Stage F2 automated verification tests: strict validation, duplicate policies, gap preservation, and adequacy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WEBSITE_ROOT = Path(__file__).resolve().parent.parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from config import PATHS
from utils.custom_upload import parse_and_diagnose_upload
from utils.custom_validation import validate_custom_upload


def _make_parse(df: pd.DataFrame, freq: str, filename: str = "test.csv"):
    return parse_and_diagnose_upload(
        raw_df=df,
        filename=filename,
        file_size_bytes=512,
        date_column="Date",
        measurement_column="head",
        unit="m",
        confirmed_frequency=freq,
    )


def test_daily_weekly_monthly_valid_with_preserved_gaps() -> None:
    # Daily: 400 days with a genuine 10-day missing gap (no interpolation!)
    d_dates = pd.date_range("2022-01-01", periods=400, freq="D")
    d_vals = 5.0 + np.cos(np.linspace(0, 8, 400))
    d_df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": d_vals})
    d_df = d_df.drop(index=list(range(150, 160))).reset_index(drop=True)  # 390 genuine, 10 missing calendar days
    d_res = validate_custom_upload(_make_parse(d_df, "Daily", "daily_400.csv"), horizon_steps=30)
    assert d_res.is_valid
    assert d_res.report.overall_status == "PASS"
    assert d_res.report.valid_observation_count == 390
    assert d_res.report.total_calendar_periods == 400
    assert d_res.report.missing_calendar_periods == 10
    assert d_res.report.longest_consecutive_gap == 10
    assert not bool(d_res.aligned_df["interpolated"].any())
    assert int(d_res.aligned_df["missing"].sum()) == 10
    assert d_res.report.historical_context_status == "PASS"
    assert d_res.report.backtest_suitability == "SUFFICIENT"

    # Weekly: 60 weeks -> >= 52 minimum, < 104 recommended -> WARNING, still ready
    w_dates = pd.date_range("2023-01-03", periods=60, freq="7D")
    w_df = pd.DataFrame({"Date": w_dates.strftime("%Y-%m-%d"), "head": np.linspace(10.0, 11.5, 60)})
    w_df = w_df.drop(index=[20, 21]).reset_index(drop=True)  # 58 genuine, 2 missing calendar weeks
    w_res = validate_custom_upload(_make_parse(w_df, "Weekly", "weekly_60.csv"), horizon_steps=8)
    assert w_res.is_valid
    assert w_res.report.overall_status == "WARNING"
    assert w_res.report.valid_observation_count == 58
    assert w_res.report.missing_calendar_periods == 2
    assert w_res.report.longest_consecutive_gap == 2
    assert w_res.report.backtest_suitability in {"LIMITED", "SUFFICIENT"}

    # Monthly: 48 months -> >= 48 recommended -> PASS
    m_dates = pd.date_range("2020-01-15", periods=48, freq="MS") + pd.Timedelta(days=14)
    m_df = pd.DataFrame({"Date": m_dates.strftime("%Y-%m-%d"), "head": np.linspace(20.0, 22.0, 48)})
    m_res = validate_custom_upload(_make_parse(m_df, "Monthly", "monthly_48.csv"), horizon_steps=6)
    assert m_res.is_valid
    assert m_res.report.overall_status == "PASS"
    assert m_res.report.valid_observation_count == 48
    assert m_res.report.backtest_suitability == "SUFFICIENT"
    assert len(m_res.report.to_summary_rows()) >= 15
    assert json.loads(m_res.report.to_json())["valid_observation_count"] == 48


def test_duplicate_policies_never_average() -> None:
    d_dates = pd.date_range("2023-01-01", periods=100, freq="D")
    df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": np.linspace(1.0, 2.0, 100)})
    # Inject conflicting duplicate on index 50 (raw value ~1.505, duplicate row 99.0)
    conflict_row = pd.DataFrame({"Date": [df.loc[50, "Date"]], "head": [99.0]})
    df_conf = pd.concat([df, conflict_row], ignore_index=True)

    # Default policy rejects conflicting duplicate!
    res_def = validate_custom_upload(_make_parse(df_conf, "Daily"), duplicate_policy="reject_conflicts")
    assert not res_def.is_valid
    assert res_def.report.overall_status == "FAIL"
    assert res_def.report.duplicate_conflict_count == 1

    # Explicit keep_latest retains 99.0 (NOT averaged with ~1.505!)
    res_latest = validate_custom_upload(_make_parse(df_conf, "Daily"), duplicate_policy="keep_latest")
    assert res_latest.is_valid
    assert res_latest.report.overall_status == "WARNING"
    kept_val_latest = float(
        res_latest.aligned_df.loc[res_latest.aligned_df["period_date"] == pd.Timestamp(df.loc[50, "Date"]), "value"].iloc[0]
    )
    assert kept_val_latest == 99.0

    # Explicit keep_earliest retains original row value (~1.505)
    res_first = validate_custom_upload(_make_parse(df_conf, "Daily"), duplicate_policy="keep_earliest")
    assert res_first.is_valid
    kept_val_first = float(
        res_first.aligned_df.loc[res_first.aligned_df["period_date"] == pd.Timestamp(df.loc[50, "Date"]), "value"].iloc[0]
    )
    assert abs(kept_val_first - float(df.loc[50, "head"])) < 1e-9

    # Exact identical duplicate copy under reject_conflicts deduplicates cleanly
    exact_row = pd.DataFrame({"Date": [df.loc[50, "Date"]], "head": [df.loc[50, "head"]]})
    df_exact = pd.concat([df, exact_row], ignore_index=True)
    res_exact = validate_custom_upload(_make_parse(df_exact, "Daily"), duplicate_policy="reject_conflicts")
    assert res_exact.is_valid
    res_no_dups = validate_custom_upload(_make_parse(df_exact, "Daily"), duplicate_policy="reject_any")
    assert not res_no_dups.is_valid


def test_rejections_insufficient_mismatch_excessive_gaps_and_irregular() -> None:
    # 1. Insufficient history (< 90 Daily, < 52 Weekly, < 24 Monthly)
    d_short = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d"), "head": np.ones(60)})
    assert not validate_custom_upload(_make_parse(d_short, "Daily")).is_valid

    w_short = pd.DataFrame({"Date": pd.date_range("2024-01-07", periods=30, freq="7D").strftime("%Y-%m-%d"), "head": np.ones(30)})
    assert not validate_custom_upload(_make_parse(w_short, "Weekly")).is_valid

    m_short = pd.DataFrame({"Date": pd.date_range("2023-01-01", periods=18, freq="MS").strftime("%Y-%m-%d"), "head": np.ones(18)})
    assert not validate_custom_upload(_make_parse(m_short, "Monthly")).is_valid

    # 2. Cross-frequency mismatch (Daily series submitted as Monthly must FAIL!)
    d_120 = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=120, freq="D").strftime("%Y-%m-%d"), "head": np.linspace(1, 2, 120)})
    res_mismatch = validate_custom_upload(_make_parse(d_120, "Monthly"))
    assert not res_mismatch.is_valid
    assert any(c.status == "FAIL" and "Compatibility" in c.check_name for c in res_mismatch.report.checks)

    # 3. Irregular random spacing -> FAIL
    irr_dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(np.cumsum(np.tile([1, 4, 15, 2, 23, 9], 20)), unit="D")
    irr_df = pd.DataFrame({"Date": irr_dates.strftime("%Y-%m-%d"), "head": np.linspace(1, 10, len(irr_dates))})
    res_irr = validate_custom_upload(_make_parse(irr_df, "Daily"))
    assert not res_irr.is_valid

    # 4. Excessive missing calendar periods (> 55% NaN) -> FAIL
    sparse_dates = pd.date_range("2022-01-01", periods=300, freq="D")[::3]  # 100 obs over 298 days = 66.4% missing!
    sparse_df = pd.DataFrame({"Date": sparse_dates.strftime("%Y-%m-%d"), "head": np.linspace(2.0, 3.0, len(sparse_dates))})
    res_sparse = validate_custom_upload(_make_parse(sparse_df, "Daily"))
    # Even if frequency detection classifies sparse 3d steps as irregular/missing, must fail cleanly
    assert not res_sparse.is_valid


def test_real_sweden1_weekly_preserved_without_interpolation() -> None:
    sw_df = pd.read_csv(PATHS.processed_well_file("Sweden_1"))
    genuine_only = sw_df[sw_df["observed"].astype(bool)][["Date", "head"]].copy()
    res = validate_custom_upload(_make_parse(genuine_only, "Weekly", "Sweden1_obs.csv"), horizon_steps=12)
    assert res.is_valid
    assert res.report.confirmed_frequency == "Weekly"
    assert not bool(res.aligned_df["interpolated"].any())
    assert res.report.backtest_suitability == "SUFFICIENT"


if __name__ == "__main__":
    test_daily_weekly_monthly_valid_with_preserved_gaps()
    test_duplicate_policies_never_average()
    test_rejections_insufficient_mismatch_excessive_gaps_and_irregular()
    test_real_sweden1_weekly_preserved_without_interpolation()
    print("[PASS] All Stage F2 validation tests passed (4/4 test groups).")

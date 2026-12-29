"""Stage F1 automated verification tests for custom CSV upload, parsing, and frequency detection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WEBSITE_ROOT = Path(__file__).resolve().parent.parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from components.charts import plot_uploaded_groundwater_series
from utils.custom_upload import (
    infer_default_columns,
    parse_and_diagnose_upload,
    read_uploaded_csv_bytes,
)


def test_daily_weekly_monthly_frequency_detection() -> None:
    # 1. Daily series (with 2 explicit blanks to ensure genuine count and detection remain clean)
    d_dates = pd.date_range("2021-01-01", periods=120, freq="D")
    d_vals = 10.0 + np.sin(np.linspace(0, 6, 120))
    d_df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": d_vals})
    d_df.loc[10, "head"] = np.nan
    d_df.loc[11, "head"] = np.nan
    d_res = parse_and_diagnose_upload(
        raw_df=d_df,
        filename="daily_sample.csv",
        file_size_bytes=1024,
        date_column="Date",
        measurement_column="head",
        unit="m",
        confirmed_frequency="Daily",
    )
    assert d_res.is_parse_valid
    assert d_res.detected_frequency_info.detected_frequency == "Daily"
    assert d_res.detected_frequency_info.confidence == "high"
    assert d_res.valid_pair_count == 118
    assert d_res.missing_value_count == 2

    # 2. Weekly series
    w_dates = pd.date_range("2020-01-05", periods=80, freq="7D")
    w_df = pd.DataFrame({"obs_date": w_dates.strftime("%Y-%m-%d"), "water_level": np.linspace(5.0, 7.0, 80)})
    w_res = parse_and_diagnose_upload(
        raw_df=w_df,
        filename="weekly_sample.csv",
        file_size_bytes=1024,
        date_column="obs_date",
        measurement_column="water_level",
        unit="cm",
        confirmed_frequency="Weekly",
    )
    assert w_res.is_parse_valid
    assert w_res.detected_frequency_info.detected_frequency == "Weekly"
    assert w_res.detected_frequency_info.confidence == "high"
    assert w_res.valid_pair_count == 80

    # 3. Monthly series
    m_dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    m_df = pd.DataFrame({"Month": m_dates.strftime("%Y-%m-%d"), "dtw_ft": np.linspace(18.0, 22.0, 48)})
    m_res = parse_and_diagnose_upload(
        raw_df=m_df,
        filename="monthly_sample.csv",
        file_size_bytes=1024,
        date_column="Month",
        measurement_column="dtw_ft",
        unit="ft",
        convention="Depth to Water Below Ground Surface (higher = deeper water table)",
        confirmed_frequency="Monthly",
    )
    assert m_res.is_parse_valid
    assert m_res.detected_frequency_info.detected_frequency == "Monthly"
    assert m_res.detected_frequency_info.confidence == "high"
    assert m_res.valid_pair_count == 48

    # Plot builder smoke check across cadences
    fig = plot_uploaded_groundwater_series(
        genuine_df=m_res.genuine_df,
        filename="monthly_sample.csv",
        frequency=m_res.confirmed_frequency,
        unit=m_res.unit,
        convention=m_res.convention,
    )
    assert len(fig.data) == 1


def test_duplicate_nonnumeric_invalid_dates_and_cadence_mismatch() -> None:
    csv_text = (
        "obs_date,head\n"
        "2023-01-01,12.5\n"
        "2023-01-02,12.6\n"
        "2023-01-02,12.9\n"  # conflicting duplicate date
        "not_a_date,13.0\n"  # invalid date
        "2023-01-04,ND\n"  # non-numeric measurement
        "2023-01-05,\n"  # blank missing measurement
        "2023-01-06,12.8\n"
        "2023-01-07,12.7\n"
        "2023-01-08,12.9\n"
    ).encode("utf-8")

    raw_df, errs = read_uploaded_csv_bytes(csv_text, "messy.csv")
    assert errs == [] and raw_df is not None
    d_col, m_col = infer_default_columns(raw_df)
    assert d_col == "obs_date" and m_col == "head"

    res = parse_and_diagnose_upload(
        raw_df=raw_df,
        filename="messy.csv",
        file_size_bytes=len(csv_text),
        date_column=d_col,
        measurement_column=m_col,
        unit="m",
        confirmed_frequency="Monthly",  # intentional mismatch against Daily evidence
    )
    assert res.invalid_date_count == 1
    assert res.non_numeric_count == 1
    assert res.missing_value_count == 1
    assert res.duplicate_date_count == 1
    assert res.duplicate_value_conflict_count == 1
    assert res.valid_pair_count == 6
    assert any("Frequency mismatch" in w for w in res.warnings)


def test_reject_invalid_csv_inputs() -> None:
    # Empty file
    df_empty, errs_empty = read_uploaded_csv_bytes(b"", "empty.csv")
    assert df_empty is None and len(errs_empty) == 1

    # Single-column CSV
    df_one, errs_one = read_uploaded_csv_bytes(b"head\n1.2\n1.3\n", "one_col.csv")
    assert df_one is None and "column" in errs_one[0].lower()

    # Header-only CSV
    df_hdr, errs_hdr = read_uploaded_csv_bytes(b"Date,head\n", "header_only.csv")
    assert df_hdr is None and "zero data rows" in errs_hdr[0].lower()

    # All non-numeric values
    bad_df = pd.DataFrame({"Date": ["2023-01-01", "2023-01-02"], "head": ["foo", "bar"]})
    bad_res = parse_and_diagnose_upload(
        raw_df=bad_df,
        filename="all_bad.csv",
        file_size_bytes=128,
        date_column="Date",
        measurement_column="head",
    )
    assert not bad_res.is_parse_valid
    assert bad_res.non_numeric_count == 2


def test_benchmark_preservation_and_real_well_csv() -> None:
    # Verify real project processed well CSV parses cleanly without mutating anything on disk
    from config import PATHS

    nld_df = pd.read_csv(PATHS.processed_well_file("Netherlands"))
    genuine_only = nld_df[nld_df["observed"].astype(bool)][["Date", "head"]].copy()
    d_col, m_col = infer_default_columns(genuine_only)
    res = parse_and_diagnose_upload(
        raw_df=genuine_only,
        filename="Netherlands_observed.csv",
        file_size_bytes=0,
        date_column=d_col,
        measurement_column=m_col,
    )
    assert res.is_parse_valid
    assert res.detected_frequency_info.detected_frequency == "Daily"
    assert res.duplicate_date_count == 0


if __name__ == "__main__":
    test_daily_weekly_monthly_frequency_detection()
    test_duplicate_nonnumeric_invalid_dates_and_cadence_mismatch()
    test_reject_invalid_csv_inputs()
    test_benchmark_preservation_and_real_well_csv()
    print("[PASS] All Stage F1 tests passed (4/4 test groups).")

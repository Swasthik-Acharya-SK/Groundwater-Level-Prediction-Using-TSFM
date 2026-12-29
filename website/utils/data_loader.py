"""Cached read-only CSV loaders and integrity validators for the Groundwater TSFM app."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd
import streamlit as st

from config import (
    ALL_WELLS,
    COUNTRY_METADATA,
    COUNTRY_ORDER,
    HORIZONS_DAYS,
    PATHS,
    REQUIRED_AQUIFER_METADATA_COLS,
    REQUIRED_CALIBRATED_TEST_COLS,
    REQUIRED_OBS_COLS,
    REQUIRED_SUMMARY_COLS,
    REQUIRED_UNIFIED_TEST_COLS,
    REQUIRED_WELL_METADATA_COLS,
)


def _assert_file_and_columns(
    path: Path,
    df: pd.DataFrame,
    required_cols: Sequence[str],
    label: str,
) -> None:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{label} ({path.name}) is missing required columns: {missing}")


@st.cache_data(show_spinner=False)
def load_well_metadata() -> pd.DataFrame:
    if not PATHS.well_metadata.exists():
        raise FileNotFoundError(f"Missing well metadata file: {PATHS.well_metadata}")
    df = pd.read_csv(PATHS.well_metadata)
    _assert_file_and_columns(PATHS.well_metadata, df, REQUIRED_WELL_METADATA_COLS, "Well metadata")
    return df


@st.cache_data(show_spinner=False)
def load_aquifer_metadata() -> pd.DataFrame:
    if not PATHS.aquifer_metadata.exists():
        raise FileNotFoundError(f"Missing aquifer metadata file: {PATHS.aquifer_metadata}")
    df = pd.read_csv(PATHS.aquifer_metadata)
    _assert_file_and_columns(PATHS.aquifer_metadata, df, REQUIRED_AQUIFER_METADATA_COLS, "Aquifer metadata")
    return df


@st.cache_data(show_spinner=False)
def load_well_observations(well: str, observed_only: bool = False) -> pd.DataFrame:
    if well not in ALL_WELLS:
        raise ValueError(f"Unknown well '{well}'. Expected one of {ALL_WELLS}.")
    path = PATHS.processed_well_file(well)
    if not path.exists():
        raise FileNotFoundError(f"Missing processed observation file for {well}: {path}")
    df = pd.read_csv(path)
    _assert_file_and_columns(path, df, REQUIRED_OBS_COLS, f"{well} observations")
    df["Date"] = pd.to_datetime(df["Date"])
    if observed_only:
        df = df[df["observed"].astype(bool)].copy()
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_origin_schedule() -> pd.DataFrame:
    if not PATHS.origin_schedule.exists():
        raise FileNotFoundError(f"Missing origin schedule file: {PATHS.origin_schedule}")
    return pd.read_csv(PATHS.origin_schedule)


@st.cache_data(show_spinner=False)
def load_unified_test_predictions() -> pd.DataFrame:
    if not PATHS.unified_test_predictions.exists():
        raise FileNotFoundError(f"Missing unified test predictions file: {PATHS.unified_test_predictions}")
    df = pd.read_csv(PATHS.unified_test_predictions)
    _assert_file_and_columns(
        PATHS.unified_test_predictions,
        df,
        REQUIRED_UNIFIED_TEST_COLS,
        "Unified test predictions",
    )
    return df


@st.cache_data(show_spinner=False)
def load_calibrated_test_predictions() -> pd.DataFrame:
    if not PATHS.calibrated_test_predictions.exists():
        raise FileNotFoundError(f"Missing calibrated test predictions file: {PATHS.calibrated_test_predictions}")
    df = pd.read_csv(PATHS.calibrated_test_predictions)
    _assert_file_and_columns(
        PATHS.calibrated_test_predictions,
        df,
        REQUIRED_CALIBRATED_TEST_COLS,
        "Calibrated test predictions",
    )
    return df


@st.cache_data(show_spinner=False)
def load_final_results_summary() -> pd.DataFrame:
    if not PATHS.final_results_summary.exists():
        raise FileNotFoundError(f"Missing final results summary file: {PATHS.final_results_summary}")
    df = pd.read_csv(PATHS.final_results_summary)
    _assert_file_and_columns(
        PATHS.final_results_summary,
        df,
        REQUIRED_SUMMARY_COLS,
        "Final results summary",
    )
    return df


@st.cache_data(show_spinner=False)
def get_well_overview_table() -> pd.DataFrame:
    """Join step01/step03 metadata with genuine observation counts and Test target counts."""
    well_meta = load_well_metadata()
    aq_meta = load_aquifer_metadata()
    test_preds = load_unified_test_predictions()

    # Use one complete 10-model benchmark slice to summarize well-level Test counts
    ref_model = "Chronos-2 Global LoRA"
    ref_preds = test_preds[test_preds["Model"] == ref_model]

    country_by_well = {
        well: country
        for country in COUNTRY_ORDER
        for well in COUNTRY_METADATA[country]["wells"]
    }

    rows: List[Dict[str, Any]] = []
    for well in ALL_WELLS:
        wm = well_meta[well_meta["Well"] == well].iloc[0]
        am = aq_meta[aq_meta["Well"] == well].iloc[0]
        obs_df = load_well_observations(well, observed_only=False)
        genuine_df = obs_df[obs_df["observed"].astype(bool)]
        w_pred = ref_preds[ref_preds["Well"] == well]

        rows.append(
            {
                "Country": country_by_well[well],
                "Well": well,
                "Location_Region": str(am["Location_Region"]),
                "Sampling_Type": str(wm["Sampling_Type"]),
                "Unit": str(wm["Unit"]),
                "Latitude": float(wm["Latitude"]),
                "Longitude": float(wm["Longitude"]),
                "Aquifer_Confinement": str(am["Aquifer_Confinement"]),
                "Geological_Formation": str(am["Geological_Formation"]),
                "Full_Start": genuine_df["Date"].min().strftime("%Y-%m-%d"),
                "Full_End": genuine_df["Date"].max().strftime("%Y-%m-%d"),
                "Genuine_Observed_Count": int(len(genuine_df)),
                "Daily_Grid_Rows": int(len(obs_df)),
                "Test_Origins": int(w_pred["Origin_Date"].nunique()),
                "Test_Matched_Targets": int(len(w_pred)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def validate_all_datasets() -> Dict[str, Any]:
    """Run startup validation across paths, schemas, coordinates, and key non-null rules."""
    checks: List[Dict[str, Any]] = []

    well_meta = load_well_metadata()
    aq_meta = load_aquifer_metadata()
    coords_valid = bool(
        well_meta["Latitude"].notna().all()
        and well_meta["Longitude"].notna().all()
        and aq_meta["Latitude"].notna().all()
        and aq_meta["Longitude"].notna().all()
        and set(well_meta["Well"]) == set(ALL_WELLS)
    )
    checks.append(
        {
            "Check": "Well & Aquifer Metadata (5 Wells + Exact Coordinates)",
            "Status": "PASS" if coords_valid else "FAIL",
            "Detail": f"{len(well_meta)} wells, valid Lat/Lon={coords_valid}",
        }
    )

    obs_total_genuine = 0
    obs_ok = True
    for well in ALL_WELLS:
        df_obs = load_well_observations(well, observed_only=False)
        genuine = df_obs[df_obs["observed"].astype(bool)]
        if len(genuine) == 0 or genuine["head"].isna().any():
            obs_ok = False
        obs_total_genuine += len(genuine)
    checks.append(
        {
            "Check": "Processed Full Observations (observed == True non-null head)",
            "Status": "PASS" if obs_ok else "FAIL",
            "Detail": f"5 CSVs loaded, {obs_total_genuine:,} genuine measured points",
        }
    )

    u_df = load_unified_test_predictions()
    u_key_cols = ["Well", "Model", "Origin_Date", "Horizon", "Target_Date", "Actual", "Prediction"]
    u_ok = bool(
        u_df[u_key_cols].notna().all().all()
        and u_df["Target_Is_Observed"].astype(bool).all()
        and u_df["Model"].nunique() == 10
        and tuple(sorted(u_df["Horizon"].unique())) == HORIZONS_DAYS
    )
    checks.append(
        {
            "Check": "Unified Test Predictions (step08_unified_test_predictions.csv)",
            "Status": "PASS" if u_ok else "FAIL",
            "Detail": f"{len(u_df):,} rows · {u_df['Model'].nunique()} models · {u_df['Well'].nunique()} wells",
        }
    )

    c_df = load_calibrated_test_predictions()
    c_key_cols = ["Well", "Model", "Origin_Date", "Horizon", "Actual", "Q10_Cal", "Q50_Cal", "Q90_Cal"]
    c_ok = bool(
        c_df[c_key_cols].notna().all().all()
        and c_df["Model"].nunique() == 7
        and len(c_df) == 7735
    )
    checks.append(
        {
            "Check": "Calibrated Test Predictions (step09c_calibrated_test_predictions.csv)",
            "Status": "PASS" if c_ok else "FAIL",
            "Detail": f"{len(c_df):,} rows · {c_df['Model'].nunique()} probabilistic models",
        }
    )

    s_df = load_final_results_summary()
    overall_rows = s_df[s_df["Aggregation_Scope"] == "Overall"]
    s_ok = bool(len(overall_rows) == 10 and len(s_df) == 110)
    checks.append(
        {
            "Check": "Final Evaluation Summary (Final_Results_Summary.csv)",
            "Status": "PASS" if s_ok else "FAIL",
            "Detail": f"{len(s_df)} summary rows ({len(overall_rows)} Overall models)",
        }
    )

    sched_df = load_origin_schedule()
    valid_test_origins = int(
        len(sched_df[(sched_df["Evaluation_Split"] == "Test") & (sched_df["Status"] == "VALID")])
    )
    checks.append(
        {
            "Check": "Rolling-Origin Schedule (step04_origin_schedule.csv)",
            "Status": "PASS" if valid_test_origins == 222 else "FAIL",
            "Detail": f"{valid_test_origins} valid Test origins across 5 wells",
        }
    )

    all_passed = all(item["Status"] == "PASS" for item in checks)
    return {
        "passed": all_passed,
        "checks": checks,
        "total_models": int(u_df["Model"].nunique()),
        "total_probabilistic_models": int(c_df["Model"].nunique()),
        "total_wells": len(ALL_WELLS),
        "total_test_targets": int(len(u_df) // u_df["Model"].nunique()),
    }


@st.cache_data(show_spinner=False)
def get_valid_test_origins(well: str) -> List[str]:
    """Return chronologically sorted Test origin dates available for a well."""
    u_df = load_unified_test_predictions()
    origins = u_df.loc[u_df["Well"] == well, "Origin_Date"].dropna().unique().tolist()
    return sorted(origins)


@st.cache_data(show_spinner=False)
def get_excluded_test_origins(well: str) -> pd.DataFrame:
    """Return Test candidate origins excluded by Step 4 rules (e.g., Netherlands gap)."""
    sched = load_origin_schedule()
    sub = sched[
        (sched["Well"] == well)
        & (sched["Evaluation_Split"] == "Test")
        & (sched["Status"] != "VALID")
    ].copy()
    return sub.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_combined_test_predictions() -> pd.DataFrame:
    """Merge all 10 models' Test predictions with Step 9C calibrated intervals (read-only)."""
    u_df = load_unified_test_predictions().copy()
    c_df = load_calibrated_test_predictions()

    cal_cols = [
        "Well", "Model", "Origin_Date", "Horizon",
        "q_adj_80_m", "q_adj_60_m", "q_adj_40_m",
        "Q10_Cal", "Q20_Cal", "Q30_Cal", "Q40_Cal", "Q50_Cal",
        "Q60_Cal", "Q70_Cal", "Q80_Cal", "Q90_Cal",
        "IW_80_Cal", "Covered_80_Cal", "IW_60_Cal", "Covered_60_Cal",
        "IW_40_Cal", "Covered_40_Cal", "Calibration_Strategy",
    ]
    merged = u_df.merge(
        c_df[cal_cols],
        on=["Well", "Model", "Origin_Date", "Horizon"],
        how="left",
        validate="one_to_one",
    )
    return merged


@st.cache_data(show_spinner=False)
def get_sample_predictions(well: str, origin_date: str, horizon: int) -> pd.DataFrame:
    """Return all available model predictions for a single (Well, Origin_Date, Horizon)."""
    df = get_combined_test_predictions()
    sub = df[
        (df["Well"] == well)
        & (df["Origin_Date"] == origin_date)
        & (df["Horizon"] == int(horizon))
    ].copy()
    return sub.sort_values("Abs_Error", ascending=True).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_model_origin_trajectory(
    well: str,
    origin_date: str,
    model: str = "Chronos-2 Global LoRA",
) -> pd.DataFrame:
    """Return all available horizons (7..365 d) for one model at a fixed (Well, Origin_Date)."""
    df = get_combined_test_predictions()
    sub = df[
        (df["Well"] == well)
        & (df["Origin_Date"] == origin_date)
        & (df["Model"] == model)
    ].copy()
    return sub.sort_values("Horizon", ascending=True).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def diagnose_missing_target(well: str, origin_date: str, horizon: int) -> str:
    """Inspect genuine observation CSV to explain why a Test (Origin, Horizon) slot is absent."""
    target_dt = pd.Timestamp(origin_date) + pd.Timedelta(days=int(horizon))
    obs_df = load_well_observations(well, observed_only=False)
    row = obs_df[obs_df["Date"] == target_dt]
    if row.empty:
        return (
            f"Target date {target_dt.strftime('%Y-%m-%d')} lies outside {well}'s "
            "processed observation calendar."
        )
    r = row.iloc[0]
    if bool(r["missing"]):
        return (
            f"Target date {target_dt.strftime('%Y-%m-%d')} is a genuinely missing observation "
            f"(missing=True, observed=False) in {well}_full_processed.csv, so no benchmark "
            "target was fabricated."
        )
    if bool(r["interpolated"]) and not bool(r["observed"]):
        return (
            f"Target date {target_dt.strftime('%Y-%m-%d')} is short-gap interpolated "
            "(observed=False), excluded by the genuine-target evaluation rule."
        )
    return (
        f"No matched evaluation record exists for ({well}, {origin_date}, {horizon}d) "
        f"under Step 4 eligibility rules."
    )

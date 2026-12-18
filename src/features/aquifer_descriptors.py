"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: aquifer_descriptors.py

METHODOLOGY STEP:
Step 3 — Aquifer Descriptors and Exploratory Analysis

PURPOSE:
Extracts documented hydrogeological and climatic metadata from the original
`gwmodeling/challenge` README files, `locations.csv`, and `scripts/table_01.tex`;
computes reproducible calibration-period groundwater-level descriptors (seasonal
amplitude, long-term linear trend, inter-annual standard deviation, ACF at
multiple lags including 365 days, and e-folding decorrelation lag); compares them
against Slide 14 of the Phase-1 presentation; and generates comparison tables and
visualizations.

WHY THIS FILE IS REQUIRED:
The uploaded Phase-1 presentation (Slide 14) reported aquifer descriptors whose
source script was not included in the repository. Re-implementing descriptor
extraction from verified raw metadata and Step 2 calibration-only processed
series ensures full reproducibility, zero test leakage, and honest reporting of
missing geological metadata.

INPUTS:
- Raw metadata: `data/raw/challenge/data/<Well>/README.md`,
  `data/raw/challenge/data/locations.csv`, and
  `data/raw/challenge/scripts/table_01.tex`
- Processed calibration series: `data/processed/{well}_calibration_processed.csv`

PROCESS:
1. Parse and verify documented categorical and numerical site metadata, marking
   unstated hydraulic/geological parameters explicitly as `Not Reported`.
2. Compute statistical and temporal groundwater descriptors strictly on
   calibration-period data (`heads.csv` daily grid).
3. Compare computed descriptors side-by-side against Slide 14 reference values.
4. Export structured descriptor tables and 300-DPI exploratory visualizations.

EXPECTED OUTPUTS:
- `data/metadata/step03_aquifer_metadata_complete.csv`
- `results/tables/step03_aquifer_metadata_categorical.csv`
- `results/tables/step03_aquifer_metadata_numerical.csv`
- `results/tables/step03_hydrological_descriptors.csv`
- `results/tables/step03_slide14_comparison.csv`
- `results/tables/step03_metadata_completeness_audit.csv`
- `results/graphs/step03_*.png` & `presentation/figures/step03_*.png`

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.features.aquifer_descriptors
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Never invents missing geological or hydraulic properties (e.g., hydraulic
  conductivity, storativity, transmissivity, or unreported elevations).
- All temporal descriptors are computed strictly on calibration data so test
  observations never influence exploratory characterization.
- Differences from Slide 14 are documented transparently without tweaking
  definitions to force an artificial match.

============================================================
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, PATHS, ensure_directories
from src.data.data_loader import get_challenge_data_dir, load_locations_table, load_well_readme_texts


# ============================================================
# 1. PHASE-1 SLIDE 14 REFERENCE VALUES (FOR AUDIT COMPARISON)
# ============================================================

SLIDE_14_REFERENCE: Dict[str, Dict[str, float]] = {
    "Netherlands": {
        "Seasonal_Amplitude_Slide14_m": 0.153,
        "Trend_Slide14_m_per_yr": -0.001,
        "Inter_Annual_Std_Slide14_m": 0.042,
        "ACF_365d_Slide14": 0.121,
        "E_Fold_Lag_Slide14_d": 51,
    },
    "USA": {
        "Seasonal_Amplitude_Slide14_m": 2.157,
        "Trend_Slide14_m_per_yr": -0.054,
        "Inter_Annual_Std_Slide14_m": 0.429,
        "ACF_365d_Slide14": 0.468,
        "E_Fold_Lag_Slide14_d": 71,
    },
    "Sweden_1": {
        "Seasonal_Amplitude_Slide14_m": 0.707,
        "Trend_Slide14_m_per_yr": 0.013,
        "Inter_Annual_Std_Slide14_m": 0.150,
        "ACF_365d_Slide14": 0.362,
        "E_Fold_Lag_Slide14_d": 51,
    },
    "Sweden_2": {
        "Seasonal_Amplitude_Slide14_m": 1.679,
        "Trend_Slide14_m_per_yr": 0.024,
        "Inter_Annual_Std_Slide14_m": 0.447,
        "ACF_365d_Slide14": 0.580,
        "E_Fold_Lag_Slide14_d": 81,
    },
    "Germany": {
        "Seasonal_Amplitude_Slide14_m": 0.504,
        "Trend_Slide14_m_per_yr": -0.006,
        "Inter_Annual_Std_Slide14_m": 0.081,
        "ACF_365d_Slide14": 0.289,
        "E_Fold_Lag_Slide14_d": 56,
    },
}


# ============================================================
# 2. RAW METADATA EXTRACTION (README, LOCATIONS, TABLE_01.TEX)
# ============================================================

def parse_table_01_climate(challenge_root: Optional[Path] = None) -> pd.DataFrame:
    """
    Parse `data/raw/challenge/scripts/table_01.tex` for published climate averages.

    Note: `table_01.tex` reports a single `Sweden` row at Lat=68.36, Lon=18.82,
    which matches `Sweden_2` coordinates (68.3554, 18.8187) and omits `Sweden_1`.
    """
    root = Path(challenge_root) if challenge_root is not None else (PATHS.data_raw / "challenge")
    tex_path = root / "scripts" / "table_01.tex"
    if not tex_path.exists():
        return pd.DataFrame()

    rows: List[dict] = []
    for line in tex_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(
            r"\\textbf\{([^}]+)\}\s*&\s*([^&]+)\s*&\s*([^&]+)\s*&\s*([^&]+)\s*&\s*([^&]+)\s*&\s*([^&]+)\s*&\s*([^\\]+)",
            line.strip(),
        )
        if not m:
            continue
        label = m.group(1).strip()
        lat_val = float(m.group(6).strip())
        lon_val = float(m.group(7).strip())
        well_name = "Sweden_2" if (label == "Sweden" and abs(lat_val - 68.36) < 0.1) else label
        rows.append(
            {
                "Well": well_name,
                "Climate_Koppen": m.group(2).strip(),
                "Avg_Yearly_Temp_C": float(m.group(3).strip()),
                "Avg_Yearly_Precip_mm": float(m.group(4).strip()),
                "Avg_Yearly_ETp_mm": float(m.group(5).strip()),
                "Table01_Source": "scripts/table_01.tex",
            }
        )
    return pd.DataFrame(rows)


def extract_aquifer_metadata(raw_root: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """
    Extract verified categorical and numerical hydrogeological metadata from raw
    `README.md`, `locations.csv`, and `scripts/table_01.tex`. Missing geological
    or hydraulic properties are explicitly marked `Not Reported` / `NaN`.
    """
    data_dir = get_challenge_data_dir(raw_root)
    challenge_root = data_dir.parent
    readmes = load_well_readme_texts(raw_root)
    locations_df = load_locations_table(raw_root)
    climate_df = parse_table_01_climate(challenge_root)

    # Verify documented README strings directly before populating structured fields
    documented_specs = {
        "Netherlands": {
            "Location_Region": "Drenthe, northern Netherlands",
            "Aquifer_Confinement": "Unconfined",
            "Geological_Formation": "Peat top-layer (~1.5 m) underlain by fine sands",
            "Overburden_or_Cover": "Surface drainage network; ~1.5 m peat top-layer",
            "Surface_Elevation_masl": 11.35,
            "Screen_Depth_Desc": "-0.05 to -0.95 m below surface level",
            "Borehole_Depth_m": np.nan,
            "Depth_to_Groundwater_Avg_m": np.nan,
            "Distance_to_Surface_Water_km": np.nan,
            "Input_Covariates_Source": "E-OBS v25.0e (RR, TG, TM, TX, PP, HU, FG, QQ, ET Makkink)",
            "Head_Data_Provider": "DINOloket",
            "Hydraulic_Conductivity": "Not Reported",
            "Transmissivity": "Not Reported",
            "Storativity_Specific_Yield": "Not Reported",
            "README_Phrase_Check": "unconfined aquifer",
        },
        "USA": {
            "Location_Region": "Connecticut, USA",
            "Aquifer_Confinement": "Confined",
            "Geological_Formation": "Crystalline noncarbonated bedrock (folded metamorphic schist & gneiss with fractures/joints)",
            "Overburden_or_Cover": "Not Reported",
            "Surface_Elevation_masl": 156.9,
            "Screen_Depth_Desc": "~135.3 m below surface level",
            "Borehole_Depth_m": np.nan,
            "Depth_to_Groundwater_Avg_m": np.nan,
            "Distance_to_Surface_Water_km": 6.83,
            "Input_Covariates_Source": "NOAA + USGS (PRCP, TMin, Tmax, Stage_m, ET Hargreaves)",
            "Head_Data_Provider": "USGS",
            "Hydraulic_Conductivity": "Not Reported",
            "Transmissivity": "Not Reported",
            "Storativity_Specific_Yield": "Not Reported",
            "README_Phrase_Check": "confined bedrock aquifer",
        },
        "Sweden_1": {
            "Location_Region": "Sweden (Northern)",
            "Aquifer_Confinement": "Unconfined",
            "Geological_Formation": "Fractured rock aquifer in granite",
            "Overburden_or_Cover": "No overburden soil; coniferous forest",
            "Surface_Elevation_masl": np.nan,
            "Screen_Depth_Desc": "Open borehole (no screen interval reported)",
            "Borehole_Depth_m": 57.0,
            "Depth_to_Groundwater_Avg_m": 1.6,
            "Distance_to_Surface_Water_km": np.nan,
            "Input_Covariates_Source": "E-OBS v25.0e (RR, TG, TM, TX, PP, HU, FG, QQ, ET Makkink)",
            "Head_Data_Provider": "SGU (Swedish Geological Survey)",
            "Hydraulic_Conductivity": "Not Reported",
            "Transmissivity": "Not Reported",
            "Storativity_Specific_Yield": "Not Reported",
            "README_Phrase_Check": "Unconfined fractured rock aquifer",
        },
        "Sweden_2": {
            "Location_Region": "Sweden (Abisko / Northern)",
            "Aquifer_Confinement": "Unconfined",
            "Geological_Formation": "Unsorted glacial till over granitic bedrock (depth to bedrock 7.4 m)",
            "Overburden_or_Cover": "Glacial till; shrub- or grass-dominated land cover",
            "Surface_Elevation_masl": np.nan,
            "Screen_Depth_Desc": "1 m well screen",
            "Borehole_Depth_m": 7.4,
            "Depth_to_Groundwater_Avg_m": 5.8,
            "Distance_to_Surface_Water_km": np.nan,
            "Input_Covariates_Source": "E-OBS v25.0e (RR, TG, TM, TX, PP, HU, FG, QQ, ET Makkink)",
            "Head_Data_Provider": "SGU (Swedish Geological Survey)",
            "Hydraulic_Conductivity": "Not Reported",
            "Transmissivity": "Not Reported",
            "Storativity_Specific_Yield": "Not Reported",
            "README_Phrase_Check": "unsorted glacial till",
        },
        "Germany": {
            "Location_Region": "Bavaria, southern Germany",
            "Aquifer_Confinement": "Confined (partly artesian)",
            "Geological_Formation": "Deep Upper Jurassic Malm Karst aquifer overlain by local alluvial aquifer",
            "Overburden_or_Cover": "Local alluvial aquifer in small river valley",
            "Surface_Elevation_masl": 375.0,
            "Screen_Depth_Desc": "Not Reported",
            "Borehole_Depth_m": np.nan,
            "Depth_to_Groundwater_Avg_m": 0.9,
            "Distance_to_Surface_Water_km": np.nan,
            "Input_Covariates_Source": "E-OBS v25.0e (RR, TG, TM, TX, PP, HU, FG, QQ, ET Makkink)",
            "Head_Data_Provider": "Not Reported in README",
            "Hydraulic_Conductivity": "Not Reported",
            "Transmissivity": "Not Reported",
            "Storativity_Specific_Yield": "Not Reported",
            "README_Phrase_Check": "Malm Karst aquifer",
        },
    }

    records: List[dict] = []
    for well in DATA_CONFIG.wells:
        spec = dict(documented_specs[well])
        phrase = spec.pop("README_Phrase_Check")
        readme_text = readmes.get(well, "")
        if phrase.lower() not in readme_text.lower():
            raise ValueError(
                f"Expected documented phrase '{phrase}' not found in {well}/README.md"
            )

        spec["Well"] = well
        spec["Sampling_Frequency"] = "Weekly" if well in DATA_CONFIG.weekly_wells else "Daily"
        spec["Metadata_Source"] = f"data/{well}/README.md + locations.csv"
        records.append(spec)

    meta_df = pd.DataFrame(records)
    meta_df = meta_df.merge(locations_df, on="Well", how="left")
    if not climate_df.empty:
        meta_df = meta_df.merge(climate_df, on="Well", how="left")
        meta_df["Climate_Koppen"] = meta_df["Climate_Koppen"].fillna("Not Reported (omitted in table_01.tex)")
        meta_df["Table01_Source"] = meta_df["Table01_Source"].fillna("Not in table_01.tex")
    else:
        meta_df["Climate_Koppen"] = "Not Reported"

    # Separate clean categorical vs numerical tables
    cat_cols = [
        "Well",
        "Location_Region",
        "Sampling_Frequency",
        "Aquifer_Confinement",
        "Geological_Formation",
        "Overburden_or_Cover",
        "Screen_Depth_Desc",
        "Climate_Koppen",
        "Input_Covariates_Source",
        "Head_Data_Provider",
        "Hydraulic_Conductivity",
        "Transmissivity",
        "Storativity_Specific_Yield",
        "Metadata_Source",
    ]
    num_cols = [
        "Well",
        "Latitude",
        "Longitude",
        "Surface_Elevation_masl",
        "Borehole_Depth_m",
        "Depth_to_Groundwater_Avg_m",
        "Distance_to_Surface_Water_km",
        "Avg_Yearly_Temp_C",
        "Avg_Yearly_Precip_mm",
        "Avg_Yearly_ETp_mm",
    ]

    # Audit completeness of metadata fields per well
    audit_rows: List[dict] = []
    check_fields = [c for c in cat_cols + num_cols if c not in ("Well", "Metadata_Source")]
    for _, row in meta_df.iterrows():
        missing_fields = []
        for col in check_fields:
            val = row.get(col)
            if pd.isna(val) or (isinstance(val, str) and "Not Reported" in val):
                missing_fields.append(col)
        audit_rows.append(
            {
                "Well": row["Well"],
                "Total_Metadata_Fields_Checked": len(check_fields),
                "Available_Fields": len(check_fields) - len(missing_fields),
                "Missing_or_Unreported_Fields": len(missing_fields),
                "Unreported_Field_Names": ", ".join(missing_fields),
            }
        )

    return {
        "complete": meta_df,
        "categorical": meta_df[cat_cols].copy(),
        "numerical": meta_df[num_cols].copy(),
        "completeness_audit": pd.DataFrame(audit_rows),
    }


# ============================================================
# 3. CALIBRATION-ONLY HYDROLOGICAL TIME-SERIES DESCRIPTORS
# ============================================================

def compute_single_well_descriptors(
    cal_df: pd.DataFrame,
    well: str,
) -> Tuple[dict, pd.Series, pd.Series]:
    """
    Compute statistical and temporal groundwater descriptors strictly from
    Step 2 processed calibration data (`data/processed/{well}_calibration_processed.csv`).

    Returns
    -------
    metrics : dict
        Summary descriptors for `well`.
    doy_cycle : pd.Series
        Mean seasonal anomaly (`head - cal_mean`) indexed by day-of-year (1..365).
    acf_curve : pd.Series
        Sample autocorrelation indexed by lag `1..365` days.
    """
    df = cal_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    series = df.set_index("Date")["head"]

    obs_df = df.loc[df["observed"] == True].dropna(subset=["head"]).copy()
    obs_series = obs_df["head"]

    cal_mean = float(obs_series.mean())
    cal_std = float(obs_series.std(ddof=1))
    cal_range = float(obs_series.max() - obs_series.min())
    cal_iqr = float(obs_series.quantile(0.75) - obs_series.quantile(0.25))

    # Seasonal cycle computed on daily-grid calibration heads
    valid_daily = series.dropna()
    doy_means = valid_daily.groupby(valid_daily.index.day_of_year).mean()
    # Keep days 1..365 for aligned comparison across leap/non-leap years
    doy_365 = doy_means.reindex(range(1, 366)).interpolate(method="linear")
    seasonal_amp_doy = float(doy_means.max() - doy_means.min())

    # Cyclic +-7 day smoothed seasonal cycle (matches climatology smoothing)
    padded = pd.concat([doy_365.iloc[-7:], doy_365, doy_365.iloc[:7]])
    doy_smoothed = padded.rolling(window=15, center=True).mean().iloc[7:-7]
    doy_smoothed.index = range(1, 366)
    seasonal_amp_smoothed = float(doy_smoothed.max() - doy_smoothed.min())
    doy_anomaly = doy_smoothed - cal_mean

    # Long-term linear trend (OLS slope in m/yr over original calibration observations)
    t_years = (obs_df["Date"] - obs_df["Date"].min()).dt.days.to_numpy(dtype=float) / 365.25
    y_vals = obs_series.to_numpy(dtype=float)
    slope_m_yr, intercept = np.polyfit(t_years, y_vals, 1)

    # Inter-annual standard deviation across complete calendar years (>= 300 daily-grid days)
    annual_counts = valid_daily.groupby(valid_daily.index.year).count()
    complete_years = annual_counts[annual_counts >= 300].index
    annual_means = valid_daily.groupby(valid_daily.index.year).mean().loc[complete_years]
    inter_annual_std = float(annual_means.std(ddof=1))

    # Autocorrelation curve at lags 1..365 days
    acf_vals = {lag: float(series.autocorr(lag=lag)) for lag in range(1, 366)}
    acf_curve = pd.Series(acf_vals, name=well)
    e_threshold = float(np.exp(-1.0))
    efold_lag = next((lag for lag in range(1, 366) if acf_vals[lag] < e_threshold), None)

    # Consecutive observed step variability (flashiness proxy in m/observation)
    mean_abs_step = float(obs_series.diff().abs().dropna().mean())

    metrics = {
        "Well": well,
        "Cal_Daily_Mean_m": cal_mean,
        "Cal_Obs_Std_m": cal_std,
        "Cal_Obs_Range_m": cal_range,
        "Cal_Obs_IQR_m": cal_iqr,
        "Seasonal_Amplitude_DOY_m": seasonal_amp_doy,
        "Seasonal_Amplitude_Smoothed_m": seasonal_amp_smoothed,
        "Trend_m_per_yr": float(slope_m_yr),
        "Complete_Years_Count": int(len(complete_years)),
        "Inter_Annual_Std_m": inter_annual_std,
        "ACF_7d": acf_vals[7],
        "ACF_30d": acf_vals[30],
        "ACF_90d": acf_vals[90],
        "ACF_180d": acf_vals[180],
        "ACF_365d": acf_vals[365],
        "E_Fold_Lag_d": int(efold_lag) if efold_lag is not None else np.nan,
        "Mean_Abs_Obs_Step_m": mean_abs_step,
        "Descriptor_Scope": "calibration_processed_only",
    }
    return metrics, doy_anomaly, acf_curve


def compute_all_hydrological_descriptors() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Step 2 calibration CSVs and compute numerical descriptors for all 5 wells."""
    metric_rows: List[dict] = []
    doy_cycles: Dict[str, pd.Series] = {}
    acf_curves: Dict[str, pd.Series] = {}

    for well in DATA_CONFIG.wells:
        cal_path = PATHS.data_processed / f"{well}_calibration_processed.csv"
        if not cal_path.exists():
            raise FileNotFoundError(
                f"Step 2 processed file not found: {cal_path}. Run Step 2 preprocessing first."
            )
        cal_df = pd.read_csv(cal_path, parse_dates=["Date"])
        metrics, doy_anom, acf_curve = compute_single_well_descriptors(cal_df, well)
        metric_rows.append(metrics)
        doy_cycles[well] = doy_anom
        acf_curves[well] = acf_curve

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(doy_cycles),
        pd.DataFrame(acf_curves),
    )


def compare_with_slide14(hydro_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare Step 3 independently computed descriptors against Slide 14 values
    without tweaking definitions to force a match.
    """
    rows: List[dict] = []
    for _, r in hydro_df.iterrows():
        well = r["Well"]
        ref = SLIDE_14_REFERENCE[well]
        rows.append(
            {
                "Well": well,
                "Amp_Step3_DOY_m": round(float(r["Seasonal_Amplitude_DOY_m"]), 3),
                "Amp_Step3_Smoothed_m": round(float(r["Seasonal_Amplitude_Smoothed_m"]), 3),
                "Amp_Slide14_m": ref["Seasonal_Amplitude_Slide14_m"],
                "Trend_Step3_m_yr": round(float(r["Trend_m_per_yr"]), 3),
                "Trend_Slide14_m_yr": ref["Trend_Slide14_m_per_yr"],
                "InterAnnual_Std_Step3_m": round(float(r["Inter_Annual_Std_m"]), 3),
                "InterAnnual_Std_Slide14_m": ref["Inter_Annual_Std_Slide14_m"],
                "ACF365_Step3": round(float(r["ACF_365d"]), 3),
                "ACF365_Slide14": ref["ACF_365d_Slide14"],
                "E_Fold_Step3_d": int(r["E_Fold_Lag_d"]),
                "E_Fold_Slide14_d": int(ref["E_Fold_Lag_Slide14_d"]),
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 4. PIPELINE ORCHESTRATION & VISUALIZATIONS
# ============================================================

def run_step3_analysis(save_outputs: bool = True) -> Dict[str, pd.DataFrame]:
    """Execute Step 3 metadata extraction, descriptor calculation, and Slide 14 comparison."""
    meta_tables = extract_aquifer_metadata()
    hydro_df, doy_cycles_df, acf_curves_df = compute_all_hydrological_descriptors()
    slide14_comp_df = compare_with_slide14(hydro_df)

    # Combine documented metadata + numerical descriptors into one master table
    master_df = meta_tables["complete"].merge(hydro_df, on="Well", how="left")

    if save_outputs:
        ensure_directories([PATHS.data_metadata, PATHS.results_tables])
        master_df.to_csv(PATHS.data_metadata / "step03_aquifer_metadata_complete.csv", index=False)
        meta_tables["categorical"].to_csv(
            PATHS.results_tables / "step03_aquifer_metadata_categorical.csv", index=False
        )
        meta_tables["numerical"].to_csv(
            PATHS.results_tables / "step03_aquifer_metadata_numerical.csv", index=False
        )
        meta_tables["completeness_audit"].to_csv(
            PATHS.results_tables / "step03_metadata_completeness_audit.csv", index=False
        )
        hydro_df.to_csv(PATHS.results_tables / "step03_hydrological_descriptors.csv", index=False)
        slide14_comp_df.to_csv(PATHS.results_tables / "step03_slide14_comparison.csv", index=False)

    return {
        "complete_metadata": master_df,
        "categorical_metadata": meta_tables["categorical"],
        "numerical_metadata": meta_tables["numerical"],
        "completeness_audit": meta_tables["completeness_audit"],
        "hydrological_descriptors": hydro_df,
        "slide14_comparison": slide14_comp_df,
        "doy_cycles": doy_cycles_df,
        "acf_curves": acf_curves_df,
    }


def generate_step3_visualizations(
    step3_outputs: Dict[str, pd.DataFrame],
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate publication-quality Step 3 figures:
    1. `step03_aquifer_geography_and_metadata.png`: Site geographic locations
       (colored by confinement, shaped by sampling cadence) + metadata
       availability matrix (available vs. Not Reported).
    2. `step03_seasonal_cycles_and_acf_decay.png`: Smoothed mean seasonal anomaly
       cycles and 365-day autocorrelation decay curves across all five aquifers.
    3. `step03_numerical_descriptors_comparison.png`: 4-panel horizontal comparison
       of seasonal amplitude, inter-annual std, ACF at 365 d, and e-fold lag.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    meta_df = step3_outputs["complete_metadata"]
    hydro_df = step3_outputs["hydrological_descriptors"]
    doy_df = step3_outputs["doy_cycles"]
    acf_df = step3_outputs["acf_curves"]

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

    well_colors = {
        "Netherlands": "#1f77b4",
        "USA": "#9e1b32",
        "Sweden_1": "#2a9d8f",
        "Sweden_2": "#e76f51",
        "Germany": "#5a4fcf",
    }

    # --- Plot 1: Site Locations + Documented Metadata Availability Matrix ---
    fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    for _, row in meta_df.iterrows():
        is_confined = "Confined" in str(row["Aquifer_Confinement"])
        color = "#9e1b32" if is_confined else "#1f5a8a"
        marker = "^" if row["Sampling_Frequency"] == "Weekly" else "o"
        ax1a.scatter(
            row["Longitude"],
            row["Latitude"],
            c=color,
            marker=marker,
            s=130,
            edgecolors="#111111",
            linewidth=0.8,
            zorder=4,
        )
        dx, dy = (6, 4) if row["Well"] != "Sweden_1" else (6, -12)
        climate_tag = (
            "Climate N/R"
            if str(row["Climate_Koppen"]).startswith("Not")
            else str(row["Climate_Koppen"]).split()[0]
        )
        ax1a.annotate(
            f"{row['Well']}\n({climate_tag})",
            (row["Longitude"], row["Latitude"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
        )

    ax1a.set_title("Benchmark Well Locations, Confinement & Cadence", fontsize=11, fontweight="bold")
    ax1a.set_xlabel("Longitude (°E)", fontsize=10)
    ax1a.set_ylabel("Latitude (°N)", fontsize=10)
    ax1a.set_xlim(-86, 36)
    ax1a.set_ylim(36, 73)
    ax1a.grid(True, linestyle=":", alpha=0.4)
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Unconfined (Daily)", markerfacecolor="#1f5a8a", markeredgecolor="#111", markersize=9),
        Line2D([0], [0], marker="^", color="w", label="Unconfined (Weekly)", markerfacecolor="#1f5a8a", markeredgecolor="#111", markersize=9),
        Line2D([0], [0], marker="o", color="w", label="Confined (Daily)", markerfacecolor="#9e1b32", markeredgecolor="#111", markersize=9),
    ]
    ax1a.legend(handles=legend_handles, loc="upper left", fontsize=8.5, frameon=True)

    # Metadata availability matrix (binary documented vs Not Reported)
    check_cols = [
        ("Aquifer_Confinement", "Confinement"),
        ("Geological_Formation", "Formation"),
        ("Surface_Elevation_masl", "Surface Elev."),
        ("Borehole_Depth_m", "Borehole Depth"),
        ("Depth_to_Groundwater_Avg_m", "Depth to GW"),
        ("Avg_Yearly_Precip_mm", "Climate (T/P/ETp)"),
        ("Hydraulic_Conductivity", "Hydr. Cond. (K)"),
        ("Transmissivity", "Transmissivity"),
        ("Storativity_Specific_Yield", "Storativity"),
    ]
    mat = np.zeros((len(meta_df), len(check_cols)))
    for i, (_, row) in enumerate(meta_df.iterrows()):
        for j, (col, _) in enumerate(check_cols):
            val = row.get(col)
            avail = not (pd.isna(val) or (isinstance(val, str) and "Not Reported" in val))
            mat[i, j] = 1.0 if avail else 0.0

    ax1b.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=-0.15, vmax=1.15)
    ax1b.set_yticks(np.arange(len(meta_df)))
    ax1b.set_yticklabels(meta_df["Well"], fontsize=9.5, fontweight="bold")
    ax1b.set_xticks(np.arange(len(check_cols)))
    ax1b.set_xticklabels([lbl for _, lbl in check_cols], rotation=35, ha="right", fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = "Doc." if mat[i, j] == 1.0 else "N/R"
            ax1b.text(j, i, txt, ha="center", va="center", fontsize=8, fontweight="bold", color="#111111")
    ax1b.set_title("Source Metadata Availability Audit (Doc. vs. Not Reported)", fontsize=11, fontweight="bold")
    ax1b.legend(
        handles=[
            Patch(facecolor="#4daf4a", label="Documented in Source"),
            Patch(facecolor="#e41a1c", alpha=0.8, label="Not Reported (N/R)"),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 1.15),
        ncol=2,
        fontsize=8,
        frameon=True,
    )

    fig1.suptitle("Step 3: Site Geography, Aquifer Confinement & Metadata Completeness", fontsize=12.5, fontweight="bold", y=1.03)
    fig1.tight_layout()
    _save(fig1, "step03_aquifer_geography_and_metadata.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: Seasonal Cycles & Autocorrelation Decay Curves ---
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for well in DATA_CONFIG.wells:
        col = well_colors[well]
        ax2a.plot(doy_df.index, doy_df[well], color=col, linewidth=1.8, label=well)
        ax2b.plot(acf_df.index, acf_df[well], color=col, linewidth=1.8, label=well)

    ax2a.axhline(0.0, color="#333333", linestyle="--", linewidth=0.8, alpha=0.6)
    ax2a.set_title("Mean Seasonal Anomaly Cycle (±7-Day Smoothed DOY)", fontsize=11, fontweight="bold")
    ax2a.set_xlabel("Day of Year (1–365)", fontsize=10)
    ax2a.set_ylabel("Head Anomaly Relative to Cal. Mean (m)", fontsize=10)
    ax2a.set_xlim(1, 365)
    ax2a.grid(True, linestyle=":", alpha=0.4)
    ax2a.legend(loc="upper right", fontsize=8.5, frameon=True)

    e_inv = float(np.exp(-1.0))
    ax2b.axhline(e_inv, color="#222222", linestyle="--", linewidth=1.1, label=f"1/e threshold ({e_inv:.3f})")
    for lead in (7, 30, 90, 180, 365):
        ax2b.axvline(lead, color="#888888", linestyle=":", linewidth=0.8, alpha=0.6)
    ax2b.set_title("Calibration Autocorrelation Decay (Lags 1–365 Days)", fontsize=11, fontweight="bold")
    ax2b.set_xlabel("Lag (Days)", fontsize=10)
    ax2b.set_ylabel("Sample Autocorrelation (ACF)", fontsize=10)
    ax2b.set_xlim(1, 365)
    ax2b.set_xticks([1, 30, 90, 180, 270, 365])
    ax2b.grid(True, linestyle=":", alpha=0.4)
    ax2b.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig2.suptitle("Step 3: Temporal Seasonality and Aquifer Memory Across Benchmark Wells", fontsize=12.5, fontweight="bold", y=1.02)
    fig2.tight_layout()
    _save(fig2, "step03_seasonal_cycles_and_acf_decay.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: 4-Panel Numerical Hydrological Descriptor Comparison ---
    fig3, axes3 = plt.subplots(2, 2, figsize=(12.5, 7.2))
    panels = [
        ("Seasonal_Amplitude_DOY_m", "Seasonal DOY Amplitude (m)", "#1f5a8a"),
        ("Inter_Annual_Std_m", "Inter-Annual Std Dev (m)", "#2a9d8f"),
        ("ACF_365d", "Annual Autocorrelation (ACF at 365 d)", "#5a4fcf"),
        ("E_Fold_Lag_d", "Decorrelation e-Fold Lag (Days)", "#9e1b32"),
    ]
    wells_rev = hydro_df["Well"].tolist()[::-1]
    y_pos = np.arange(len(wells_rev))

    for ax, (col_name, title, bar_col) in zip(axes3.ravel(), panels):
        vals = hydro_df.set_index("Well").loc[wells_rev, col_name].to_numpy(dtype=float)
        bars = ax.barh(y_pos, vals, color=bar_col, height=0.55, alpha=0.88)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(wells_rev, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.22)
        ax.grid(True, axis="x", linestyle=":", alpha=0.4)
        for bar, val in zip(bars, vals):
            fmt = f"{int(val)} d" if col_name == "E_Fold_Lag_d" else f"{val:.3f}"
            ax.text(val + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2.0, fmt, va="center", fontsize=9)

    fig3.suptitle("Step 3: Calibration-Period Numerical Aquifer Descriptors", fontsize=13, fontweight="bold", y=1.01)
    fig3.tight_layout()
    _save(fig3, "step03_numerical_descriptors_comparison.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    return saved_paths


if __name__ == "__main__":
    results = run_step3_analysis(save_outputs=True)
    plots = generate_step3_visualizations(results, save_outputs=True, show_plots=False)

    print("=" * 72)
    print("STEP 3 AQUIFER DESCRIPTORS & METADATA SUMMARY")
    print("=" * 72)
    print("\n1. Categorical Hydrogeological Metadata:")
    print(results["categorical_metadata"][["Well", "Sampling_Frequency", "Aquifer_Confinement", "Geological_Formation", "Climate_Koppen"]].to_string(index=False))
    print("\n2. Metadata Completeness Audit:")
    print(results["completeness_audit"].to_string(index=False))
    print("\n3. Computed Calibration-Period Numerical Descriptors:")
    cols_show = ["Well", "Seasonal_Amplitude_DOY_m", "Seasonal_Amplitude_Smoothed_m", "Trend_m_per_yr", "Inter_Annual_Std_m", "ACF_365d", "E_Fold_Lag_d"]
    print(results["hydrological_descriptors"][cols_show].round(4).to_string(index=False))
    print("\n4. Comparison Against Phase-1 Slide 14:")
    print(results["slide14_comparison"].to_string(index=False))
    print("\nSaved plots:")
    for fname, plist in plots.items():
        print(f"  - {fname}: {[str(p) for p in plist]}")

"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: project_config.py

METHODOLOGY STEP:
Stage 0 — Centralized Project Configuration & Environment Setup

PURPOSE:
Defines all shared project paths, dataset definitions, confirmed experimental
parameters, preprocessing limits, evaluation metrics, and conformal calibration
settings in a single importable configuration module.

WHY THIS FILE IS REQUIRED:
Prevents parameter drift across notebooks and Python modules by ensuring every
stage (data loading, preprocessing, rolling-origin scheduling, baselines, TSFMs,
deep learning models, evaluation, and plotting) reads identical constants.

INPUTS:
Optional environment variable `GROUNDWATER_PROJECT_ROOT` to override automatic
project-root resolution (useful in Google Colab / Google Drive mounts).

PROCESS:
1. Detect execution environment (Google Colab vs. local VS Code / Python).
2. Resolve project root and standard subdirectory paths using pathlib.Path.
3. Expose immutable project constants and helper functions for verification.

EXPECTED OUTPUTS:
Importable configuration objects (`PATHS`, `DATA_CONFIG`, `EXPERIMENT_CONFIG`,
`PREPROCESSING_CONFIG`, `CALIBRATION_CONFIG`) and `get_config_summary()`.

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m config.project_config
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Importing this module does NOT automatically create empty folders on disk;
  call `ensure_directories(paths_to_create)` only when a step needs them.
- Never modify `TARGET_ROLLING_ORIGINS_REFERENCE` to force origin counts;
  always recalculate eligible rolling origins independently from the data.
- Conformal calibration is strictly restricted to the last 2 years of the
  calibration period so zero test observations leak into calibration.

============================================================
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple


# ============================================================
# 1. ENVIRONMENT DETECTION & ROOT RESOLUTION
# ============================================================

def is_google_colab() -> bool:
    """Return True when executing inside a Google Colab runtime."""
    return "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None


def get_execution_environment() -> str:
    """Return a human-readable identifier for the active runtime environment."""
    return "Google Colab" if is_google_colab() else "Local Python / VS Code"


def resolve_project_root() -> Path:
    """
    Resolve the root directory of Groundwater_TSFM_Project.

    Checks `GROUNDWATER_PROJECT_ROOT` first (helpful when mounted on Google Drive
    in Colab), otherwise falls back to the parent of the `config/` directory.
    """
    env_override = os.environ.get("GROUNDWATER_PROJECT_ROOT")
    if env_override:
        return Path(env_override).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT: Path = resolve_project_root()


# ============================================================
# 2. DIRECTORY PATH DEFINITIONS
# ============================================================

@dataclass(frozen=True)
class ProjectPaths:
    """Standardized directory paths relative to PROJECT_ROOT."""

    root: Path = PROJECT_ROOT
    config: Path = PROJECT_ROOT / "config"
    data: Path = PROJECT_ROOT / "data"
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_metadata: Path = PROJECT_ROOT / "data" / "metadata"
    notebooks: Path = PROJECT_ROOT / "notebooks"
    src: Path = PROJECT_ROOT / "src"
    results: Path = PROJECT_ROOT / "results"
    results_predictions: Path = PROJECT_ROOT / "results" / "predictions"
    results_metrics: Path = PROJECT_ROOT / "results" / "metrics"
    results_graphs: Path = PROJECT_ROOT / "results" / "graphs"
    results_tables: Path = PROJECT_ROOT / "results" / "tables"
    results_logs: Path = PROJECT_ROOT / "results" / "logs"
    reports: Path = PROJECT_ROOT / "reports"
    presentation: Path = PROJECT_ROOT / "presentation"
    presentation_figures: Path = PROJECT_ROOT / "presentation" / "figures"


PATHS = ProjectPaths()


def ensure_directories(directories: Iterable[Path]) -> None:
    """Create only the explicitly requested directories if they do not exist."""
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. ACADEMIC & DATASET METADATA
# ============================================================

PROJECT_METADATA: Dict[str, str] = {
    "title": (
        "Groundwater Level Prediction Using Time Series Foundation Models: "
        "Accuracy and Prediction-Interval Calibration for Daily Forecasts "
        "at Lead Times from One Week to One Year"
    ),
    "institution": "Shri Madhwa Vadiraja Institute of Technology and Management (SMVITM)",
    "department": "Computer Science and Engineering",
    "course": "BCS586 Mini Project",
    "dataset_source_url": "https://github.com/gwmodeling/challenge",
}


@dataclass(frozen=True)
class DataConfig:
    """Confirmed dataset definitions and per-well schema metadata."""

    wells: Tuple[str, ...] = ("Netherlands", "USA", "Sweden_1", "Sweden_2", "Germany")
    daily_wells: Tuple[str, ...] = ("Netherlands", "USA", "Germany")
    weekly_wells: Tuple[str, ...] = ("Sweden_1", "Sweden_2")
    target_column: str = "head"
    standardized_date_column: str = "Date"
    calibration_filename: str = "heads.csv"
    full_filename: str = "heads_full.csv"
    well_date_columns: Tuple[Tuple[str, str], ...] = (
        ("Netherlands", "Unnamed: 0"),
        ("USA", "Date"),
        ("Sweden_1", "Date"),
        ("Sweden_2", "Date"),
        ("Germany", "Date"),
    )


DATA_CONFIG = DataConfig()


# ============================================================
# 4. CONFIRMED PREPROCESSING SETTINGS (SECTION B)
# ============================================================

@dataclass(frozen=True)
class PreprocessingConfig:
    """Standardized quality-control and preprocessing parameters."""

    target_frequency: str = "D"
    daily_max_interpolation_gap_days: int = 4
    weekly_max_interpolation_gap_days: int = 7
    spike_iqr_multiplier: float = 1.5
    delete_flagged_spikes: bool = False
    preserve_observed_flag: bool = True
    preserve_interpolated_flag: bool = True
    scaler_fit_scope: str = "calibration_original_observations_only"


PREPROCESSING_CONFIG = PreprocessingConfig()


# ============================================================
# 5. CONFIRMED EXPERIMENTAL DESIGN SETTINGS (SECTION A)
# ============================================================

@dataclass(frozen=True)
class ExperimentConfig:
    """Confirmed rolling-origin and exact-lead evaluation parameters."""

    lead_times_days: Tuple[int, ...] = (7, 30, 90, 180, 365)
    max_forecast_horizon_days: int = 365
    rolling_origin_step_days: int = 30
    max_context_gap_days: int = 30
    min_context_days: int = 365
    target_rolling_origins_reference: int = 222
    weekly_observation_match_tolerance_days: int = 3
    score_at_exact_lead_only: bool = True
    score_observed_targets_only: bool = True
    validation_years_from_calibration_end: int = 2
    climatology_doy_window_days: int = 7
    random_seed: int = 42


EXPERIMENT_CONFIG = ExperimentConfig()


# ============================================================
# 6. CONFIRMED CONFORMAL CALIBRATION & EVALUATION SETTINGS (SECTION C)
# ============================================================

@dataclass(frozen=True)
class CalibrationConfig:
    """Leak-free prediction-interval evaluation and conformal calibration rules."""

    calibration_source: str = "last_2_years_of_calibration_period"
    allow_test_data_in_calibration: bool = False
    nominal_coverage_levels: Tuple[float, ...] = (0.80, 0.60, 0.40)
    primary_nominal_coverage: float = 0.80
    primary_alpha: float = 0.20
    point_metrics: Tuple[str, ...] = ("MAE", "RMSE", "MASE", "KGE")
    interval_metrics: Tuple[str, ...] = ("PICP", "Mean_Width", "WIS", "Quantile_Crossing_Rate")


CALIBRATION_CONFIG = CalibrationConfig()


# ============================================================
# 7. SUMMARY & SELF-VERIFICATION HELPER
# ============================================================

def get_config_summary() -> Dict[str, object]:
    """Return a clean dictionary summarizing active paths and confirmed settings."""
    return {
        "execution_environment": get_execution_environment(),
        "project_root": str(PATHS.root),
        "wells": DATA_CONFIG.wells,
        "lead_times_days": EXPERIMENT_CONFIG.lead_times_days,
        "rolling_origin_step_days": EXPERIMENT_CONFIG.rolling_origin_step_days,
        "max_context_gap_days": EXPERIMENT_CONFIG.max_context_gap_days,
        "min_context_days": EXPERIMENT_CONFIG.min_context_days,
        "weekly_match_tolerance_days": EXPERIMENT_CONFIG.weekly_observation_match_tolerance_days,
        "target_rolling_origins_reference": EXPERIMENT_CONFIG.target_rolling_origins_reference,
        "daily_max_interpolation_gap_days": PREPROCESSING_CONFIG.daily_max_interpolation_gap_days,
        "weekly_max_interpolation_gap_days": PREPROCESSING_CONFIG.weekly_max_interpolation_gap_days,
        "spike_iqr_multiplier": PREPROCESSING_CONFIG.spike_iqr_multiplier,
        "delete_flagged_spikes": PREPROCESSING_CONFIG.delete_flagged_spikes,
        "conformal_calibration_source": CALIBRATION_CONFIG.calibration_source,
        "allow_test_data_in_calibration": CALIBRATION_CONFIG.allow_test_data_in_calibration,
        "nominal_coverage_levels": CALIBRATION_CONFIG.nominal_coverage_levels,
        "point_metrics": CALIBRATION_CONFIG.point_metrics,
        "random_seed": EXPERIMENT_CONFIG.random_seed,
    }


if __name__ == "__main__":
    print("=" * 65)
    print("GROUNDWATER TSFM PROJECT CONFIGURATION VERIFICATION")
    print("=" * 65)
    for key, value in get_config_summary().items():
        print(f"{key}: {value}")
    print("-" * 65)
    print(f"config/ exists: {PATHS.config.exists()}")
    print(f"reports/ exists: {PATHS.reports.exists()}")

"""Central configuration and schema definitions for the Groundwater TSFM Streamlit website."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


WEBSITE_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = WEBSITE_ROOT.parent


@dataclass(frozen=True)
class DataPaths:
    well_metadata: Path = REPO_ROOT / "data" / "metadata" / "step01_well_metadata.csv"
    aquifer_metadata: Path = REPO_ROOT / "data" / "metadata" / "step03_aquifer_metadata_complete.csv"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    origin_schedule: Path = REPO_ROOT / "results" / "tables" / "step04_origin_schedule.csv"
    unified_test_predictions: Path = REPO_ROOT / "results" / "tables" / "step08_unified_test_predictions.csv"
    calibrated_test_predictions: Path = REPO_ROOT / "results" / "tables" / "step09c_calibrated_test_predictions.csv"
    final_results_summary: Path = REPO_ROOT / "reports" / "Final_Results_Summary.csv"
    intro_video: Path = REPO_ROOT / "assets" / "groundwater_intro.mp4"

    def processed_well_file(self, well: str) -> Path:
        return self.processed_dir / f"{well}_full_processed.csv"


PATHS = DataPaths()


PROJECT_BRAND_TITLE: str = "GROUNDWATER INTELLIGENCE"
PROJECT_BRAND_SUBTITLE: str = "Time-Series Foundation Models for Groundwater Level Prediction"
PROJECT_TITLE: str = (
    "Groundwater Level Prediction Using Time Series Foundation Models: "
    "Accuracy and Prediction-Interval Calibration for Daily Forecasts "
    "at Lead Times from One Week to One Year"
)
ACADEMIC_CONTEXT: str = (
    "BCS586 Mini Project · Department of Computer Science and Engineering · "
    "SMVITM, Bantakal"
)
PROJECT_DESCRIPTION: str = (
    "An empirical research benchmark evaluating zero-shot and LoRA-fine-tuned Time Series "
    "Foundation Models (Chronos-2, TimesFM 2.5, Moirai 1.1-R) alongside locally trained deep "
    "learning models (QuantileLSTM, QuantileNHiTS, QuantileTFT) and causal statistical "
    "baselines across five hydrogeologically distinct groundwater monitoring wells from the "
    "public gwmodeling/challenge dataset."
)

RESEARCH_OBJECTIVES: Tuple[Dict[str, str], ...] = (
    {
        "id": "Objective 1",
        "title": "Zero-Shot & Fine-Tuned TSFM Benchmarking",
        "detail": (
            "Compare zero-shot and Global LoRA fine-tuned Time Series Foundation Models against "
            "locally trained probabilistic deep-learning architectures and naive hydrological "
            "baselines across 7, 30, 90, 180, and 365-day forecast horizons."
        ),
    },
    {
        "id": "Objective 2",
        "title": "Prediction-Interval Calibration Assessment",
        "detail": (
            "Evaluate uncertainty reliability using raw vs. leak-free Horizon-Wise Conformalized "
            "Quantile Regression (CQR) calibrated intervals across 80%, 60%, and 40% nominal "
            "coverage levels, Weighted Interval Score (WIS), and monotonicity guarantees."
        ),
    },
    {
        "id": "Objective 3",
        "title": "Lead-Time & Aquifer Hydrogeology Analysis",
        "detail": (
            "Analyse how point accuracy and uncertainty calibration evolve from 1 week to 1 year "
            "across contrasting confined vs. unconfined aquifers, daily vs. weekly sampling, and "
            "missing-data regimes."
        ),
    },
)


COUNTRY_ORDER: Tuple[str, ...] = ("Netherlands", "Germany", "Sweden", "USA")

COUNTRY_METADATA: Dict[str, Dict[str, object]] = {
    "Netherlands": {
        "flag": "🇳🇱",
        "wells": ("Netherlands",),
        "region_summary": "Drenthe, Northern Netherlands",
        "coverage_note": "1 monitoring well (point-level site, not national coverage)",
    },
    "Germany": {
        "flag": "🇩🇪",
        "wells": ("Germany",),
        "region_summary": "Bavaria, Southern Germany",
        "coverage_note": "1 monitoring well (point-level site, not national coverage)",
    },
    "Sweden": {
        "flag": "🇸🇪",
        "wells": ("Sweden_1", "Sweden_2"),
        "region_summary": "Northern Sweden & Abisko",
        "coverage_note": "2 weekly-sampled monitoring wells (Sweden_1, Sweden_2)",
    },
    "USA": {
        "flag": "🇺🇸",
        "wells": ("USA",),
        "region_summary": "Connecticut, Northeastern USA",
        "coverage_note": "1 monitoring well (point-level site, not national coverage)",
    },
}

ALL_WELLS: Tuple[str, ...] = ("Netherlands", "Germany", "Sweden_1", "Sweden_2", "USA")
HORIZONS_DAYS: Tuple[int, ...] = (7, 30, 90, 180, 365)


REQUIRED_WELL_METADATA_COLS: Tuple[str, ...] = (
    "Well", "Sampling_Type", "Cal_Start", "Cal_End",
    "First_Test_Date", "Last_Test_Date", "Latitude", "Longitude",
    "Aquifer_Setting", "Unit",
)
REQUIRED_AQUIFER_METADATA_COLS: Tuple[str, ...] = (
    "Well", "Location_Region", "Aquifer_Confinement",
    "Geological_Formation", "Sampling_Frequency", "Latitude", "Longitude",
)
REQUIRED_OBS_COLS: Tuple[str, ...] = (
    "Date", "head", "observed", "interpolated", "missing", "period",
)
REQUIRED_UNIFIED_TEST_COLS: Tuple[str, ...] = (
    "Well", "Evaluation_Split", "Model", "Model_Family", "Is_Probabilistic",
    "Origin_Date", "Horizon", "Target_Date", "Matched_Actual_Date",
    "Match_Offset_Days", "Actual", "Prediction", "Error", "Abs_Error",
    "Target_Is_Observed",
)
REQUIRED_CALIBRATED_TEST_COLS: Tuple[str, ...] = (
    "Well", "Model", "Origin_Date", "Horizon", "Target_Date",
    "Matched_Actual_Date", "Match_Offset_Days", "Actual", "Prediction",
    "Q10", "Q50", "Q90", "Q10_Cal", "Q50_Cal", "Q90_Cal",
    "IW_80_Raw", "IW_80_Cal", "Covered_80_Raw", "Covered_80_Cal",
    "Calibration_Strategy",
)
REQUIRED_SUMMARY_COLS: Tuple[str, ...] = (
    "Aggregation_Scope", "Horizon_Days", "Well", "Model", "Family",
    "Is_Probabilistic", "Samples", "MAE_m", "RMSE_m", "MASE",
    "Well_or_MeanWell_KGE", "WIS_Raw_m", "WIS_Cal_m",
    "PICP_80_Raw_Pct", "PICP_80_Cal_Pct", "Calibration_Status_80",
    "Rank_MAE",
)

"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: data_loader.py

METHODOLOGY STEP:
Step 1 — Dataset Collection and Understanding

PURPOSE:
Provides standardized, read-only loading utilities for the five selected
monitoring wells (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`)
from the cloned `gwmodeling/challenge` repository, including raw hydraulic
head CSVs, site locations, and README metadata.

WHY THIS FILE IS REQUIRED:
Raw files across the five wells use inconsistent date column names
(`Unnamed: 0` for Netherlands vs. `Date` for the other wells) and European
semicolon/comma formatting in `locations.csv`. Centralizing raw ingestion
prevents ad-hoc parsing differences across notebooks and downstream modules.

INPUTS:
Raw repository files under `data/raw/challenge/data/`:
- `<Well>/heads.csv` (calibration/training period)
- `<Well>/heads_full.csv` (full calibration + test record)
- `<Well>/README.md` (hydrogeological metadata)
- `locations.csv` (well coordinates)

PROCESS:
1. Resolve raw repository paths from `config.project_config.PATHS`.
2. Load `heads.csv` or `heads_full.csv` with explicit date-column detection.
3. Preserve all raw rows by default (no silent duplicate/outlier deletion).
4. Parse site coordinates (`locations.csv`) and well README metadata.

EXPECTED OUTPUTS:
Cleaned in-memory `pandas.DataFrame` objects with standardized `Date`
(`datetime64[ns]`) and `head` (`float64`) columns, plus metadata dicts/tables.

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.data.data_loader
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Never modifies files inside `data/raw/`.
- By default (`drop_duplicates=False`), duplicate dates such as the
  `Sweden_1/heads_full.csv` entries are preserved so validation can inspect
  and document them explicitly before any Step 2 policy is applied.

============================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Allow running directly as a module or from notebooks inside subdirectories
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, PATHS


# ============================================================
# 1. REPOSITORY PATH HELPERS
# ============================================================

def get_challenge_data_dir(raw_root: Optional[Path] = None) -> Path:
    """Return the path to `challenge/data` and verify it exists."""
    base = Path(raw_root) if raw_root is not None else (PATHS.data_raw / "challenge" / "data")
    if not base.exists():
        raise FileNotFoundError(
            f"Challenge dataset directory not found at: {base}. "
            "Clone https://github.com/gwmodeling/challenge into data/raw/challenge first."
        )
    return base


def list_repository_structure(raw_root: Optional[Path] = None) -> List[Path]:
    """Return a sorted list of all files inside `challenge/data`."""
    data_dir = get_challenge_data_dir(raw_root)
    return sorted(p for p in data_dir.rglob("*") if p.is_file())


# ============================================================
# 2. RAW HEAD TIME-SERIES LOADING
# ============================================================

def detect_date_column(df: pd.DataFrame, well: str) -> str:
    """Identify the raw date column (`Date` or `Unnamed: 0`) for a well DataFrame."""
    for candidate in ("Date", "date", "Unnamed: 0"):
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"Could not locate a recognized date column for well '{well}'. "
        f"Available columns: {df.columns.tolist()}"
    )


def load_well_series(
    well: str,
    dataset_type: str = "calibration",
    raw_root: Optional[Path] = None,
    sort_by_date: bool = True,
) -> pd.DataFrame:
    """
    Load raw groundwater head observations for one well without silent filtering.

    Parameters
    ----------
    well : str
        One of `DATA_CONFIG.wells`.
    dataset_type : {'calibration', 'full'}
        'calibration' loads `heads.csv`; 'full' loads `heads_full.csv`.
    raw_root : Path, optional
        Custom path to `challenge/data`.
    sort_by_date : bool
        Whether to sort chronologically (preserving row order on ties).

    Returns
    -------
    pd.DataFrame
        Columns: ['Date', 'head', 'raw_date_col'] with original rows preserved.
    """
    if well not in DATA_CONFIG.wells:
        raise ValueError(f"Unknown well '{well}'. Expected one of {DATA_CONFIG.wells}.")

    filename_map = {
        "calibration": DATA_CONFIG.calibration_filename,
        "full": DATA_CONFIG.full_filename,
    }
    if dataset_type not in filename_map:
        raise ValueError(f"Invalid dataset_type '{dataset_type}'. Use 'calibration' or 'full'.")

    data_dir = get_challenge_data_dir(raw_root)
    file_path = data_dir / well / filename_map[dataset_type]
    if not file_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {file_path}")

    raw_df = pd.read_csv(file_path)
    date_col = detect_date_column(raw_df, well)
    if DATA_CONFIG.target_column not in raw_df.columns:
        raise KeyError(
            f"Target column '{DATA_CONFIG.target_column}' missing in {file_path}. "
            f"Found: {raw_df.columns.tolist()}"
        )

    df = raw_df[[date_col, DATA_CONFIG.target_column]].copy()
    df = df.rename(columns={date_col: DATA_CONFIG.standardized_date_column})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["head"] = pd.to_numeric(df["head"], errors="coerce")
    df["raw_date_col"] = date_col

    if sort_by_date:
        df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)

    return df


def load_all_wells(
    dataset_type: str = "calibration",
    raw_root: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Load `calibration` or `full` raw DataFrames for all five selected wells."""
    return {
        well: load_well_series(well, dataset_type=dataset_type, raw_root=raw_root)
        for well in DATA_CONFIG.wells
    }


def load_all_well_pairs(
    raw_root: Optional[Path] = None,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Load both `calibration` (`heads.csv`) and `full` (`heads_full.csv`) per well."""
    return {
        well: {
            "calibration": load_well_series(well, dataset_type="calibration", raw_root=raw_root),
            "full": load_well_series(well, dataset_type="full", raw_root=raw_root),
        }
        for well in DATA_CONFIG.wells
    }


# ============================================================
# 3. METADATA & SITE LOCATIONS LOADING
# ============================================================

def load_locations_table(raw_root: Optional[Path] = None) -> pd.DataFrame:
    """
    Load `locations.csv` (semicolon-delimited with comma decimals) into numeric lat/lon.
    """
    data_dir = get_challenge_data_dir(raw_root)
    loc_path = data_dir / "locations.csv"
    if not loc_path.exists():
        raise FileNotFoundError(f"Locations file not found: {loc_path}")

    df = pd.read_csv(loc_path, sep=";", decimal=",")
    df = df.rename(columns={"location": "Well", "lat": "Latitude", "lon": "Longitude"})
    return df


def load_well_readme_texts(raw_root: Optional[Path] = None) -> Dict[str, str]:
    """Read the root `README.md` and each well-specific `README.md`."""
    data_dir = get_challenge_data_dir(raw_root)
    readmes: Dict[str, str] = {}

    root_readme = data_dir / "README.md"
    if root_readme.exists():
        readmes["ROOT"] = root_readme.read_text(encoding="utf-8", errors="replace")

    for well in DATA_CONFIG.wells:
        well_readme = data_dir / well / "README.md"
        if well_readme.exists():
            readmes[well] = well_readme.read_text(encoding="utf-8", errors="replace")

    return readmes


def load_input_data_columns(raw_root: Optional[Path] = None) -> Dict[str, Tuple[int, List[str]]]:
    """Inspect shape and covariate column names of `<Well>/input_data.csv`."""
    data_dir = get_challenge_data_dir(raw_root)
    info: Dict[str, Tuple[int, List[str]]] = {}
    for well in DATA_CONFIG.wells:
        input_path = data_dir / well / "input_data.csv"
        if input_path.exists():
            # Read header + row count cleanly without hardcoding separator assumptions
            df = pd.read_csv(input_path)
            info[well] = (len(df), df.columns.tolist())
    return info


if __name__ == "__main__":
    print("Challenge data directory:", get_challenge_data_dir())
    locations = load_locations_table()
    print("\nSite locations:")
    print(locations.to_string(index=False))

    pairs = load_all_well_pairs()
    print("\nLoaded well pairs:")
    for well_name, pair in pairs.items():
        cal = pair["calibration"]
        full = pair["full"]
        print(
            f"  {well_name:12s} | cal={len(cal):4d} ({cal['Date'].min().date()} -> {cal['Date'].max().date()}) "
            f"| full={len(full):4d} ({full['Date'].min().date()} -> {full['Date'].max().date()})"
        )

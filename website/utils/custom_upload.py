"""Stage F1 — CSV upload parsing, column mapping, unit/convention metadata, and frequency detection."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SUPPORTED_FREQUENCIES: Tuple[str, ...] = ("Daily", "Weekly", "Monthly")

MEASUREMENT_UNITS: Tuple[str, ...] = ("m", "cm", "ft")

MEASUREMENT_CONVENTIONS: Dict[str, str] = {
    "Hydraulic Head (higher = higher groundwater elevation)": (
        "Higher numeric values represent higher water-table / piezometric elevation."
    ),
    "Depth to Water Below Ground Surface (higher = deeper water table)": (
        "Higher numeric values represent a deeper water level measured downward from ground surface."
    ),
}

_DATE_COL_HINTS: Tuple[str, ...] = (
    "date",
    "datetime",
    "timestamp",
    "time",
    "obs_date",
    "observation_date",
    "day",
    "month",
    "week",
)

_MEASUREMENT_COL_HINTS: Tuple[str, ...] = (
    "head",
    "groundwater",
    "gwl",
    "water_level",
    "level",
    "depth",
    "dtw",
    "piezometric",
    "value",
    "measurement",
    "wl",
)


@dataclass(frozen=True)
class FrequencyDetectionResult:
    """Automatic sampling-cadence diagnosis with spacing evidence (never assumes interchangeability)."""

    detected_frequency: Optional[str]  # "Daily", "Weekly", "Monthly", or None if irregular/insufficient
    confidence: str  # "high", "medium", "low", "insufficient"
    median_gap_days: Optional[float]
    min_gap_days: Optional[float]
    max_gap_days: Optional[float]
    regular_step_share: float
    daily_share: float
    weekly_share: float
    monthly_share: float
    subdaily_timestamp_count: int
    rationale: str


@dataclass
class UploadParseResult:
    """Complete Stage F1 parsed state preserving original rows and explicit quality diagnostics."""

    raw_df: pd.DataFrame
    filename: str
    file_size_bytes: int
    date_column: str
    measurement_column: str
    unit: str
    convention: str
    detected_frequency_info: FrequencyDetectionResult
    confirmed_frequency: Optional[str]
    parsed_df: pd.DataFrame  # columns: raw_row_idx, raw_date_str, date, raw_value_str, value, status
    genuine_df: pd.DataFrame  # valid date & finite numeric value rows, sorted chronologically
    duplicate_dates_df: pd.DataFrame
    invalid_rows_df: pd.DataFrame
    is_chronological_input: bool
    raw_row_count: int
    valid_date_count: int
    invalid_date_count: int
    missing_value_count: int
    non_numeric_count: int
    infinite_value_count: int
    duplicate_date_count: int
    duplicate_value_conflict_count: int
    valid_pair_count: int
    date_start: Optional[str]
    date_end: Optional[str]
    value_min: Optional[float]
    value_max: Optional[float]
    value_mean: Optional[float]
    value_std: Optional[float]
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def is_parse_valid(self) -> bool:
        return len(self.errors) == 0 and self.valid_pair_count > 0


def read_uploaded_csv_bytes(file_bytes: bytes, filename: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """
    Decode and parse uploaded CSV bytes safely without mutating numeric values.
    Tries UTF-8 (with BOM support) then Latin-1 fallback.
    """
    if not file_bytes:
        return None, [f"Uploaded file `{filename}` is empty (0 bytes)."]

    last_err: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            df = pd.read_csv(io.StringIO(text))
            if df.empty and len(df.columns) == 0:
                return None, [f"Uploaded file `{filename}` has no columns or header row."]
            if len(df.columns) < 2:
                return None, [
                    f"Uploaded file `{filename}` contains only {len(df.columns)} column(s). "
                    "At least two columns (date and groundwater measurement) are required."
                ]
            if len(df) == 0:
                return None, [f"Uploaded file `{filename}` contains headers but zero data rows."]
            return df, []
        except UnicodeDecodeError as exc:
            last_err = f"Encoding `{encoding}` failed: {exc}"
        except pd.errors.ParserError as exc:
            return None, [f"CSV parsing failed for `{filename}`: {exc}"]
        except Exception as exc:  # noqa: BLE001
            return None, [f"Unexpected read error for `{filename}`: {exc}"]

    return None, [f"Could not decode `{filename}` as CSV ({last_err})."]


def infer_default_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Guess likely default Date and Measurement column names while letting the user override."""
    cols = [str(c) for c in df.columns]

    def _score(col_name: str, hints: Sequence[str], exclude: Optional[str] = None) -> int:
        if exclude is not None and col_name == exclude:
            return -1000
        low = col_name.strip().lower()
        for rank, h in enumerate(hints):
            if low == h:
                return 100 - rank
            if h in low:
                return 50 - rank
        return 0

    best_date = max(cols, key=lambda c: (_score(c, _DATE_COL_HINTS), -cols.index(c)))
    best_meas = max(
        cols,
        key=lambda c: (_score(c, _MEASUREMENT_COL_HINTS, exclude=best_date), -cols.index(c)),
    )
    if best_meas == best_date and len(cols) > 1:
        best_meas = next(c for c in cols if c != best_date)
    return best_date, best_meas


def _parse_dates_strict(series: pd.Series) -> Tuple[pd.Series, int]:
    """
    Parse date strings strictly; count sub-daily timestamps if present.
    Returns (parsed_normalized_dates, subdaily_count).
    """
    raw_str = series.astype(str).str.strip()
    is_blank = series.isna() | (raw_str == "") | (raw_str.str.lower().isin({"nan", "none", "null", "na"}))

    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, errors="coerce")

    parsed = parsed.where(~is_blank, pd.NaT)
    valid_mask = parsed.notna()
    has_time = valid_mask & (
        (parsed.dt.hour != 0) | (parsed.dt.minute != 0) | (parsed.dt.second != 0)
    )
    subdaily_count = int(has_time.sum())
    normalized = parsed.dt.normalize()
    return normalized, subdaily_count


def detect_sampling_frequency(
    unique_sorted_dates: Sequence[pd.Timestamp],
    subdaily_timestamp_count: int = 0,
) -> FrequencyDetectionResult:
    """
    Diagnose sampling frequency (Daily, Weekly, Monthly, or Irregular/Unknown)
    strictly from sorted unique valid dates. Daily, Weekly, and Monthly series are
    distinguished explicitly and never treated as interchangeable.
    """
    n = len(unique_sorted_dates)
    if n < 5:
        return FrequencyDetectionResult(
            detected_frequency=None,
            confidence="insufficient",
            median_gap_days=None,
            min_gap_days=None,
            max_gap_days=None,
            regular_step_share=0.0,
            daily_share=0.0,
            weekly_share=0.0,
            monthly_share=0.0,
            subdaily_timestamp_count=subdaily_timestamp_count,
            rationale=(
                f"Only {n} unique valid date(s) found; at least 5 unique timestamps are "
                "needed to diagnose sampling cadence."
            ),
        )

    idx = pd.DatetimeIndex(unique_sorted_dates)
    diffs_days = np.diff(idx.values).astype("timedelta64[D]").astype(np.int64)
    diffs_days = diffs_days[diffs_days > 0]
    if len(diffs_days) == 0:
        return FrequencyDetectionResult(
            detected_frequency=None,
            confidence="insufficient",
            median_gap_days=0.0,
            min_gap_days=0.0,
            max_gap_days=0.0,
            regular_step_share=0.0,
            daily_share=0.0,
            weekly_share=0.0,
            monthly_share=0.0,
            subdaily_timestamp_count=subdaily_timestamp_count,
            rationale="All valid rows share a single calendar date.",
        )

    med_gap = float(np.median(diffs_days))
    min_gap = float(np.min(diffs_days))
    max_gap = float(np.max(diffs_days))

    # Month-step difference between consecutive observations
    months_ord = idx.year.to_numpy() * 12 + idx.month.to_numpy()
    month_diffs = np.diff(months_ord)

    daily_share = float(np.mean(diffs_days == 1))
    weekly_share = float(np.mean((diffs_days >= 6) & (diffs_days <= 8)))
    monthly_share = float(np.mean((diffs_days >= 27) & (diffs_days <= 32) & (month_diffs == 1)))

    # Select best supported cadence using strict non-overlapping cadence gates
    if med_gap == 1.0 and daily_share >= 0.55:
        freq = "Daily"
        step_share = daily_share
        conf = "high" if daily_share >= 0.85 else "medium"
        rationale = (
            f"Median interval is 1.0 day and {daily_share * 100:.1f}% of intervals are 1 day -> Daily cadence."
        )
    elif 6.0 <= med_gap <= 8.0 and weekly_share >= 0.55:
        freq = "Weekly"
        step_share = weekly_share
        conf = "high" if weekly_share >= 0.80 else "medium"
        rationale = (
            f"Median interval is {med_gap:.1f} days and {weekly_share * 100:.1f}% of intervals fall in 6–8 days -> Weekly cadence."
        )
    elif 27.0 <= med_gap <= 32.0 and monthly_share >= 0.55:
        freq = "Monthly"
        step_share = monthly_share
        conf = "high" if monthly_share >= 0.80 else "medium"
        rationale = (
            f"Median interval is {med_gap:.1f} days and {monthly_share * 100:.1f}% represent consecutive calendar months -> Monthly cadence."
        )
    else:
        # Check whether sparse missing gaps lowered consecutive 1-step share on an otherwise coherent grid
        best_share = max(daily_share, weekly_share, monthly_share)
        if med_gap <= 2.0 and daily_share >= 0.35:
            freq, step_share, conf = "Daily", daily_share, "low"
            rationale = (
                f"Median interval is {med_gap:.1f} days with frequent missing gaps "
                f"(exact 1-day intervals = {daily_share * 100:.1f}%). Tentatively Daily; strict gap check applies in Stage F2."
            )
        elif 5.0 <= med_gap <= 9.0 and weekly_share >= 0.35:
            freq, step_share, conf = "Weekly", weekly_share, "low"
            rationale = (
                f"Median interval is {med_gap:.1f} days with irregular/missing weeks "
                f"(6–8 day intervals = {weekly_share * 100:.1f}%). Tentatively Weekly; strict check applies in Stage F2."
            )
        elif 26.0 <= med_gap <= 34.0 and monthly_share >= 0.35:
            freq, step_share, conf = "Monthly", monthly_share, "low"
            rationale = (
                f"Median interval is {med_gap:.1f} days with gaps "
                f"(consecutive monthly intervals = {monthly_share * 100:.1f}%). Tentatively Monthly; strict check applies in Stage F2."
            )
        else:
            freq, step_share, conf = None, best_share, "low"
            rationale = (
                f"Irregular cadence (median={med_gap:.1f}d, min={min_gap:.0f}d, max={max_gap:.0f}d; "
                f"Daily={daily_share * 100:.0f}%, Weekly={weekly_share * 100:.0f}%, Monthly={monthly_share * 100:.0f}%). "
                "Does not clearly match Daily, Weekly, or Monthly intervals."
            )

    return FrequencyDetectionResult(
        detected_frequency=freq,
        confidence=conf,
        median_gap_days=med_gap,
        min_gap_days=min_gap,
        max_gap_days=max_gap,
        regular_step_share=round(step_share, 4),
        daily_share=round(daily_share, 4),
        weekly_share=round(weekly_share, 4),
        monthly_share=round(monthly_share, 4),
        subdaily_timestamp_count=subdaily_timestamp_count,
        rationale=rationale,
    )


def parse_and_diagnose_upload(
    raw_df: pd.DataFrame,
    filename: str,
    file_size_bytes: int,
    date_column: str,
    measurement_column: str,
    unit: str = "m",
    convention: Optional[str] = None,
    confirmed_frequency: Optional[str] = None,
) -> UploadParseResult:
    """
    Parse uploaded CSV columns into explicit genuine observations vs. missing/invalid/duplicate records,
    without modifying or interpolating raw uploaded measurements.
    """
    warnings: List[str] = []
    errors: List[str] = []

    default_conv = next(iter(MEASUREMENT_CONVENTIONS.keys()))
    active_conv = convention if convention in MEASUREMENT_CONVENTIONS else default_conv

    if date_column not in raw_df.columns:
        errors.append(f"Selected date column `{date_column}` not found in CSV.")
    if measurement_column not in raw_df.columns:
        errors.append(f"Selected measurement column `{measurement_column}` not found in CSV.")
    if date_column == measurement_column:
        errors.append("Date column and measurement column must be different columns.")

    if errors:
        empty_freq = detect_sampling_frequency([])
        return UploadParseResult(
            raw_df=raw_df,
            filename=filename,
            file_size_bytes=file_size_bytes,
            date_column=date_column,
            measurement_column=measurement_column,
            unit=unit,
            convention=active_conv,
            detected_frequency_info=empty_freq,
            confirmed_frequency=confirmed_frequency,
            parsed_df=pd.DataFrame(),
            genuine_df=pd.DataFrame(),
            duplicate_dates_df=pd.DataFrame(),
            invalid_rows_df=pd.DataFrame(),
            is_chronological_input=False,
            raw_row_count=len(raw_df),
            valid_date_count=0,
            invalid_date_count=0,
            missing_value_count=0,
            non_numeric_count=0,
            infinite_value_count=0,
            duplicate_date_count=0,
            duplicate_value_conflict_count=0,
            valid_pair_count=0,
            date_start=None,
            date_end=None,
            value_min=None,
            value_max=None,
            value_mean=None,
            value_std=None,
            warnings=warnings,
            errors=errors,
        )

    raw_date_series = raw_df[date_column]
    raw_val_series = raw_df[measurement_column]

    parsed_dates, subdaily_count = _parse_dates_strict(raw_date_series)
    valid_date_mask = parsed_dates.notna()
    invalid_date_count = int((~valid_date_mask).sum())

    # Distinguish blank missing values vs. non-numeric tokens vs. +-inf
    val_as_str = raw_val_series.astype(str).str.strip()
    is_val_blank = raw_val_series.isna() | (val_as_str == "") | (
        val_as_str.str.lower().isin({"nan", "none", "null", "na", "n/a", ""})
    )
    numeric_vals = pd.to_numeric(raw_val_series, errors="coerce")
    non_numeric_mask = (~is_val_blank) & numeric_vals.isna()
    infinite_mask = numeric_vals.notna() & (~np.isfinite(numeric_vals.to_numpy(dtype=float)))
    valid_num_mask = numeric_vals.notna() & (~infinite_mask)

    missing_value_count = int(is_val_blank.sum())
    non_numeric_count = int(non_numeric_mask.sum())
    infinite_value_count = int(infinite_mask.sum())

    status = np.full(len(raw_df), "valid_genuine", dtype=object)
    status[~valid_date_mask] = "invalid_date"
    status[valid_date_mask & is_val_blank] = "missing_value"
    status[valid_date_mask & non_numeric_mask] = "non_numeric_value"
    status[valid_date_mask & infinite_mask] = "infinite_value"

    parsed_df = pd.DataFrame(
        {
            "raw_row_idx": np.arange(len(raw_df), dtype=int),
            "raw_date_str": raw_date_series.astype(str),
            "date": parsed_dates,
            "raw_value_str": raw_val_series.astype(str),
            "value": numeric_vals.where(valid_num_mask, np.nan),
            "status": status,
        }
    )

    valid_pairs_mask = valid_date_mask & valid_num_mask
    valid_pair_count = int(valid_pairs_mask.sum())

    # Check chronological ordering of input valid dates
    valid_dates_seq = parsed_dates[valid_date_mask]
    is_chronological_input = bool(valid_dates_seq.is_monotonic_increasing) if len(valid_dates_seq) > 1 else True

    # Detect duplicate timestamps (among all rows with valid parsed dates)
    valid_date_rows = parsed_df[valid_date_mask].copy()
    dup_date_mask = valid_date_rows.duplicated(subset=["date"], keep=False)
    duplicate_dates_df = valid_date_rows[dup_date_mask].sort_values(["date", "raw_row_idx"]).reset_index(drop=True)
    duplicate_date_count = int(duplicate_dates_df["date"].nunique()) if not duplicate_dates_df.empty else 0

    conflict_count = 0
    if duplicate_date_count > 0:
        for _, grp in duplicate_dates_df.groupby("date"):
            vals = grp["value"].dropna().unique()
            if len(vals) > 1 or grp["value"].isna().any():
                conflict_count += 1

    invalid_rows_df = parsed_df[parsed_df["status"] != "valid_genuine"].copy().reset_index(drop=True)

    genuine_df = (
        parsed_df[valid_pairs_mask]
        .sort_values(["date", "raw_row_idx"])
        .reset_index(drop=True)
    )

    unique_sorted_dates = sorted(parsed_dates[valid_date_mask].unique().tolist())
    freq_info = detect_sampling_frequency(
        [pd.Timestamp(d) for d in unique_sorted_dates],
        subdaily_timestamp_count=subdaily_count,
    )

    active_freq = confirmed_frequency if confirmed_frequency in SUPPORTED_FREQUENCIES else freq_info.detected_frequency

    # Build informative warnings / errors
    if valid_pair_count == 0:
        errors.append(
            "Zero valid (Date, Numeric Measurement) pairs remain after parsing. "
            "Check your column mapping above."
        )
    if invalid_date_count > 0:
        warnings.append(f"{invalid_date_count} row(s) had unparseable or blank dates.")
    if non_numeric_count > 0:
        warnings.append(f"{non_numeric_count} row(s) in `{measurement_column}` contained non-numeric text.")
    if infinite_value_count > 0:
        warnings.append(f"{infinite_value_count} row(s) contained infinite (`inf`/`-inf`) values.")
    if missing_value_count > 0:
        warnings.append(
            f"{missing_value_count} row(s) have blank/missing measurements — preserved honestly as gaps (not interpolated)."
        )
    if duplicate_date_count > 0:
        warnings.append(
            f"{duplicate_date_count} date(s) appear multiple times ({conflict_count} with differing/missing values). "
            "Duplicate dates must be resolved explicitly in Stage F2 validation before forecasting."
        )
    if subdaily_count > 0:
        warnings.append(
            f"{subdaily_count} timestamp(s) include sub-daily clock times. Stage F1 normalizes dates to calendar days; "
            "sub-daily forecasting is not supported."
        )
    if not is_chronological_input:
        warnings.append(
            "Input rows were not in chronological order; preview timeline displays sorted dates without altering raw row indices."
        )
    if (
        confirmed_frequency in SUPPORTED_FREQUENCIES
        and freq_info.detected_frequency in SUPPORTED_FREQUENCIES
        and confirmed_frequency != freq_info.detected_frequency
    ):
        warnings.append(
            f"Frequency mismatch: detected `{freq_info.detected_frequency}` cadence "
            f"({freq_info.rationale}), but `{confirmed_frequency}` is currently selected. "
            "Daily, Weekly, and Monthly series are not interchangeable."
        )

    if not genuine_df.empty:
        vals = genuine_df["value"].to_numpy(dtype=float)
        date_start = pd.Timestamp(genuine_df["date"].iloc[0]).strftime("%Y-%m-%d")
        date_end = pd.Timestamp(genuine_df["date"].iloc[-1]).strftime("%Y-%m-%d")
        val_min = float(np.min(vals))
        val_max = float(np.max(vals))
        val_mean = float(np.mean(vals))
        val_std = float(np.std(vals))
    else:
        date_start = date_end = None
        val_min = val_max = val_mean = val_std = None

    return UploadParseResult(
        raw_df=raw_df,
        filename=filename,
        file_size_bytes=file_size_bytes,
        date_column=date_column,
        measurement_column=measurement_column,
        unit=unit,
        convention=active_conv,
        detected_frequency_info=freq_info,
        confirmed_frequency=active_freq,
        parsed_df=parsed_df,
        genuine_df=genuine_df,
        duplicate_dates_df=duplicate_dates_df,
        invalid_rows_df=invalid_rows_df,
        is_chronological_input=is_chronological_input,
        raw_row_count=len(raw_df),
        valid_date_count=int(valid_date_mask.sum()),
        invalid_date_count=invalid_date_count,
        missing_value_count=missing_value_count,
        non_numeric_count=non_numeric_count,
        infinite_value_count=infinite_value_count,
        duplicate_date_count=duplicate_date_count,
        duplicate_value_conflict_count=conflict_count,
        valid_pair_count=valid_pair_count,
        date_start=date_start,
        date_end=date_end,
        value_min=val_min,
        value_max=val_max,
        value_mean=val_mean,
        value_std=val_std,
        warnings=warnings,
        errors=errors,
    )

"""Stage F2 — Strict data validation, duplicate resolution, frequency-aligned gap preservation, and context/backtest adequacy."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.custom_upload import SUPPORTED_FREQUENCIES, UploadParseResult


DUPLICATE_POLICIES: Dict[str, str] = {
    "reject_conflicts": "Reject conflicting duplicates (Strict Default — deduplicate exact identical repeats only)",
    "reject_any": "Reject any duplicate timestamps (even identical numeric repeats)",
    "keep_latest": "Retain latest uploaded row on duplicate dates (auditable override)",
    "keep_earliest": "Retain earliest uploaded row on duplicate dates (auditable override)",
}


@dataclass(frozen=True)
class FrequencyValidationSpec:
    """Explicit frequency-specific thresholds and allowed forecast horizons."""

    frequency: str
    min_genuine: int
    recommended_genuine: int
    allowed_horizons: Tuple[int, ...]
    default_horizon: int
    step_unit: str
    step_unit_plural: str
    max_missing_pct: float
    gap_warn_periods: int


FREQUENCY_SPECS: Dict[str, FrequencyValidationSpec] = {
    "Daily": FrequencyValidationSpec(
        frequency="Daily",
        min_genuine=90,
        recommended_genuine=365,
        allowed_horizons=(7, 14, 30, 60, 90, 180, 365),
        default_horizon=30,
        step_unit="day",
        step_unit_plural="days",
        max_missing_pct=55.0,
        gap_warn_periods=30,
    ),
    "Weekly": FrequencyValidationSpec(
        frequency="Weekly",
        min_genuine=52,
        recommended_genuine=104,
        allowed_horizons=(4, 8, 12, 26, 52),
        default_horizon=12,
        step_unit="week",
        step_unit_plural="weeks",
        max_missing_pct=55.0,
        gap_warn_periods=4,
    ),
    "Monthly": FrequencyValidationSpec(
        frequency="Monthly",
        min_genuine=24,
        recommended_genuine=48,
        allowed_horizons=(1, 3, 6, 12, 18, 24),
        default_horizon=6,
        step_unit="month",
        step_unit_plural="months",
        max_missing_pct=55.0,
        gap_warn_periods=3,
    ),
}

_WEEKDAY_CODE: Tuple[str, ...] = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")


@dataclass(frozen=True)
class ValidationCheckItem:
    """Single rule result inside the Stage F2 validation audit."""

    check_name: str
    status: str  # "PASS", "WARNING", "FAIL"
    detail: str


@dataclass
class ValidationReport:
    """Complete structured Stage F2 validation report for UI rendering and Stage F5 export."""

    filename: str
    overall_status: str  # "PASS", "WARNING", "FAIL"
    ready_for_inference: bool
    original_row_count: int
    valid_observation_count: int
    raw_missing_value_count: int
    invalid_date_count: int
    non_numeric_value_count: int
    infinite_value_count: int
    duplicate_timestamp_count: int
    duplicate_conflict_count: int
    duplicate_policy: str
    duplicate_resolution_notes: str
    detected_frequency: Optional[str]
    confirmed_frequency: Optional[str]
    grid_anchor_rule: str
    total_calendar_periods: int
    missing_calendar_periods: int
    missing_calendar_pct: float
    longest_consecutive_gap: int
    historical_context_status: str  # "PASS", "WARNING", "FAIL"
    historical_context_note: str
    selected_horizon_steps: int
    horizon_unit: str
    backtest_suitability: str  # "SUFFICIENT", "LIMITED", "UNAVAILABLE"
    backtest_pre_origin_genuine: int
    backtest_heldout_genuine: int
    backtest_note: str
    unit: str
    convention: str
    checks: List[ValidationCheckItem] = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["checks"] = [asdict(c) for c in self.checks]
        return d

    def to_summary_rows(self) -> List[Dict[str, str]]:
        return [
            {"Field": "Overall Validation Status", "Value": self.overall_status},
            {"Field": "Ready for Stage F3 Inference", "Value": "Yes" if self.ready_for_inference else "No (Blocked)"},
            {"Field": "Uploaded File", "Value": self.filename},
            {"Field": "Original Row Count", "Value": f"{self.original_row_count:,}"},
            {"Field": "Valid Genuine Observations (Post-Dedup)", "Value": f"{self.valid_observation_count:,}"},
            {"Field": "Raw Missing Measurements", "Value": f"{self.raw_missing_value_count:,}"},
            {"Field": "Invalid Date Rows", "Value": f"{self.invalid_date_count:,}"},
            {"Field": "Non-Numeric / Infinite Rows", "Value": f"{self.non_numeric_value_count + self.infinite_value_count:,} ({self.non_numeric_value_count} text, {self.infinite_value_count} inf)"},
            {"Field": "Duplicate Timestamps", "Value": f"{self.duplicate_timestamp_count:,} ({self.duplicate_conflict_count:,} conflicting)"},
            {"Field": "Duplicate Resolution Decision", "Value": f"{self.duplicate_policy}: {self.duplicate_resolution_notes}"},
            {"Field": "Detected / Confirmed Frequency", "Value": f"{self.detected_frequency or 'Irregular'} / {self.confirmed_frequency or 'Unconfirmed'}"},
            {"Field": "Calendar Alignment Rule", "Value": self.grid_anchor_rule},
            {"Field": "Aligned Calendar Periods", "Value": f"{self.total_calendar_periods:,}"},
            {"Field": "Missing Calendar Periods (NaN)", "Value": f"{self.missing_calendar_periods:,} ({self.missing_calendar_pct:.2f}%)"},
            {"Field": "Longest Consecutive Gap", "Value": f"{self.longest_consecutive_gap:,} {self.horizon_unit}(s)"},
            {"Field": "Historical Context Adequacy", "Value": f"{self.historical_context_status} — {self.historical_context_note}"},
            {"Field": f"Held-Out Backtest Suitability (+{self.selected_horizon_steps} {self.horizon_unit}s)", "Value": f"{self.backtest_suitability} — {self.backtest_note}"},
            {"Field": "Units & Convention", "Value": f"{self.unit} · {self.convention}"},
        ]

    def to_json(self) -> str:
        return json.dumps(self.to_flat_dict(), indent=2)


@dataclass
class ValidationResult:
    """Validated, gap-preserved aligned series paired with its Stage F2 report."""

    report: ValidationReport
    aligned_df: pd.DataFrame  # columns: period_date, raw_observation_date, value, observed, interpolated, missing, period_status
    resolved_genuine_df: pd.DataFrame
    bin_collisions_df: pd.DataFrame

    @property
    def is_valid(self) -> bool:
        return self.report.ready_for_inference


def _longest_false_run(observed_flags: np.ndarray) -> int:
    """Return longest contiguous streak of False values in a boolean array."""
    longest = 0
    current = 0
    for flag in observed_flags:
        if not bool(flag):
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return int(longest)


def _resolve_duplicates(
    parse_result: UploadParseResult,
    duplicate_policy: str,
) -> Tuple[pd.DataFrame, str, str, str]:
    """
    Apply explicit duplicate resolution without ever silently averaging conflicting values.
    Returns (resolved_df, check_status, note, audit_detail).
    """
    if duplicate_policy not in DUPLICATE_POLICIES:
        return (
            pd.DataFrame(),
            "FAIL",
            f"Unsupported duplicate policy `{duplicate_policy}`.",
            "Invalid policy specification.",
        )

    valid_date_df = parse_result.parsed_df[parse_result.parsed_df["date"].notna()].copy()
    dup_date_count = parse_result.duplicate_date_count
    conflict_count = parse_result.duplicate_value_conflict_count

    if dup_date_count == 0:
        clean = parse_result.genuine_df.sort_values(["date", "raw_row_idx"]).reset_index(drop=True)
        return (
            clean,
            "PASS",
            "Zero duplicate timestamps detected.",
            "No deduplication needed.",
        )

    if duplicate_policy == "reject_any":
        return (
            pd.DataFrame(),
            "FAIL",
            f"Rejected: `{dup_date_count}` duplicate date(s) exist and strict policy forbids all duplicate timestamps.",
            f"Rejected under `reject_any` ({dup_date_count} duplicate dates).",
        )

    if duplicate_policy == "reject_conflicts" and conflict_count > 0:
        return (
            pd.DataFrame(),
            "FAIL",
            f"Rejected: `{conflict_count}` duplicate date(s) contain conflicting or mixed blank measurements. "
            "Inspect the Duplicates tab and either fix the source CSV or explicitly choose `keep_latest` / `keep_earliest`.",
            f"Rejected under `reject_conflicts` ({conflict_count} conflicting dates out of {dup_date_count} duplicate dates).",
        )

    # Now either (reject_conflicts & all duplicates are exact numerical copies) OR user picked keep_latest / keep_earliest
    genuine = parse_result.genuine_df.sort_values(["date", "raw_row_idx"]).copy()
    before_rows = len(genuine)

    if duplicate_policy == "keep_latest":
        resolved = genuine.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        dropped = before_rows - len(resolved)
        status = "WARNING" if conflict_count > 0 else "PASS"
        note = (
            f"User-selected `keep_latest` retained the latest uploaded measurement on {dup_date_count} duplicate date(s) "
            f"({dropped} earlier/duplicate row(s) excluded; {conflict_count} had differing values). No values were averaged."
        )
        return resolved, status, note, note

    # reject_conflicts (exact copies only) or keep_earliest
    resolved = genuine.drop_duplicates(subset=["date"], keep="first").reset_index(drop=True)
    dropped = before_rows - len(resolved)
    if duplicate_policy == "reject_conflicts":
        note = (
            f"Exact identical duplicate rows on {dup_date_count} date(s) deduplicated ({dropped} exact repeat row(s) removed; "
            "0 conflicting values)."
        )
        return resolved, "PASS", note, note

    status = "WARNING" if conflict_count > 0 else "PASS"
    note = (
        f"User-selected `keep_earliest` retained the earliest uploaded measurement on {dup_date_count} duplicate date(s) "
        f"({dropped} later/duplicate row(s) excluded; {conflict_count} had differing values). No values were averaged."
    )
    return resolved, status, note, note


def _align_to_regular_calendar_grid(
    resolved_df: pd.DataFrame,
    frequency: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, List[ValidationCheckItem]]:
    """
    Build a strictly gap-preserved regular calendar grid (`Daily`, `Weekly`, `Monthly`)
    without interpolating any missing calendar periods.
    Returns (aligned_df, bin_collisions_df, anchor_rule_str, extra_checks).
    """
    checks: List[ValidationCheckItem] = []
    if resolved_df.empty:
        return pd.DataFrame(), pd.DataFrame(), "N/A", checks

    df = resolved_df.sort_values("date").reset_index(drop=True).copy()
    dates = pd.DatetimeIndex(df["date"])

    if frequency == "Daily":
        anchor_rule = "Daily calendar grid (`freq='D'`)"
        grid = pd.date_range(dates.min(), dates.max(), freq="D")
        aligned = pd.DataFrame({"period_date": grid})
        src = df[["date", "value"]].rename(columns={"date": "raw_observation_date"})
        src["period_date"] = src["raw_observation_date"]
        aligned = aligned.merge(src, on="period_date", how="left")
        collisions = pd.DataFrame()

    elif frequency == "Weekly":
        dominant_wd = int(pd.Series(dates.dayofweek).value_counts().idxmax())
        wd_code = _WEEKDAY_CODE[dominant_wd]
        freq_str = f"W-{wd_code}"
        anchor_rule = f"Weekly calendar grid anchored to dominant weekday (`{freq_str}`)"

        periods = dates.to_period(freq_str)
        df["period_date"] = periods.to_timestamp(how="end").normalize()

        dup_bin_mask = df.duplicated(subset=["period_date"], keep=False)
        collisions = df[dup_bin_mask].copy()
        if not collisions.empty:
            n_colliding_weeks = int(collisions["period_date"].nunique())
            checks.append(
                ValidationCheckItem(
                    check_name="Weekly Calendar Bin Uniqueness",
                    status="FAIL",
                    detail=(
                        f"{n_colliding_weeks} weekly bucket(s) (`{freq_str}`) contain multiple distinct observation dates. "
                        "Sub-weekly clusters cannot be placed onto a weekly grid without silent averaging or data loss."
                    ),
                )
            )
            return pd.DataFrame(), collisions, anchor_rule, checks

        full_periods = pd.period_range(periods.min(), periods.max(), freq=freq_str)
        aligned = pd.DataFrame({"period_date": full_periods.to_timestamp(how="end").normalize()})
        src = df[["period_date", "date", "value"]].rename(columns={"date": "raw_observation_date"})
        aligned = aligned.merge(src, on="period_date", how="left")

    elif frequency == "Monthly":
        anchor_rule = "Monthly calendar grid (`freq='MS'`, 1st of month label preserving raw observation date)"
        periods = dates.to_period("M")
        df["period_date"] = periods.to_timestamp(how="start").normalize()

        dup_bin_mask = df.duplicated(subset=["period_date"], keep=False)
        collisions = df[dup_bin_mask].copy()
        if not collisions.empty:
            n_colliding_months = int(collisions["period_date"].nunique())
            checks.append(
                ValidationCheckItem(
                    check_name="Monthly Calendar Bin Uniqueness",
                    status="FAIL",
                    detail=(
                        f"{n_colliding_months} calendar month(s) contain multiple measurements on different days. "
                        "Sub-monthly records cannot be treated cleanly as single monthly observations without aggregation."
                    ),
                )
            )
            return pd.DataFrame(), collisions, anchor_rule, checks

        full_periods = pd.period_range(periods.min(), periods.max(), freq="M")
        aligned = pd.DataFrame({"period_date": full_periods.to_timestamp(how="start").normalize()})
        src = df[["period_date", "date", "value"]].rename(columns={"date": "raw_observation_date"})
        aligned = aligned.merge(src, on="period_date", how="left")

    else:
        checks.append(
            ValidationCheckItem(
                check_name="Frequency Specification",
                status="FAIL",
                detail=f"Unsupported frequency `{frequency}`; expected Daily, Weekly, or Monthly.",
            )
        )
        return pd.DataFrame(), pd.DataFrame(), "Unsupported", checks

    aligned["observed"] = aligned["value"].notna()
    aligned["interpolated"] = False  # Strictly guaranteed: zero silent interpolation
    aligned["missing"] = ~aligned["observed"]
    aligned["period_status"] = np.where(aligned["observed"], "genuine_observed", "missing_calendar_gap")
    return aligned, collisions, anchor_rule, checks


def validate_custom_upload(
    parse_result: UploadParseResult,
    duplicate_policy: str = "reject_conflicts",
    horizon_steps: Optional[int] = None,
) -> ValidationResult:
    """
    Execute full Stage F2 validation on an UploadParseResult:
    - Date/numeric sanity + duplicate resolution (never averaging conflicting points)
    - Explicit cadence cross-check (Daily/Weekly/Monthly never treated interchangeably)
    - Regular calendar alignment preserving all gaps as explicit NaN / observed=False
    - Minimum historical context adequacy (Daily 90 / Weekly 52 / Monthly 24)
    - Held-out backtest suitability check at `horizon_steps`
    """
    checks: List[ValidationCheckItem] = []

    freq = parse_result.confirmed_frequency
    freq_info = parse_result.detected_frequency_info
    spec = FREQUENCY_SPECS.get(freq) if freq in FREQUENCY_SPECS else None
    unit_singular = spec.step_unit if spec else "step"
    active_horizon = (
        int(horizon_steps)
        if horizon_steps is not None
        else (spec.default_horizon if spec else 30)
    )

    # 1. Input parsing check
    if not parse_result.is_parse_valid:
        checks.append(
            ValidationCheckItem(
                check_name="Schema & Numeric Parsing",
                status="FAIL",
                detail="; ".join(parse_result.errors) or "Upload parse failed.",
            )
        )
    else:
        msg = (
            f"{parse_result.valid_pair_count:,} finite numeric measurements parsed cleanly across "
            f"{parse_result.raw_row_count:,} raw row(s)."
        )
        if parse_result.invalid_date_count > 0 or parse_result.non_numeric_count > 0 or parse_result.infinite_value_count > 0:
            checks.append(
                ValidationCheckItem(
                    check_name="Schema & Numeric Parsing",
                    status="WARNING",
                    detail=(
                        f"{msg} Excluded {parse_result.invalid_date_count} invalid-date, "
                        f"{parse_result.non_numeric_count} non-numeric, and {parse_result.infinite_value_count} infinite row(s)."
                    ),
                )
            )
        else:
            checks.append(ValidationCheckItem("Schema & Numeric Parsing", "PASS", msg))

    # 2. Sub-daily timestamp guard
    if freq_info.subdaily_timestamp_count > 0:
        checks.append(
            ValidationCheckItem(
                check_name="Calendar-Resolution Guard",
                status="FAIL" if freq_info.subdaily_timestamp_count > max(2, int(0.1 * max(1, parse_result.valid_date_count))) else "WARNING",
                detail=(
                    f"Detected {freq_info.subdaily_timestamp_count} sub-daily timestamp(s) with non-zero clock times. "
                    "Only Daily, Weekly, and Monthly frequencies are supported."
                ),
            )
        )

    # 3. Frequency compatibility guard (reject incompatible cadences)
    if freq not in FREQUENCY_SPECS:
        checks.append(
            ValidationCheckItem(
                check_name="Sampling Frequency Validation",
                status="FAIL",
                detail="Confirmed frequency is unresolved or unsupported. Must be Daily, Weekly, or Monthly.",
            )
        )
    elif freq_info.detected_frequency is None:
        checks.append(
            ValidationCheckItem(
                check_name="Sampling Frequency Validation",
                status="FAIL",
                detail=(
                    f"Irregular or insufficient timestamps prevent reliable `{freq}` alignment: {freq_info.rationale}"
                ),
            )
        )
    elif freq_info.detected_frequency != freq:
        checks.append(
            ValidationCheckItem(
                check_name="Sampling Frequency Compatibility",
                status="FAIL",
                detail=(
                    f"Rejected: confirmed frequency `{freq}` conflicts with detected cadence "
                    f"`{freq_info.detected_frequency}` ({freq_info.rationale}). "
                    "Daily, Weekly, and Monthly series are not interchangeable."
                ),
            )
        )
    elif freq_info.confidence == "low":
        checks.append(
            ValidationCheckItem(
                check_name="Sampling Frequency Regularity",
                status="WARNING",
                detail=f"Low cadence regularity confidence for `{freq}`: {freq_info.rationale}",
            )
        )
    else:
        checks.append(
            ValidationCheckItem(
                check_name="Sampling Frequency Compatibility",
                status="PASS",
                detail=f"Confirmed `{freq}` matches detected `{freq_info.detected_frequency}` ({freq_info.confidence} confidence).",
            )
        )

    # 4. Duplicate resolution check
    resolved_df, dup_status, dup_note, dup_audit = _resolve_duplicates(parse_result, duplicate_policy)
    checks.append(ValidationCheckItem("Duplicate Timestamp Handling", dup_status, dup_note))

    # Determine early if alignment can proceed cleanly
    has_blocking_pre_error = any(c.status == "FAIL" for c in checks) or resolved_df.empty or spec is None
    aligned_df = pd.DataFrame()
    collisions_df = pd.DataFrame()
    anchor_rule = "Not aligned due to earlier validation error"

    if not has_blocking_pre_error and spec is not None:
        aligned_df, collisions_df, anchor_rule, grid_checks = _align_to_regular_calendar_grid(resolved_df, spec.frequency)
        checks.extend(grid_checks)

    # 5. Gap & Completeness Metrics
    if not aligned_df.empty and spec is not None:
        obs_arr = aligned_df["observed"].to_numpy(dtype=bool)
        total_periods = int(len(aligned_df))
        valid_obs_count = int(obs_arr.sum())
        missing_periods = int(total_periods - valid_obs_count)
        missing_pct = round(100.0 * missing_periods / total_periods, 2) if total_periods > 0 else 100.0
        longest_gap = _longest_false_run(obs_arr)

        if missing_pct > spec.max_missing_pct:
            checks.append(
                ValidationCheckItem(
                    check_name="Missing Data & Calendar Gaps",
                    status="FAIL",
                    detail=(
                        f"Excessive missingness: {missing_periods:,} of {total_periods:,} `{spec.frequency}` periods "
                        f"({missing_pct:.1f}%) are empty NaN gaps (limit <= {spec.max_missing_pct:.0f}%)."
                    ),
                )
            )
        elif longest_gap > spec.gap_warn_periods or missing_pct >= 10.0:
            checks.append(
                ValidationCheckItem(
                    check_name="Missing Data & Calendar Gaps",
                    status="WARNING",
                    detail=(
                        f"{missing_periods:,} missing `{spec.frequency}` period(s) ({missing_pct:.1f}%), "
                        f"longest consecutive gap = {longest_gap} {spec.step_unit}(s). Gaps are preserved strictly as NaN "
                        "(never interpolated); wide gaps may reduce forecast reliability."
                    ),
                )
            )
        else:
            checks.append(
                ValidationCheckItem(
                    check_name="Missing Data & Calendar Gaps",
                    status="PASS",
                    detail=(
                        f"{missing_periods:,} missing period(s) ({missing_pct:.1f}%), longest gap = "
                        f"{longest_gap} {spec.step_unit}(s); preserved as NaN."
                    ),
                )
            )

        # Zero-variance degenerate series check
        vals = aligned_df.loc[aligned_df["observed"], "value"].to_numpy(dtype=float)
        if len(vals) > 0 and float(np.nanstd(vals)) < 1e-12:
            checks.append(
                ValidationCheckItem(
                    check_name="Measurement Variability",
                    status="WARNING",
                    detail="All valid observations have identical numeric value (zero variance).",
                )
            )

        # 6. Historical context adequacy thresholds
        if valid_obs_count < spec.min_genuine:
            ctx_status = "FAIL"
            ctx_note = (
                f"Insufficient history for `{spec.frequency}`: {valid_obs_count:,} genuine observations found; "
                f"minimum {spec.min_genuine:,} required ({spec.recommended_genuine:,} recommended). "
                "Minimum thresholds gate pipeline compatibility, NOT accuracy guarantees."
            )
        elif valid_obs_count < spec.recommended_genuine:
            ctx_status = "WARNING"
            ctx_note = (
                f"Meets minimum `{spec.frequency}` threshold ({valid_obs_count:,} >= {spec.min_genuine:,}), "
                f"but below the recommended {spec.recommended_genuine:,} observations (~full seasonal coverage). "
                "This threshold checks data quantity only, NOT forecast accuracy."
            )
        else:
            ctx_status = "PASS"
            ctx_note = (
                f"{valid_obs_count:,} genuine `{spec.frequency}` observations satisfy both minimum ({spec.min_genuine:,}) "
                f"and recommended ({spec.recommended_genuine:,}) history lengths (accuracy still depends on backtest)."
            )
        checks.append(ValidationCheckItem("Historical Context Adequacy", ctx_status, ctx_note))

        # 7. Held-out historical backtest suitability at active_horizon
        split_idx = total_periods - active_horizon
        if split_idx <= 0:
            bt_status = "UNAVAILABLE"
            pre_origin_genuine = 0
            heldout_genuine = 0
            bt_note = (
                f"Selected horizon (+{active_horizon} {spec.step_unit_plural}) equals or exceeds total aligned span "
                f"({total_periods} {spec.step_unit_plural}). Reduce horizon or supply longer history for held-out backtesting."
            )
            checks.append(ValidationCheckItem("Held-Out Backtest Suitability", "WARNING", bt_note))
        else:
            pre_origin_genuine = int(obs_arr[:split_idx].sum())
            heldout_genuine = int(obs_arr[split_idx:].sum())
            min_eval_targets = max(2, min(active_horizon, math.ceil(0.4 * active_horizon)))
            min_partial_ctx = max(20, spec.min_genuine // 2)

            if pre_origin_genuine >= spec.min_genuine and heldout_genuine >= min_eval_targets:
                bt_status = "SUFFICIENT"
                bt_note = (
                    f"Ready for causal held-out evaluation: {pre_origin_genuine:,} genuine pre-origin observations "
                    f"(>= {spec.min_genuine:,}) and {heldout_genuine:,}/{active_horizon} genuine target points inside held-out window."
                )
                checks.append(ValidationCheckItem("Held-Out Backtest Suitability", "PASS", bt_note))
            elif pre_origin_genuine >= min_partial_ctx and heldout_genuine >= 2:
                bt_status = "LIMITED"
                bt_note = (
                    f"Limited held-out backtest: pre-origin context has {pre_origin_genuine:,} genuine points "
                    f"(below full {spec.min_genuine:,} threshold) or sparse targets ({heldout_genuine:,}/{active_horizon}). "
                    "Backtest diagnostics remain possible with reduced context warning."
                )
                checks.append(ValidationCheckItem("Held-Out Backtest Suitability", "WARNING", bt_note))
            else:
                bt_status = "UNAVAILABLE"
                bt_note = (
                    f"Cannot run a meaningful +{active_horizon} {spec.step_unit} held-out backtest: "
                    f"pre-origin genuine = {pre_origin_genuine:,}, held-out genuine targets = {heldout_genuine:,}. "
                    "Try a shorter horizon or longer historical file."
                )
                checks.append(ValidationCheckItem("Held-Out Backtest Suitability", "WARNING", bt_note))

    else:
        total_periods = 0
        valid_obs_count = len(resolved_df)
        missing_periods = 0
        missing_pct = 0.0
        longest_gap = 0
        ctx_status = "FAIL"
        ctx_note = "Context adequacy cannot be confirmed because validation failed prior to regular calendar alignment."
        bt_status = "UNAVAILABLE"
        pre_origin_genuine = 0
        heldout_genuine = 0
        bt_note = "Held-out backtest unavailable until blocking validation errors are resolved."

    # Overall status aggregation
    if any(c.status == "FAIL" for c in checks):
        overall_status = "FAIL"
        ready_for_inference = False
    elif any(c.status == "WARNING" for c in checks):
        overall_status = "WARNING"
        ready_for_inference = True
    else:
        overall_status = "PASS"
        ready_for_inference = True

    report = ValidationReport(
        filename=parse_result.filename,
        overall_status=overall_status,
        ready_for_inference=ready_for_inference,
        original_row_count=parse_result.raw_row_count,
        valid_observation_count=valid_obs_count,
        raw_missing_value_count=parse_result.missing_value_count,
        invalid_date_count=parse_result.invalid_date_count,
        non_numeric_value_count=parse_result.non_numeric_count,
        infinite_value_count=parse_result.infinite_value_count,
        duplicate_timestamp_count=parse_result.duplicate_date_count,
        duplicate_conflict_count=parse_result.duplicate_value_conflict_count,
        duplicate_policy=duplicate_policy,
        duplicate_resolution_notes=dup_audit,
        detected_frequency=freq_info.detected_frequency,
        confirmed_frequency=freq,
        grid_anchor_rule=anchor_rule,
        total_calendar_periods=total_periods,
        missing_calendar_periods=missing_periods,
        missing_calendar_pct=missing_pct,
        longest_consecutive_gap=longest_gap,
        historical_context_status=ctx_status,
        historical_context_note=ctx_note,
        selected_horizon_steps=active_horizon,
        horizon_unit=unit_singular,
        backtest_suitability=bt_status,
        backtest_pre_origin_genuine=pre_origin_genuine,
        backtest_heldout_genuine=heldout_genuine,
        backtest_note=bt_note,
        unit=parse_result.unit,
        convention=parse_result.convention,
        checks=checks,
    )

    return ValidationResult(
        report=report,
        aligned_df=aligned_df,
        resolved_genuine_df=resolved_df,
        bin_collisions_df=collisions_df,
    )

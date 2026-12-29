"""Stage F5 — Export builders for Forecast CSV, Forecast Summary JSON, and Data Validation Report JSON/CSV."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.chronos_worker import QUANTILE_COLUMNS, QUANTILE_LEVELS
from utils.custom_inference import CustomForecastResult
from utils.custom_upload import UploadParseResult
from utils.custom_validation import ValidationReport, ValidationResult


def sanitize_export_stem(filename: str) -> str:
    """Turn an uploaded filename into a filesystem-safe lowercase/underscore stem."""
    raw_stem = Path(filename or "groundwater_series").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("._-")
    return cleaned or "groundwater_series"


def build_export_filenames(
    filename: str,
    frequency: Optional[str],
    horizon_steps: int,
) -> Dict[str, str]:
    """Generate consistent descriptive filenames matching the uploaded dataset & settings."""
    stem = sanitize_export_stem(filename)
    freq_slug = (frequency or "unresolved").lower()
    return {
        "forecast_csv": f"{stem}_{freq_slug}_h{int(horizon_steps)}_chronos2_forecast.csv",
        "forecast_summary_json": f"{stem}_{freq_slug}_h{int(horizon_steps)}_chronos2_summary.json",
        "validation_json": f"{stem}_{freq_slug}_validation_report.json",
        "validation_csv": f"{stem}_{freq_slug}_validation_report.csv",
    }


def build_forecast_export_df(
    validation_result: ValidationResult,
    forecast_result: CustomForecastResult,
) -> pd.DataFrame:
    """
    Build the complete downloadable Forecast CSV containing non-overlapping chronological splits:
    - `Historical`: genuine pre-backtest (or full pre-future) aligned history with gaps kept as NaN
    - `Backtest`: single-origin causal holdout predictions vs. genuine observed targets (when executed)
    - `Future`: future Chronos-2 Zero-Shot Q50 & native Q10..Q90 predictions (Actual_Observed ALWAYS NaN)
    """
    if not forecast_result.ok or forecast_result.future_df.empty:
        raise ValueError("Cannot build Forecast CSV export for an unsuccessful or empty forecast result.")

    rep = validation_result.report
    aligned_df = validation_result.aligned_df.sort_values("period_date").copy()
    aligned_df["period_date"] = pd.to_datetime(aligned_df["period_date"])

    bt_df = forecast_result.backtest_df.copy()
    fut_df = forecast_result.future_df.copy()
    bt_origin = forecast_result.backtest_metrics.origin_date

    # Exclude held-out backtest dates from Historical block so Historical + Backtest + Future never duplicate dates
    if not bt_df.empty and bt_origin:
        hist_grid = aligned_df[aligned_df["period_date"] <= pd.Timestamp(bt_origin)].copy()
    else:
        hist_grid = aligned_df.copy()

    def _empty_q_dict(n: int) -> Dict[str, np.ndarray]:
        return {col: np.full(n, np.nan, dtype=float) for col in QUANTILE_COLUMNS}

    # 1. Historical genuine measurements + explicit gaps
    hist_n = len(hist_grid)
    hist_obs_mask = hist_grid["observed"].to_numpy(dtype=bool) & (~hist_grid["interpolated"].to_numpy(dtype=bool))
    hist_block = pd.DataFrame(
        {
            "Split": ["Historical"] * hist_n,
            "Date": hist_grid["period_date"].dt.strftime("%Y-%m-%d").tolist(),
            "Origin_Date": [""] * hist_n,
            "Actual_Observed": np.where(hist_obs_mask, hist_grid["value"].to_numpy(dtype=float), np.nan),
            "Predicted_Q50": np.full(hist_n, np.nan, dtype=float),
            **_empty_q_dict(hist_n),
            "Unit": [rep.unit] * hist_n,
            "Measurement_Convention": [rep.convention] * hist_n,
            "Frequency": [forecast_result.frequency] * hist_n,
            "Forecast_Horizon": [int(forecast_result.horizon_steps)] * hist_n,
            "Model": [forecast_result.model_name] * hist_n,
            "Observed": hist_obs_mask.tolist(),
            "Interpolated": [False] * hist_n,
        }
    )

    blocks: List[pd.DataFrame] = [hist_block]

    # 2. Single-origin causal held-out backtest rows (when available)
    if not bt_df.empty:
        bt_n = len(bt_df)
        bt_obs_mask = bt_df["Target_Is_Observed"].to_numpy(dtype=bool) & np.isfinite(
            bt_df["Actual"].to_numpy(dtype=float)
        )
        bt_block = pd.DataFrame(
            {
                "Split": ["Backtest"] * bt_n,
                "Date": bt_df["Target_Date"].astype(str).tolist(),
                "Origin_Date": bt_df["Origin_Date"].astype(str).tolist(),
                "Actual_Observed": np.where(bt_obs_mask, bt_df["Actual"].to_numpy(dtype=float), np.nan),
                "Predicted_Q50": bt_df["Prediction_Q50"].to_numpy(dtype=float),
                **{col: bt_df[col].to_numpy(dtype=float) for col in QUANTILE_COLUMNS},
                "Unit": [rep.unit] * bt_n,
                "Measurement_Convention": [rep.convention] * bt_n,
                "Frequency": [forecast_result.frequency] * bt_n,
                "Forecast_Horizon": [int(forecast_result.horizon_steps)] * bt_n,
                "Model": [forecast_result.model_name] * bt_n,
                "Observed": bt_obs_mask.tolist(),
                "Interpolated": [False] * bt_n,
            }
        )
        blocks.append(bt_block)

    # 3. Future forecast rows (Actual_Observed strictly NaN, Observed strictly False)
    fut_n = len(fut_df)
    fut_block = pd.DataFrame(
        {
            "Split": ["Future"] * fut_n,
            "Date": fut_df["Forecast_Date"].astype(str).tolist(),
            "Origin_Date": fut_df["Origin_Date"].astype(str).tolist(),
            "Actual_Observed": np.full(fut_n, np.nan, dtype=float),
            "Predicted_Q50": fut_df["Prediction_Q50"].to_numpy(dtype=float),
            **{col: fut_df[col].to_numpy(dtype=float) for col in QUANTILE_COLUMNS},
            "Unit": [rep.unit] * fut_n,
            "Measurement_Convention": [rep.convention] * fut_n,
            "Frequency": [forecast_result.frequency] * fut_n,
            "Forecast_Horizon": [int(forecast_result.horizon_steps)] * fut_n,
            "Model": [forecast_result.model_name] * fut_n,
            "Observed": [False] * fut_n,
            "Interpolated": [False] * fut_n,
        }
    )
    blocks.append(fut_block)

    ordered_cols = [
        "Split",
        "Date",
        "Origin_Date",
        "Actual_Observed",
        "Predicted_Q50",
        *QUANTILE_COLUMNS,
        "Unit",
        "Measurement_Convention",
        "Frequency",
        "Forecast_Horizon",
        "Model",
        "Observed",
        "Interpolated",
    ]
    out_df = pd.concat(blocks, ignore_index=True)[ordered_cols]
    return out_df


def build_forecast_csv_bytes(
    validation_result: ValidationResult,
    forecast_result: CustomForecastResult,
) -> bytes:
    """Serialize Forecast CSV cleanly with UTF-8 encoding."""
    df = build_forecast_export_df(validation_result=validation_result, forecast_result=forecast_result)
    return df.to_csv(index=False).encode("utf-8")


def build_forecast_summary_dict(
    parse_result: UploadParseResult,
    validation_result: ValidationResult,
    forecast_result: CustomForecastResult,
) -> Dict[str, Any]:
    """Build complete machine-readable Forecast Summary JSON reflecting current inputs & metrics."""
    if not forecast_result.ok or forecast_result.future_df.empty:
        raise ValueError("Cannot build Forecast Summary JSON for an unsuccessful forecast run.")

    rep = validation_result.report
    bt_m = forecast_result.backtest_metrics
    meta = forecast_result.runtime_meta
    fut_df = forecast_result.future_df
    bt_df = forecast_result.backtest_df

    mem_load = meta.get("memory_after_load_mb") or {}
    mem_inf = meta.get("memory_after_inference_mb") or {}

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "name": forecast_result.model_name,
            "checkpoint": forecast_result.checkpoint,
            "chronos_version": meta.get("chronos_version"),
            "torch_version": meta.get("torch_version"),
            "transformers_version": meta.get("transformers_version"),
        },
        "dataset": {
            "filename": parse_result.filename,
            "original_row_count": parse_result.raw_row_count,
            "date_column": parse_result.date_column,
            "measurement_column": parse_result.measurement_column,
            "unit": forecast_result.unit,
            "measurement_convention": forecast_result.convention,
            "duplicate_policy": rep.duplicate_policy,
        },
        "forecast_configuration": {
            "frequency": forecast_result.frequency,
            "horizon_steps": int(forecast_result.horizon_steps),
            "horizon_unit": forecast_result.horizon_unit,
            "future_origin_date": forecast_result.future_origin_date,
            "future_start_date": str(fut_df["Forecast_Date"].iloc[0]),
            "future_end_date": str(fut_df["Forecast_Date"].iloc[-1]),
            "context_steps_used": int(forecast_result.future_context_steps),
            "context_genuine_observations": int(forecast_result.future_context_genuine),
            "context_missing_nan_steps": int(forecast_result.future_context_nans),
        },
        "execution_runtime": {
            "execution_mode": meta.get("execution_mode"),
            "device": meta.get("device"),
            "gpu_name": meta.get("gpu_name"),
            "model_load_seconds": meta.get("load_seconds"),
            "future_inference_seconds": meta.get("future_inference_seconds"),
            "backtest_inference_seconds": meta.get("backtest_inference_seconds"),
            "total_wall_seconds": meta.get("subprocess_wall_seconds") or meta.get("total_wall_seconds"),
            "peak_working_set_mb": mem_inf.get("peak_working_set_mb") or mem_load.get("peak_working_set_mb"),
        },
        "backtest_evaluation": {
            "backtest_type": bt_m.evaluation_type,
            "available": bool(bt_m.available),
            "origin_date": bt_m.origin_date,
            "evaluation_start_date": str(bt_df["Target_Date"].iloc[0]) if not bt_df.empty else None,
            "evaluation_end_date": str(bt_df["Target_Date"].iloc[-1]) if not bt_df.empty else None,
            "matched_observed_count": int(bt_m.matched_observed_count),
            "excluded_missing_count": int(bt_m.excluded_missing_count),
            "mae": bt_m.mae,
            "rmse": bt_m.rmse,
            "mase": bt_m.mase,
            "mase_scale_method": bt_m.mase_scale_method,
            "wis": bt_m.wis,
            "picp80_pct": bt_m.picp80_pct,
            "quantile_crossing_count": int(bt_m.quantile_crossing_count),
            "note": bt_m.note,
        },
        "uncertainty_disclosure": {
            "quantile_levels": list(QUANTILE_LEVELS),
            "quantile_columns": list(QUANTILE_COLUMNS),
            "intervals_calibrated": False,
            "interval_source": "Native Raw Chronos-2 Quantiles (Uncalibrated)",
            "cqr_note": (
                "Prediction intervals reflect native uncalibrated Chronos-2 uncertainty estimates; "
                "Horizon-Wise CQR was fitted only to the 5 benchmark wells in the research study."
            ),
        },
        "validation_status": {
            "overall_status": rep.overall_status,
            "historical_context_status": rep.historical_context_status,
            "backtest_suitability": rep.backtest_suitability,
            "valid_observation_count": int(rep.valid_observation_count),
            "missing_calendar_periods": int(rep.missing_calendar_periods),
            "longest_consecutive_gap": int(rep.longest_consecutive_gap),
        },
        "limitations": [
            "Backtesting uses a Single-Origin Causal Holdout, not multi-origin rolling evaluation.",
            "Prediction intervals are native raw Chronos-2 quantiles and are uncalibrated.",
            "Only univariate groundwater level history is passed; precipitation, pumping, and hydrogeological covariates are not modeled.",
            "Future predicted values are statistical TSFM forecasts, never genuine actual measurements.",
            "Custom-upload forecasts remain isolated from all Step 0–10 benchmark results.",
        ],
    }


def build_forecast_summary_json_bytes(
    parse_result: UploadParseResult,
    validation_result: ValidationResult,
    forecast_result: CustomForecastResult,
) -> bytes:
    """Serialize Forecast Summary dict to formatted UTF-8 JSON bytes."""
    summary = build_forecast_summary_dict(
        parse_result=parse_result,
        validation_result=validation_result,
        forecast_result=forecast_result,
    )
    return json.dumps(summary, indent=2).encode("utf-8")


def build_validation_report_json_bytes(report: ValidationReport) -> bytes:
    """Serialize structured Stage F2 ValidationReport to formatted UTF-8 JSON bytes."""
    return report.to_json().encode("utf-8")


def build_validation_report_csv_bytes(report: ValidationReport) -> bytes:
    """
    Serialize ValidationReport summary fields AND granular rule checks into one clean CSV table.
    """
    rows: List[Dict[str, str]] = [
        {"Section": "Summary", "Item": row["Field"], "Status": report.overall_status, "Detail": row["Value"]}
        for row in report.to_summary_rows()
    ]
    for chk in report.checks:
        rows.append(
            {
                "Section": "Validation Check",
                "Item": chk.check_name,
                "Status": chk.status,
                "Detail": chk.detail,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

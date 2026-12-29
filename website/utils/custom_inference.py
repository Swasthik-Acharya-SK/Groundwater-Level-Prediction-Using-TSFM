"""Stage F3 — Multi-frequency Chronos-2 Zero-Shot inference & strict causal held-out backtesting."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.chronos_worker import (
    CHRONOS_CHECKPOINT,
    QUANTILE_COLUMNS,
    execute_chronos_tasks,
    get_process_memory_mb,
    load_chronos_pipeline,
)
from utils.custom_validation import FREQUENCY_SPECS, ValidationResult

MODEL_DISPLAY_NAME: str = "Chronos-2 Zero-Shot"
MAX_CONTEXT_STEPS: int = 2048
_WEEKDAY_CODE: Tuple[str, ...] = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_SEASONAL_LAG_BY_FREQ: Dict[str, int] = {
    "Daily": 365,
    "Weekly": 52,
    "Monthly": 12,
}


@dataclass(frozen=True)
class InferenceEnvironmentInfo:
    """Discovered execution capability (never assumes in-process torch or local env exists)."""

    inprocess_available: bool
    isolated_worker_python: Optional[Path]
    worker_script: Path
    ready: bool
    execution_mode: str  # "in_process", "isolated_worker", or "unavailable"
    reason: str


@dataclass(frozen=True)
class BacktestMetrics:
    """Held-out evaluation metrics computed strictly on genuine observed post-origin targets."""

    available: bool
    evaluation_type: str  # "Single-Origin Causal Holdout" (never falsely labeled rolling-origin)
    origin_date: Optional[str]
    context_steps: int
    context_genuine_count: int
    horizon_steps: int
    matched_observed_count: int
    excluded_missing_count: int
    mae: Optional[float]
    rmse: Optional[float]
    mase: Optional[float]
    mase_scale_method: str
    wis: Optional[float]
    picp80_pct: Optional[float]
    quantile_crossing_count: int
    note: str


@dataclass
class CustomForecastResult:
    """Complete Stage F3 Chronos-2 Zero-Shot forecast and causal held-out backtest output."""

    ok: bool
    error: Optional[str]
    model_name: str
    checkpoint: str
    frequency: str
    horizon_steps: int
    horizon_unit: str
    unit: str
    convention: str
    interval_note: str
    future_origin_date: str
    future_context_steps: int
    future_context_genuine: int
    future_context_nans: int
    backtest_metrics: BacktestMetrics
    backtest_df: pd.DataFrame
    future_df: pd.DataFrame
    runtime_meta: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _inprocess_chronos_available() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("chronos") is not None
    )


def _find_isolated_chronos_python() -> Optional[Path]:
    """Locate optional local `.envs/chronos` interpreter if present alongside the project."""
    website_root = Path(__file__).resolve().parent.parent
    candidates = (
        website_root.parent.parent / ".envs" / "chronos" / "Scripts" / "python.exe",
        website_root.parent.parent / ".envs" / "chronos" / "bin" / "python",
        website_root.parent / ".envs" / "chronos" / "Scripts" / "python.exe",
        website_root.parent / ".envs" / "chronos" / "bin" / "python",
    )
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def detect_inference_environment() -> InferenceEnvironmentInfo:
    """Inspect whether Chronos-2 inference can run in-process or via `.envs/chronos` worker."""
    worker_script = Path(__file__).resolve().parent / "chronos_worker.py"
    inproc = _inprocess_chronos_available()
    worker_py = _find_isolated_chronos_python()

    if inproc:
        return InferenceEnvironmentInfo(
            inprocess_available=True,
            isolated_worker_python=worker_py,
            worker_script=worker_script,
            ready=True,
            execution_mode="in_process",
            reason="`torch` and `chronos` are installed in the active Python environment.",
        )
    if worker_py is not None and worker_script.exists():
        return InferenceEnvironmentInfo(
            inprocess_available=False,
            isolated_worker_python=worker_py,
            worker_script=worker_script,
            ready=True,
            execution_mode="isolated_worker",
            reason=f"Active environment lacks `torch`/`chronos`; using isolated local worker `{worker_py}`.",
        )
    return InferenceEnvironmentInfo(
        inprocess_available=False,
        isolated_worker_python=None,
        worker_script=worker_script,
        ready=False,
        execution_mode="unavailable",
        reason=(
            "`chronos-forecasting` and `torch` are not installed in the active environment and no local "
            "`.envs/chronos` interpreter was found. Simulated fallback predictions are disabled."
        ),
    )


def _get_cached_inprocess_pipeline(checkpoint_id: str, prefer_gpu: bool) -> Tuple[Any, Dict[str, Any]]:
    """
    Lazy cache wrapper: uses `@st.cache_resource` when running inside Streamlit so
    existing research pages never trigger model loading at startup.
    """
    try:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _st_load(ckpt: str, gpu: bool) -> Tuple[Any, Dict[str, Any]]:
            return load_chronos_pipeline(checkpoint_id=ckpt, prefer_gpu=gpu)

        return _st_load(checkpoint_id, prefer_gpu)
    except Exception:  # noqa: BLE001
        return load_chronos_pipeline(checkpoint_id=checkpoint_id, prefer_gpu=prefer_gpu)


def compute_grid_mase_denominator(
    aligned_context_df: pd.DataFrame,
    frequency: str,
) -> Tuple[Optional[float], str]:
    """
    Compute causal pre-origin MASE denominator on an aligned frequency grid using ONLY
    genuine observed pairs (`observed == True`, `interpolated == False`) at exact lag distance.
    """
    if aligned_context_df.empty or len(aligned_context_df) < 2:
        return None, "unavailable (< 2 pre-origin periods)"

    vals = aligned_context_df["value"].to_numpy(dtype=float)
    obs = aligned_context_df["observed"].to_numpy(dtype=bool) & (~aligned_context_df["interpolated"].to_numpy(dtype=bool))
    seasonal_lag = _SEASONAL_LAG_BY_FREQ.get(frequency, 1)

    if len(vals) > seasonal_lag:
        pair_ok = obs[seasonal_lag:] & obs[:-seasonal_lag]
        diffs = np.abs(vals[seasonal_lag:][pair_ok] - vals[:-seasonal_lag][pair_ok])
        if len(diffs) >= 5:
            scale = float(np.mean(diffs))
            if np.isfinite(scale) and scale > 1e-12:
                return scale, f"seasonal_lag_{seasonal_lag} (n={len(diffs)} genuine pairs)"

    # Fallback: lag-1 consecutive observed differences strictly inside pre-origin history
    valid_vals = vals[obs]
    if len(valid_vals) >= 2:
        diffs1 = np.abs(np.diff(valid_vals))
        scale1 = float(np.mean(diffs1))
        if np.isfinite(scale1) and scale1 > 1e-12:
            return scale1, f"lag_1_fallback (n={len(diffs1)} genuine diffs)"

    return None, "unavailable (zero variance or insufficient genuine pairs)"


def compute_wis_array(actual: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """
    Weighted Interval Score (Bracher et al., 2021) across K=3 intervals:
    80% [Q10, Q90], 60% [Q20, Q80], 40% [Q30, Q70] + 0.5 * |actual - Q50|,
    identical to `src/evaluation/zeroshot_comparison.py`.
    """
    y = np.asarray(actual, dtype=float)
    q10, q20, q30, q50, q70, q80, q90 = (
        q_mat[:, 0],
        q_mat[:, 1],
        q_mat[:, 2],
        q_mat[:, 4],
        q_mat[:, 6],
        q_mat[:, 7],
        q_mat[:, 8],
    )
    total = 0.5 * np.abs(y - q50)
    for alpha, low, high in ((0.20, q10, q90), (0.40, q20, q80), (0.60, q30, q70)):
        is_alpha = (
            (high - low)
            + (2.0 / alpha) * np.maximum(low - y, 0.0)
            + (2.0 / alpha) * np.maximum(y - high, 0.0)
        )
        total += (alpha / 2.0) * is_alpha
    return total / 3.5


def score_backtest_predictions(
    heldout_target_df: pd.DataFrame,
    q_matrix: np.ndarray,
    pre_origin_aligned_df: pd.DataFrame,
    frequency: str,
    origin_date_str: str,
    horizon_steps: int,
) -> Tuple[pd.DataFrame, BacktestMetrics]:
    """
    Align and score held-out predictions strictly against genuine (`observed == True`,
    `interpolated == False`) observations. Missing calendar periods are never scored.
    """
    if len(heldout_target_df) != q_matrix.shape[0]:
        raise ValueError(
            f"Held-out length mismatch: target rows={len(heldout_target_df)} vs predictions={q_matrix.shape[0]}."
        )

    bt = pd.DataFrame(
        {
            "Origin_Date": origin_date_str,
            "Step": np.arange(1, len(heldout_target_df) + 1, dtype=int),
            "Target_Date": pd.to_datetime(heldout_target_df["period_date"]).dt.strftime("%Y-%m-%d"),
            "Raw_Observed_Date": pd.to_datetime(heldout_target_df["raw_observation_date"]).dt.strftime("%Y-%m-%d").fillna(""),
            "Target_Is_Observed": heldout_target_df["observed"].to_numpy(dtype=bool) & (~heldout_target_df["interpolated"].to_numpy(dtype=bool)),
            "Actual": heldout_target_df["value"].to_numpy(dtype=float),
            "Prediction_Q50": q_matrix[:, 4],
        }
    )
    for col_idx, q_col in enumerate(QUANTILE_COLUMNS):
        bt[q_col] = q_matrix[:, col_idx]

    is_gen = bt["Target_Is_Observed"].to_numpy(dtype=bool) & np.isfinite(bt["Actual"].to_numpy(dtype=float))
    bt["Error"] = np.where(is_gen, bt["Prediction_Q50"] - bt["Actual"], np.nan)
    bt["Abs_Error"] = np.where(is_gen, np.abs(bt["Prediction_Q50"] - bt["Actual"]), np.nan)
    bt["Covered_80"] = np.where(
        is_gen,
        (bt["Actual"] >= bt["Q10"]) & (bt["Actual"] <= bt["Q90"]),
        np.nan,
    )
    bt["IW_80"] = bt["Q90"] - bt["Q10"]

    matched_n = int(is_gen.sum())
    excluded_n = int(len(bt) - matched_n)
    ctx_genuine = int(pre_origin_aligned_df["observed"].sum())
    crossing_count = int(np.sum(np.any(np.diff(q_matrix, axis=1) < -1e-6, axis=1)))

    if matched_n == 0:
        return bt, BacktestMetrics(
            available=False,
            evaluation_type="Single-Origin Causal Holdout",
            origin_date=origin_date_str,
            context_steps=len(pre_origin_aligned_df),
            context_genuine_count=ctx_genuine,
            horizon_steps=horizon_steps,
            matched_observed_count=0,
            excluded_missing_count=excluded_n,
            mae=None,
            rmse=None,
            mase=None,
            mase_scale_method="N/A",
            wis=None,
            picp80_pct=None,
            quantile_crossing_count=crossing_count,
            note="N/A: Zero genuine observations inside held-out horizon window.",
        )

    actual_gen = bt.loc[is_gen, "Actual"].to_numpy(dtype=float)
    pred_gen = bt.loc[is_gen, "Prediction_Q50"].to_numpy(dtype=float)
    q_gen = q_matrix[is_gen]

    mae = float(np.mean(np.abs(actual_gen - pred_gen)))
    rmse = float(np.sqrt(np.mean((actual_gen - pred_gen) ** 2)))
    wis = float(np.mean(compute_wis_array(actual_gen, q_gen)))
    picp80 = float(100.0 * np.mean((actual_gen >= q_gen[:, 0]) & (actual_gen <= q_gen[:, 8])))

    mase_denom, mase_method = compute_grid_mase_denominator(pre_origin_aligned_df, frequency=frequency)
    mase = float(mae / mase_denom) if (mase_denom is not None and mase_denom > 1e-12) else None

    bt.loc[is_gen, "WIS"] = compute_wis_array(actual_gen, q_gen)
    note = (
        f"Single-origin causal holdout scored strictly over {matched_n}/{horizon_steps} genuine observed targets "
        f"(excluded {excluded_n} missing gap period(s)); MASE scale = {mase_method}."
    )
    return bt, BacktestMetrics(
        available=True,
        evaluation_type="Single-Origin Causal Holdout",
        origin_date=origin_date_str,
        context_steps=len(pre_origin_aligned_df),
        context_genuine_count=ctx_genuine,
        horizon_steps=horizon_steps,
        matched_observed_count=matched_n,
        excluded_missing_count=excluded_n,
        mae=mae,
        rmse=rmse,
        mase=mase,
        mase_scale_method=mase_method,
        wis=wis,
        picp80_pct=picp80,
        quantile_crossing_count=crossing_count,
        note=note,
    )


def build_future_calendar_dates(
    last_period_date: pd.Timestamp,
    aligned_dates: pd.DatetimeIndex,
    frequency: str,
    horizon_steps: int,
) -> pd.DatetimeIndex:
    """Construct exact future calendar timestamps matching the validated series frequency."""
    last_ts = pd.Timestamp(last_period_date)
    if frequency == "Daily":
        return pd.date_range(last_ts + pd.Timedelta(days=1), periods=horizon_steps, freq="D")
    if frequency == "Weekly":
        dominant_wd = int(pd.Series(aligned_dates.dayofweek).value_counts().idxmax())
        freq_str = f"W-{_WEEKDAY_CODE[dominant_wd]}"
        next_period = last_ts.to_period(freq_str) + 1
        return pd.period_range(next_period, periods=horizon_steps, freq=freq_str).to_timestamp(how="end").normalize()
    if frequency == "Monthly":
        next_period = last_ts.to_period("M") + 1
        return pd.period_range(next_period, periods=horizon_steps, freq="M").to_timestamp(how="start").normalize()
    raise ValueError(f"Unsupported frequency `{frequency}`.")


def _run_tasks_via_subprocess(
    worker_py: Path,
    worker_script: Path,
    tasks: List[Dict[str, Any]],
    prefer_gpu: bool,
    timeout_seconds: int = 180,
) -> Tuple[bool, Optional[str], Dict[str, Any], List[Dict[str, Any]]]:
    """Execute Chronos-2 tasks cleanly in `.envs/chronos` without polluting website memory."""
    with tempfile.TemporaryDirectory(prefix="gw_chronos_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_file = tmp / "tasks_in.json"
        out_file = tmp / "tasks_out.json"
        payload = {
            "checkpoint": CHRONOS_CHECKPOINT,
            "prefer_gpu": prefer_gpu,
            "tasks": tasks,
        }
        in_file.write_text(json.dumps(payload), encoding="utf-8")

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(worker_py), str(worker_script), "--input-json", str(in_file), "--output-json", str(out_file)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"Isolated Chronos worker timed out after {timeout_seconds}s.", {}, []
        except Exception as exc:  # noqa: BLE001
            return False, f"Failed to invoke isolated Chronos worker `{worker_py}`: {exc}", {}, []

        wall_s = round(time.perf_counter() - t0, 3)
        if not out_file.exists():
            stderr_tail = (proc.stderr or "").strip()[-400:]
            return (
                False,
                f"Chronos worker exited ({proc.returncode}) without output JSON. {stderr_tail}",
                {"subprocess_wall_seconds": wall_s},
                [],
            )

        res_payload = json.loads(out_file.read_text(encoding="utf-8"))
        meta = res_payload.get("runtime_meta", {})
        meta["subprocess_wall_seconds"] = wall_s
        meta["execution_mode"] = f"isolated_worker ({worker_py.parent.parent.name})"
        return (
            bool(res_payload.get("ok")),
            res_payload.get("error"),
            meta,
            list(res_payload.get("results", [])),
        )


def run_custom_chronos_forecast(
    validation_result: ValidationResult,
    horizon_steps: int,
    prefer_gpu: bool = True,
    env_override: Optional[InferenceEnvironmentInfo] = None,
) -> CustomForecastResult:
    """
    Execute genuine Chronos-2 Zero-Shot future forecasting + causal single-origin
    held-out backtest on a Stage F2-validated dataset. Never fabricates predictions.
    """
    rep = validation_result.report
    aligned_df = validation_result.aligned_df
    freq = rep.confirmed_frequency or ""
    spec = FREQUENCY_SPECS.get(freq)

    empty_bt = BacktestMetrics(
        available=False,
        evaluation_type="Single-Origin Causal Holdout",
        origin_date=None,
        context_steps=0,
        context_genuine_count=0,
        horizon_steps=int(horizon_steps),
        matched_observed_count=0,
        excluded_missing_count=0,
        mae=None,
        rmse=None,
        mase=None,
        mase_scale_method="N/A",
        wis=None,
        picp80_pct=None,
        quantile_crossing_count=0,
        note="Backtest did not run.",
    )

    if not validation_result.is_valid or aligned_df.empty or spec is None:
        return CustomForecastResult(
            ok=False,
            error="Dataset did not pass Stage F2 validation; inference blocked.",
            model_name=MODEL_DISPLAY_NAME,
            checkpoint=CHRONOS_CHECKPOINT,
            frequency=freq or "Unknown",
            horizon_steps=int(horizon_steps),
            horizon_unit=spec.step_unit if spec else "step",
            unit=rep.unit,
            convention=rep.convention,
            interval_note="Unavailable",
            future_origin_date="",
            future_context_steps=0,
            future_context_genuine=0,
            future_context_nans=0,
            backtest_metrics=empty_bt,
            backtest_df=pd.DataFrame(),
            future_df=pd.DataFrame(),
        )

    if int(horizon_steps) not in spec.allowed_horizons:
        return CustomForecastResult(
            ok=False,
            error=(
                f"Horizon +{horizon_steps} {spec.step_unit_plural} is outside allowed `{freq}` horizons "
                f"{list(spec.allowed_horizons)}."
            ),
            model_name=MODEL_DISPLAY_NAME,
            checkpoint=CHRONOS_CHECKPOINT,
            frequency=freq,
            horizon_steps=int(horizon_steps),
            horizon_unit=spec.step_unit,
            unit=rep.unit,
            convention=rep.convention,
            interval_note="Unavailable",
            future_origin_date="",
            future_context_steps=0,
            future_context_genuine=0,
            future_context_nans=0,
            backtest_metrics=empty_bt,
            backtest_df=pd.DataFrame(),
            future_df=pd.DataFrame(),
        )

    env_info = env_override if env_override is not None else detect_inference_environment()
    if not env_info.ready:
        return CustomForecastResult(
            ok=False,
            error=env_info.reason,
            model_name=MODEL_DISPLAY_NAME,
            checkpoint=CHRONOS_CHECKPOINT,
            frequency=freq,
            horizon_steps=int(horizon_steps),
            horizon_unit=spec.step_unit,
            unit=rep.unit,
            convention=rep.convention,
            interval_note="Unavailable",
            future_origin_date="",
            future_context_steps=0,
            future_context_genuine=0,
            future_context_nans=0,
            backtest_metrics=empty_bt,
            backtest_df=pd.DataFrame(),
            future_df=pd.DataFrame(),
            runtime_meta={"execution_mode": env_info.execution_mode},
        )

    # 1. Construct strictly causal Future Forecast context (last <= 2048 steps)
    future_ctx_df = aligned_df.iloc[-MAX_CONTEXT_STEPS:].reset_index(drop=True)
    future_origin_ts = pd.Timestamp(aligned_df["period_date"].iloc[-1])
    future_origin_str = future_origin_ts.strftime("%Y-%m-%d")

    tasks: List[Dict[str, Any]] = [
        {
            "task_id": "future",
            "context_values": [None if pd.isna(v) else float(v) for v in future_ctx_df["value"].tolist()],
            "prediction_length": int(horizon_steps),
        }
    ]

    # 2. Construct Causal Held-Out Backtest if suitability allows (strictly pre-origin context!)
    run_backtest = rep.backtest_suitability in {"SUFFICIENT", "LIMITED"} and (len(aligned_df) > int(horizon_steps))
    bt_ctx_df = pd.DataFrame()
    bt_target_df = pd.DataFrame()
    bt_origin_str = ""

    if run_backtest:
        split_idx = len(aligned_df) - int(horizon_steps)
        bt_ctx_df = aligned_df.iloc[:split_idx].iloc[-MAX_CONTEXT_STEPS:].reset_index(drop=True)
        bt_target_df = aligned_df.iloc[split_idx:].reset_index(drop=True)
        bt_origin_str = pd.Timestamp(bt_ctx_df["period_date"].iloc[-1]).strftime("%Y-%m-%d")

        # Hard leakage guard assertion: zero overlap & strictly earlier context dates
        assert set(bt_ctx_df["period_date"]).isdisjoint(set(bt_target_df["period_date"])), (
            "Causal violation: backtest context overlaps held-out target dates."
        )
        assert pd.Timestamp(bt_ctx_df["period_date"].max()) < pd.Timestamp(bt_target_df["period_date"].min()), (
            "Causal violation: pre-origin context must precede held-out targets."
        )

        tasks.append(
            {
                "task_id": "backtest",
                "context_values": [None if pd.isna(v) else float(v) for v in bt_ctx_df["value"].tolist()],
                "prediction_length": int(horizon_steps),
            }
        )

    # 3. Execute genuine Chronos-2 inference
    warnings: List[str] = []
    if len(aligned_df) > MAX_CONTEXT_STEPS:
        warnings.append(
            f"Series length ({len(aligned_df):,} periods) exceeds Chronos-2 context window ({MAX_CONTEXT_STEPS}); "
            f"using most recent {MAX_CONTEXT_STEPS} causal periods."
        )

    if env_info.inprocess_available:
        t0 = time.perf_counter()
        try:
            pipeline, runtime_meta = _get_cached_inprocess_pipeline(CHRONOS_CHECKPOINT, prefer_gpu)
            task_outputs = execute_chronos_tasks(pipeline=pipeline, tasks=tasks)
            runtime_meta = {
                **runtime_meta,
                "execution_mode": "in_process",
                "total_wall_seconds": round(time.perf_counter() - t0, 3),
                "memory_after_inference_mb": get_process_memory_mb(),
            }
            ok, err_msg = True, None
        except Exception as exc:  # noqa: BLE001
            ok, err_msg, runtime_meta, task_outputs = False, f"{type(exc).__name__}: {exc}", {"execution_mode": "in_process"}, []
    else:
        ok, err_msg, runtime_meta, task_outputs = _run_tasks_via_subprocess(
            worker_py=env_info.isolated_worker_python,  # type: ignore[arg-type]
            worker_script=env_info.worker_script,
            tasks=tasks,
            prefer_gpu=prefer_gpu,
        )

    if not ok or not task_outputs:
        return CustomForecastResult(
            ok=False,
            error=err_msg or "Chronos-2 inference failed without output.",
            model_name=MODEL_DISPLAY_NAME,
            checkpoint=CHRONOS_CHECKPOINT,
            frequency=freq,
            horizon_steps=int(horizon_steps),
            horizon_unit=spec.step_unit,
            unit=rep.unit,
            convention=rep.convention,
            interval_note="Unavailable",
            future_origin_date=future_origin_str,
            future_context_steps=len(future_ctx_df),
            future_context_genuine=int(future_ctx_df["observed"].sum()),
            future_context_nans=int((~future_ctx_df["observed"]).sum()),
            backtest_metrics=empty_bt,
            backtest_df=pd.DataFrame(),
            future_df=pd.DataFrame(),
            runtime_meta=runtime_meta,
            warnings=warnings,
        )

    by_id = {item["task_id"]: item for item in task_outputs}
    fut_out = by_id["future"]
    fut_q = np.asarray(fut_out["q_matrix"], dtype=float)
    fut_dates = build_future_calendar_dates(
        last_period_date=future_origin_ts,
        aligned_dates=pd.DatetimeIndex(aligned_df["period_date"]),
        frequency=freq,
        horizon_steps=int(horizon_steps),
    )

    future_df = pd.DataFrame(
        {
            "Origin_Date": future_origin_str,
            "Step": np.arange(1, int(horizon_steps) + 1, dtype=int),
            "Forecast_Date": fut_dates.strftime("%Y-%m-%d"),
            "Frequency": freq,
            "Unit": rep.unit,
            "Convention": rep.convention,
            "Model": MODEL_DISPLAY_NAME,
            "Prediction_Q50": fut_q[:, 4],
        }
    )
    for col_idx, q_col in enumerate(QUANTILE_COLUMNS):
        future_df[q_col] = fut_q[:, col_idx]
    future_df["IW_80"] = future_df["Q90"] - future_df["Q10"]
    future_df["Interval_Source"] = "Native Raw Chronos-2 Quantiles (Uncalibrated)"

    if fut_out.get("quantile_crossing_steps", 0) > 0:
        warnings.append(
            f"Raw native quantiles exhibited non-monotonic crossing at {fut_out['quantile_crossing_steps']} "
            f"future step(s); raw outputs are preserved without artificial post-hoc modification."
        )

    # 4. Score Held-Out Backtest cleanly if executed
    if run_backtest and "backtest" in by_id:
        bt_out = by_id["backtest"]
        bt_q = np.asarray(bt_out["q_matrix"], dtype=float)
        backtest_df, bt_metrics = score_backtest_predictions(
            heldout_target_df=bt_target_df,
            q_matrix=bt_q,
            pre_origin_aligned_df=bt_ctx_df,
            frequency=freq,
            origin_date_str=bt_origin_str,
            horizon_steps=int(horizon_steps),
        )
        if bt_metrics.quantile_crossing_count > 0:
            warnings.append(
                f"Held-out backtest quantiles crossed at {bt_metrics.quantile_crossing_count} step(s)."
            )
    else:
        backtest_df = pd.DataFrame()
        bt_metrics = BacktestMetrics(
            available=False,
            evaluation_type="Single-Origin Causal Holdout",
            origin_date=None,
            context_steps=0,
            context_genuine_count=0,
            horizon_steps=int(horizon_steps),
            matched_observed_count=0,
            excluded_missing_count=0,
            mae=None,
            rmse=None,
            mase=None,
            mase_scale_method="N/A",
            wis=None,
            picp80_pct=None,
            quantile_crossing_count=0,
            note=f"N/A: {rep.backtest_note}",
        )

    runtime_meta["future_inference_seconds"] = fut_out.get("inference_seconds")
    runtime_meta["backtest_inference_seconds"] = by_id["backtest"].get("inference_seconds") if "backtest" in by_id else None

    return CustomForecastResult(
        ok=True,
        error=None,
        model_name=MODEL_DISPLAY_NAME,
        checkpoint=CHRONOS_CHECKPOINT,
        frequency=freq,
        horizon_steps=int(horizon_steps),
        horizon_unit=spec.step_unit,
        unit=rep.unit,
        convention=rep.convention,
        interval_note=(
            "Native raw Chronos-2 quantiles (Q10–Q90, uncalibrated; CQR is benchmark-specific and not applied to custom uploads)."
        ),
        future_origin_date=future_origin_str,
        future_context_steps=len(future_ctx_df),
        future_context_genuine=int(future_ctx_df["observed"].sum()),
        future_context_nans=int((~future_ctx_df["observed"]).sum()),
        backtest_metrics=bt_metrics,
        backtest_df=backtest_df,
        future_df=future_df,
        runtime_meta=runtime_meta,
        warnings=warnings,
    )

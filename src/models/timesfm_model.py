"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: timesfm_model.py

METHODOLOGY STEP:
Step 6B — Zero-Shot Forecasting: Model 1 (Google TimesFM 2.5, 200M)

PURPOSE:
Implements zero-shot groundwater level forecasting using Google's TimesFM 2.5
200M PyTorch checkpoint (`google/timesfm-2.5-200m-pytorch`, `timesfm[torch]==2.0.2`)
on the verified Step 4 rolling-origin schedule (`222` Test origins + pre-test
`Conformal_Calibration` origins) at exact lead times `[7, 30, 90, 180, 365]` d.

WHY THIS FILE IS REQUIRED:
Phase 1 identified that TimesFM 2.5's discrete head suffered prediction-interval
collapse at 180–365 day horizons, and evaluated forecasts cumulatively over days
`1..H` on 235 uncleaned origins. This module implements a modular, leak-free,
continuous-quantile zero-shot pipeline (`use_continuous_quantile_head=True`,
`Q10..Q90`, `Q50` point forecast) aligned identically with Step 5 baselines and
subsequent Step 6 TSFMs.

INPUTS:
- Preprocessed daily-grid data (`data/processed/{well}_*_processed.csv`)
- Verified Step 4 schedule (`results/tables/step04_origin_schedule.csv`)
- Shared evaluator (`src.evaluation.tsfm_evaluation`)

PROCESS:
1. Inspect Python, PyTorch, CUDA, GPU VRAM, and `timesfm` package availability.
2. Load `google/timesfm-2.5-200m-pytorch` and compile `ForecastConfig` with
   `max_context=2048`, `max_horizon=512`, `use_continuous_quantile_head=True`,
   and `fix_quantile_crossing=True`.
3. Generate 365-step zero-shot forecasts in causal batches (`Date <= origin`),
   with CUDA OOM batch-size backoff and explicit CPU fallback logging.
4. Slice exact horizons `[7, 30, 90, 180, 365]` using `Q50` for point accuracy
   and `Q10..Q90` for uncertainty evaluation and Step 9 conformal preparation.
5. Run all Step 6 metrics, Step 5 comparisons, automated validation checks, and
   save CSV tables + 300-DPI graphs.

EXPECTED OUTPUTS:
- `results/tables/step06_timesfm_predictions.csv`
- `results/predictions/step06_timesfm_conformal_predictions.csv`
- `results/tables/step06_timesfm_metrics.csv`
- `results/tables/step06_timesfm_summary.csv`
- `results/tables/step06_timesfm_validation_checks.csv`
- `results/tables/step06_timesfm_execution_log.csv`
- `results/graphs/step06_timesfm_*.png` (+ `presentation/figures/`)

EXECUTION ENVIRONMENT:
Primary: Google Colab GPU (`timesfm[torch]==2.0.2`).
Secondary: Local Python with `torch` + `timesfm` installed (or injected mock
predictor in `.venv` for contract testing only).

HOW TO RUN:
python -m src.models.timesfm_model
(or run `notebooks/06_TimesFM_ZeroShot.ipynb` on Google Colab GPU)

IMPORTANT NOTES:
- Zero-shot only: no weights are fine-tuned or updated on groundwater data.
- `Prediction` uses `Q50` (median of continuous quantile head), while
  `Point_Forecast_Raw` preserves TimesFM's raw point output for auditing.
- Never silently claims GPU execution if PyTorch runs on CPU.

============================================================
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG
from src.evaluation.tsfm_evaluation import (
    OriginTask,
    evaluate_and_save_tsfm_outputs,
    extract_exact_lead_rows,
    generate_tsfm_visualizations,
    load_tsfm_origin_tasks,
)

TIMESFM_CHECKPOINT = "google/timesfm-2.5-200m-pytorch"
TIMESFM_MODEL_NAME = "TimesFM 2.5 (200M)"
TIMESFM_MODEL_TAG = "timesfm"


# ============================================================
# 1. RUNTIME, PACKAGE & GPU ENVIRONMENT INSPECTION
# ============================================================

def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def detect_timesfm_runtime() -> Dict[str, Any]:
    """
    Inspect Python, PyTorch, CUDA, VRAM, and `timesfm` availability cleanly
    without assuming GPU or `timesfm` installation.
    """
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": _safe_pkg_version("torch"),
        "package_name": "timesfm",
        "package_version": _safe_pkg_version("timesfm"),
        "huggingface_hub_version": _safe_pkg_version("huggingface_hub"),
        "cuda_available": False,
        "device": "unavailable",
        "gpu_name": "N/A",
        "vram_total_mb": np.nan,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda_ok
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["device"] = "cuda:0"
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
            info["vram_total_mb"] = round(float(props.total_memory) / (1024.0 ** 2), 1)
        else:
            info["device"] = "cpu"
    except ImportError:
        info["device"] = "torch_not_installed"

    return info


# ============================================================
# 2. MODEL INITIALIZATION & COMPILATION
# ============================================================

def load_timesfm_model(
    checkpoint_id: str = TIMESFM_CHECKPOINT,
    max_context: int = 2048,
    max_horizon: int = 512,
    use_continuous_quantile_head: bool = True,
    per_core_batch_size: int = 1,
    normalize_inputs: bool = True,
    force_flip_invariance: bool = True,
    infer_is_positive: bool = True,
    fix_quantile_crossing: bool = True,
    torch_compile: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load pretrained `TimesFM_2p5_200M_torch` and compile `ForecastConfig`.
    Verifies actual placement device (`cuda` vs `cpu`) directly from parameters.
    """
    try:
        import torch
        import timesfm
    except ImportError as exc:
        raise ImportError(
            f"TimesFM dependencies missing in active Python ({sys.executable}). "
            "In VS Code, switch the notebook kernel to `.envs/timesfm/Scripts/python.exe` "
            "(Python 3.11.9 + CUDA torch==2.11.0+cu128 + timesfm==2.0.2), "
            "or in Google Colab GPU run: !pip install -q \"timesfm[torch]==2.0.2\""
        ) from exc

    runtime = detect_timesfm_runtime()
    if runtime["cuda_available"]:
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    if torch_compile:
        import inspect
        sig = inspect.signature(timesfm.TimesFM_2p5_200M_torch.__init__)
        if "torch_compile" in sig.parameters:
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                checkpoint_id,
                torch_compile=True,
            )
        else:
            model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint_id)
    else:
        # Match verified Phase-1 signature cleanly across PyPI timesfm==2.0.2 builds
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint_id)
    forecast_cfg = timesfm.ForecastConfig(
        max_context=max_context,
        max_horizon=max_horizon,
        normalize_inputs=normalize_inputs,
        per_core_batch_size=per_core_batch_size,
        use_continuous_quantile_head=use_continuous_quantile_head,
        force_flip_invariance=force_flip_invariance,
        infer_is_positive=infer_is_positive,
        fix_quantile_crossing=fix_quantile_crossing,
    )
    model.compile(forecast_cfg)

    # Confirm actual model weight placement instead of assuming GPU
    actual_device = runtime["device"]
    underlying = getattr(model, "model", None)
    if underlying is not None and hasattr(underlying, "parameters"):
        try:
            first_param = next(underlying.parameters())
            actual_device = str(first_param.device)
        except StopIteration:
            pass

    runtime["device"] = actual_device
    runtime["checkpoint"] = checkpoint_id
    runtime["model_config"] = {
        "max_context": max_context,
        "max_horizon": max_horizon,
        "use_continuous_quantile_head": use_continuous_quantile_head,
        "per_core_batch_size": per_core_batch_size,
        "normalize_inputs": normalize_inputs,
        "force_flip_invariance": force_flip_invariance,
        "infer_is_positive": infer_is_positive,
        "fix_quantile_crossing": fix_quantile_crossing,
        "torch_compile": torch_compile,
    }
    return model, runtime


# ============================================================
# 3. BATCHED ZERO-SHOT INFERENCE WITH OOM GUARD
# ============================================================

def _predict_batch_with_fallback(
    model: Any,
    batch_inputs: List[np.ndarray],
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run `model.forecast(horizon=horizon, inputs=batch_inputs)`.
    On CUDA OutOfMemoryError, falls back cleanly to single-item inference.
    """
    try:
        pt, qf = model.forecast(horizon=horizon, inputs=batch_inputs)
        return np.asarray(pt, dtype=float), np.asarray(qf, dtype=float)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and len(batch_inputs) > 1:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            pts, qfs = [], []
            for single in batch_inputs:
                p1, q1 = model.forecast(horizon=horizon, inputs=[single])
                pts.append(np.asarray(p1, dtype=float)[0])
                qfs.append(np.asarray(q1, dtype=float)[0])
            return np.stack(pts, axis=0), np.stack(qfs, axis=0)
        raise


def forecast_tasks_timesfm(
    model: Any,
    tasks: Sequence[OriginTask],
    checkpoint_id: str,
    device_str: str,
    horizon: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    batch_size: int = 8,
    use_q50_as_point: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """
    Generate TimesFM 2.5 forecasts across `tasks`, logging every failure explicitly
    without silently discarding origins.
    """
    pred_rows: List[dict] = []
    failed_rows: List[dict] = []

    if not tasks:
        return pred_rows, failed_rows

    # Group progress cleanly by well while preserving order
    for well in DATA_CONFIG.wells:
        well_tasks = [t for t in tasks if t.well == well]
        if not well_tasks:
            continue

        print(f"    -> Forecasting {well}: {len(well_tasks)} origin(s) across splits...")
        for start in range(0, len(well_tasks), batch_size):
            batch_tasks = well_tasks[start : start + batch_size]
            batch_inputs = [np.asarray(t.context_values, dtype=np.float32) for t in batch_tasks]

            try:
                pt_batch, qf_batch = _predict_batch_with_fallback(model, batch_inputs, horizon=horizon)
                for idx, task in enumerate(batch_tasks):
                    pt_vec = pt_batch[idx, :horizon]
                    qf_raw = qf_batch[idx, :horizon, :]
                    # TimesFM continuous quantile head returns shape (horizon, 10): [mean, Q10..Q90]
                    if qf_raw.ndim == 2 and qf_raw.shape[1] == 10:
                        q10_to_90 = qf_raw[:, 1:10]
                    elif qf_raw.ndim == 2 and qf_raw.shape[1] == 9:
                        q10_to_90 = qf_raw
                    else:
                        raise ValueError(f"Unexpected TimesFM quantile shape: {qf_raw.shape}")

                    pred_rows.extend(
                        extract_exact_lead_rows(
                            task=task,
                            point_trajectory=pt_vec,
                            quantile_trajectory=q10_to_90,
                            model_name=TIMESFM_MODEL_NAME,
                            checkpoint_id=checkpoint_id,
                            device_str=device_str,
                            use_q50_as_point=use_q50_as_point,
                        )
                    )
            except Exception as exc:
                for task in batch_tasks:
                    failed_rows.append(
                        {
                            "Well": task.well,
                            "Evaluation_Split": task.evaluation_split,
                            "Origin_Date": task.origin_date.date(),
                            "Error": f"{type(exc).__name__}: {exc}",
                        }
                    )

    return pred_rows, failed_rows


# ============================================================
# 4. END-TO-END STEP 6B ORCHESTRATION
# ============================================================

def run_timesfm_zero_shot(
    model: Optional[Any] = None,
    runtime_meta: Optional[Dict[str, Any]] = None,
    batch_size: int = 8,
    use_continuous_quantile_head: bool = True,
    evaluation_splits: Sequence[str] = ("Test", "Conformal_Calibration"),
    save_outputs: bool = True,
    generate_plots: bool = True,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """Execute full Step 6B TimesFM 2.5 zero-shot pipeline and save verified outputs."""
    print("[1/5] Loading verified Step 4 origin tasks & training MASE denominators...")
    tasks, excluded_targets_df, mase_denoms = load_tsfm_origin_tasks(
        wells=DATA_CONFIG.wells,
        evaluation_splits=evaluation_splits,
        max_context_days=2048,
    )
    test_origins_count = sum(1 for t in tasks if t.evaluation_split == "Test")
    cal_origins_count = sum(1 for t in tasks if t.evaluation_split == "Conformal_Calibration")
    print(f"      Loaded {test_origins_count} Test origins and {cal_origins_count} Conformal_Calibration origins.")

    print("[2/5] Initializing Google TimesFM 2.5 (200M) pretrained checkpoint...")
    if model is None:
        model, runtime_meta = load_timesfm_model(
            checkpoint_id=TIMESFM_CHECKPOINT,
            max_context=2048,
            max_horizon=512,
            use_continuous_quantile_head=use_continuous_quantile_head,
            per_core_batch_size=1,
        )
    elif runtime_meta is None:
        runtime_meta = {
            "checkpoint": TIMESFM_CHECKPOINT,
            "device": "custom_injected_model",
            "gpu_name": "N/A",
            "vram_total_mb": np.nan,
            "python_version": platform.python_version(),
            "torch_version": _safe_pkg_version("torch"),
            "package_name": "timesfm",
            "package_version": _safe_pkg_version("timesfm"),
            "model_config": {"use_continuous_quantile_head": use_continuous_quantile_head},
        }
    print(f"      Checkpoint={runtime_meta.get('checkpoint')} | Device={runtime_meta.get('device')}")

    print("[3/5] Running zero-shot rolling-origin inference across all 5 wells...")
    try:
        import torch
        if torch.cuda.is_available() and "cuda" in str(runtime_meta.get("device", "")).lower():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass
    t0 = time.perf_counter()
    pred_rows, failed_rows = forecast_tasks_timesfm(
        model=model,
        tasks=tasks,
        checkpoint_id=str(runtime_meta.get("checkpoint", TIMESFM_CHECKPOINT)),
        device_str=str(runtime_meta.get("device", "unknown")),
        horizon=EXPERIMENT_CONFIG.max_forecast_horizon_days,
        batch_size=batch_size,
        use_q50_as_point=True,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    vram_peak_mb = np.nan
    try:
        import torch
        if torch.cuda.is_available() and "cuda" in str(runtime_meta.get("device", "")).lower():
            vram_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 1)
    except ImportError:
        pass

    runtime_meta["inference_seconds"] = elapsed_sec
    runtime_meta["vram_peak_allocated_mb"] = vram_peak_mb
    runtime_meta["test_origins_attempted"] = test_origins_count

    all_preds_df = pd.DataFrame(pred_rows)
    failed_df = pd.DataFrame(failed_rows)
    test_preds_df = (
        all_preds_df[all_preds_df["Evaluation_Split"] == "Test"].copy().reset_index(drop=True)
        if not all_preds_df.empty
        else pd.DataFrame()
    )
    conformal_preds_df = (
        all_preds_df[all_preds_df["Evaluation_Split"] == "Conformal_Calibration"]
        .copy()
        .reset_index(drop=True)
        if not all_preds_df.empty
        else pd.DataFrame()
    )
    print(f"      Finished inference in {elapsed_sec:.2f}s | Test rows={len(test_preds_df)}, Conformal rows={len(conformal_preds_df)}, Failed={len(failed_df)}")

    print("[4/5] Computing metrics, Step 5 baseline comparisons & running validation suite...")
    eval_outputs = evaluate_and_save_tsfm_outputs(
        test_preds_df=test_preds_df,
        conformal_preds_df=conformal_preds_df,
        failed_origins_df=failed_df,
        mase_denominators=mase_denoms,
        model_name=TIMESFM_MODEL_NAME,
        model_tag=TIMESFM_MODEL_TAG,
        runtime_meta=runtime_meta,
        save_outputs=save_outputs,
    )
    eval_outputs["excluded_target_slots"] = excluded_targets_df

    plots: Dict[str, List[Path]] = {}
    if generate_plots:
        print("[5/5] Generating 300-DPI diagnostic & baseline comparison figures...")
        plots = generate_tsfm_visualizations(
            eval_outputs=eval_outputs,
            model_name=TIMESFM_MODEL_NAME,
            model_tag=TIMESFM_MODEL_TAG,
            save_outputs=save_outputs,
            show_plots=show_plots,
        )
    else:
        print("[5/5] Plot generation skipped (generate_plots=False).")

    eval_outputs["plots"] = plots
    return eval_outputs


if __name__ == "__main__":
    rt = detect_timesfm_runtime()
    print("=" * 68)
    print("TIMESFM 2.5 RUNTIME CHECK")
    print("=" * 68)
    for k, v in rt.items():
        print(f"  {k:24s}: {v}")
    if rt["package_version"] == "NOT_INSTALLED":
        print("\n[INFO] `timesfm` is not installed in this local environment.")
        print("       Run `notebooks/06_TimesFM_ZeroShot.ipynb` on Google Colab GPU")
        print("       or install `timesfm[torch]==2.0.2` before full execution.")
        sys.exit(0)

    out = run_timesfm_zero_shot(save_outputs=True, generate_plots=True, show_plots=False)
    print("\nValidation summary:")
    print(out["validation_checks"][["Check_Name", "Status", "Detail"]].to_string(index=False))
    print("\nOverall Metrics:")
    print(out["metrics_overall"].round(4).to_string(index=False))

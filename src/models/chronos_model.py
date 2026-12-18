"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: chronos_model.py

METHODOLOGY STEP:
Step 6C — Zero-Shot Forecasting: Model 2 (Amazon Chronos-2)

PURPOSE:
Implements zero-shot groundwater level forecasting using Amazon's pretrained
Chronos-2 model (`amazon/chronos-2`, `chronos-forecasting`, `Chronos2Pipeline`)
on the verified Step 4 rolling-origin schedule (`222` Test origins + `123`
pre-test `Conformal_Calibration` origins) at exact lead times `[7, 30, 90, 180, 365]` d.

WHY THIS FILE IS REQUIRED:
Evaluates a second distinct Time Series Foundation Model architecture
(Chronos-2 with native non-autoregressive long-horizon quantile prediction)
under identical causal daily-grid histories, exact observed target matching, and
leak-free conformal preparation as Step 5 Baselines and Step 6B TimesFM 2.5.

INPUTS:
- Preprocessed daily-grid data (`data/processed/{well}_*_processed.csv`)
- Verified Step 4 schedule (`results/tables/step04_origin_schedule.csv`)
- Shared evaluator (`src.evaluation.tsfm_evaluation`)

PROCESS:
1. Verify Python, PyTorch, CUDA, GPU VRAM, and `chronos-forecasting` versions.
2. Load `amazon/chronos-2` via `Chronos2Pipeline.from_pretrained` strictly on
   CUDA GPU unless `allow_cpu=True` is explicitly requested (no silent CPU fallback).
3. Batch equal-length contexts into `(B, 1, T)` 3D tensors (preserving interior
   `NaN`s in `USA` so Chronos-2 masks missing gaps natively), run
   `predict_quantiles(prediction_length=365, quantile_levels=Q10..Q90)` with
   CUDA OOM batch-halving recovery down to `batch_size=1`.
4. Extract raw `Q10..Q90` (unmodified) and `Q50` median point forecasts at exact
   horizons `[7, 30, 90, 180, 365]` d.
5. Score via `tsfm_evaluation`, compare against Step 5 Baselines (and TimesFM 2.5
   when `step06_timesfm_metrics.csv` exists on disk), validate 10 checks, and
   export CSVs + 300-DPI graphs.

EXPECTED OUTPUTS:
- `results/tables/step06_chronos_predictions.csv`
- `results/predictions/step06_chronos_conformal_predictions.csv`
- `results/tables/step06_chronos_metrics.csv`
- `results/tables/step06_chronos_summary.csv`
- `results/tables/step06_chronos_validation_checks.csv`
- `results/tables/step06_chronos_execution_log.csv`
- `results/logs/step06_chronos_failed_origins.csv` (only if failures occur)
- `results/graphs/step06_chronos_*.png` (+ `presentation/figures/`)

EXECUTION ENVIRONMENT:
Primary: Google Colab GPU (`chronos-forecasting>=2.0`, `accelerate`).
Secondary: Local Python with `chronos-forecasting` (or injected mock pipeline in
`.venv` for contract testing only). Runs in `numpy 2.x` Colab env, separate
from Moirai (`uni2ts` / `numpy 1.26`).

HOW TO RUN:
python -m src.models.chronos_model
(or run `notebooks/07_Chronos_ZeroShot.ipynb` on Google Colab GPU)

IMPORTANT NOTES:
- Zero-shot only: no weights are fine-tuned or updated on groundwater data.
- Never fills `5..30`-day internal `NaN` gaps in `USA` contexts with zeros;
  Chronos-2 masks `NaN` tokens natively during patching/normalization.
- Preserves raw `Q10..Q90` without post-hoc quantile sorting so native quantile
  crossing is honestly diagnosed before Step 9 conformal calibration.

============================================================
"""

from __future__ import annotations

import importlib.metadata
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, PATHS
from src.evaluation.tsfm_evaluation import (
    QUANTILE_LEVELS,
    OriginTask,
    evaluate_and_save_tsfm_outputs,
    extract_exact_lead_rows,
    generate_tsfm_visualizations,
    load_tsfm_origin_tasks,
)

CHRONOS_CHECKPOINT = "amazon/chronos-2"
CHRONOS_MODEL_NAME = "Chronos-2"
CHRONOS_MODEL_TAG = "chronos"


# ============================================================
# 1. RUNTIME, PACKAGE & GPU ENVIRONMENT INSPECTION
# ============================================================

def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def detect_chronos_runtime() -> Dict[str, Any]:
    """Inspect Python, PyTorch, CUDA, VRAM, and `chronos-forecasting` availability."""
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": _safe_pkg_version("torch"),
        "package_name": "chronos-forecasting",
        "package_version": _safe_pkg_version("chronos-forecasting"),
        "transformers_version": _safe_pkg_version("transformers"),
        "accelerate_version": _safe_pkg_version("accelerate"),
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
# 2. CHRONOS-2 PIPELINE INITIALIZATION (NO SILENT CPU FALLBACK)
# ============================================================

def load_chronos_model(
    checkpoint_id: str = CHRONOS_CHECKPOINT,
    allow_cpu: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load `Chronos2Pipeline.from_pretrained(checkpoint_id, device_map=...)`.
    Refuses silent CPU fallback unless `allow_cpu=True` is explicitly set.
    """
    try:
        import torch
        from chronos import Chronos2Pipeline
    except ImportError as exc:
        local_chronos_py = _PROJECT_ROOT / ".envs" / "chronos" / "Scripts" / "python.exe"
        local_hint = (
            f" Local Chronos-2 env detected at `{local_chronos_py}` "
            f"(VS Code kernel: `Python 3.11 (GW Chronos-2 GPU)`)."
            if local_chronos_py.exists()
            else ""
        )
        raise ImportError(
            f"Chronos-2 dependencies (`{exc.name}`) missing in active Python environment "
            f"`{sys.executable}` (Python {platform.python_version()}).{local_hint} "
            "In Google Colab GPU run: !pip install -q \"chronos-forecasting>=2.0\" accelerate"
        ) from exc

    runtime = detect_chronos_runtime()
    if not runtime["cuda_available"] and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU is required for Chronos-2 execution (`allow_cpu=False`). "
            "Refusing silent CPU fallback. Switch Google Colab to a GPU runtime "
            "(T4/L4/A100) or pass `allow_cpu=True` explicitly if CPU is intended."
        )

    device_map = "cuda" if runtime["cuda_available"] else "cpu"
    if runtime["cuda_available"]:
        torch.cuda.reset_peak_memory_stats()

    t_init = time.perf_counter()
    pipeline = Chronos2Pipeline.from_pretrained(checkpoint_id, device_map=device_map)
    init_seconds = round(time.perf_counter() - t_init, 2)

    # Confirm actual model weight placement directly from parameters
    actual_device = device_map
    underlying_model = getattr(pipeline, "model", None)
    if underlying_model is not None and hasattr(underlying_model, "parameters"):
        try:
            first_param = next(underlying_model.parameters())
            actual_device = str(first_param.device)
        except StopIteration:
            pass

    if not allow_cpu and "cuda" not in actual_device.lower():
        raise RuntimeError(
            f"Chronos-2 loaded onto '{actual_device}' instead of CUDA; refusing silent CPU execution."
        )

    runtime["device"] = actual_device
    runtime["checkpoint"] = checkpoint_id
    runtime["init_seconds"] = init_seconds
    runtime["model_config"] = {
        "pipeline_class": "Chronos2Pipeline",
        "prediction_length": EXPERIMENT_CONFIG.max_forecast_horizon_days,
        "max_context_days": 2048,
        "quantile_levels": list(QUANTILE_LEVELS),
        "init_seconds": init_seconds,
        "allow_cpu": allow_cpu,
    }
    return pipeline, runtime


# ============================================================
# 3. BATCHED ZERO-SHOT INFERENCE WITH CUDA OOM HALVING
# ============================================================

def _to_numpy_array(arr_or_tensor: Any) -> np.ndarray:
    """Convert a PyTorch Tensor or NumPy array cleanly to a NumPy float array."""
    if hasattr(arr_or_tensor, "detach"):
        return arr_or_tensor.detach().cpu().numpy().astype(float)
    return np.asarray(arr_or_tensor, dtype=float)


def _predict_chronos_batch_with_oom_recovery(
    pipeline: Any,
    batch_3d: np.ndarray,
    prediction_length: int,
    quantile_levels: Sequence[float] = QUANTILE_LEVELS,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Call `pipeline.predict_quantiles(...)` on `(B, 1, T)` inputs.
    On CUDA OOM, clears cache and recursively halves batch size down to `1`
    (never falling back silently to CPU).
    """
    try:
        q_list, median_list = pipeline.predict_quantiles(
            inputs=batch_3d,
            prediction_length=prediction_length,
            quantile_levels=list(quantile_levels),
        )
        return [_to_numpy_array(q) for q in q_list], [_to_numpy_array(m) for m in median_list]
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and batch_3d.shape[0] > 1:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            mid = batch_3d.shape[0] // 2
            q_left, m_left = _predict_chronos_batch_with_oom_recovery(
                pipeline, batch_3d[:mid], prediction_length, quantile_levels
            )
            q_right, m_right = _predict_chronos_batch_with_oom_recovery(
                pipeline, batch_3d[mid:], prediction_length, quantile_levels
            )
            return q_left + q_right, m_left + m_right
        raise


def forecast_tasks_chronos(
    pipeline: Any,
    tasks: Sequence[OriginTask],
    checkpoint_id: str,
    device_str: str,
    horizon: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    batch_size: int = 8,
    use_q50_as_point: bool = True,
    model_name: str = CHRONOS_MODEL_NAME,
) -> Tuple[List[dict], List[dict]]:
    """
    Generate Chronos-2 quantile forecasts across `tasks`.
    Groups equal-length histories per well into `(B, 1, T)` batches cleanly.
    """
    pred_rows: List[dict] = []
    failed_rows: List[dict] = []

    if not tasks:
        return pred_rows, failed_rows

    for well in DATA_CONFIG.wells:
        well_tasks = [t for t in tasks if t.well == well]
        if not well_tasks:
            continue

        # Bucket by exact context length so every batch forms a clean (B, 1, T) tensor
        length_buckets: Dict[int, List[OriginTask]] = defaultdict(list)
        for t in well_tasks:
            length_buckets[t.context_length_days].append(t)

        print(
            f"    -> Forecasting {well}: {len(well_tasks)} origin(s) across "
            f"{len(length_buckets)} context-length bucket(s)..."
        )
        for ctx_len, bucket_tasks in length_buckets.items():
            for start in range(0, len(bucket_tasks), batch_size):
                batch_tasks = bucket_tasks[start : start + batch_size]
                batch_3d = np.stack(
                    [np.asarray(t.context_values, dtype=np.float32) for t in batch_tasks],
                    axis=0,
                )[:, None, :]  # Shape: (B, 1, ctx_len)

                try:
                    q_list, median_list = _predict_chronos_batch_with_oom_recovery(
                        pipeline=pipeline,
                        batch_3d=batch_3d,
                        prediction_length=horizon,
                        quantile_levels=QUANTILE_LEVELS,
                    )
                    for idx, task in enumerate(batch_tasks):
                        q_item = q_list[idx]
                        m_item = median_list[idx]

                        # Expected shapes: q_item=(1, horizon, 9), m_item=(1, horizon)
                        if q_item.ndim == 3:
                            q_2d = q_item[0, :horizon, :]
                        elif q_item.ndim == 2:
                            q_2d = q_item[:horizon, :]
                        else:
                            raise ValueError(f"Unexpected Chronos-2 quantile shape: {q_item.shape}")

                        if m_item.ndim == 2:
                            pt_1d = m_item[0, :horizon]
                        elif m_item.ndim == 1:
                            pt_1d = m_item[:horizon]
                        else:
                            raise ValueError(f"Unexpected Chronos-2 median shape: {m_item.shape}")

                        pred_rows.extend(
                            extract_exact_lead_rows(
                                task=task,
                                point_trajectory=pt_1d,
                                quantile_trajectory=q_2d,
                                model_name=model_name,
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
                                "Context_Length_Days": ctx_len,
                                "Error": f"{type(exc).__name__}: {exc}",
                            }
                        )

    return pred_rows, failed_rows


def compare_chronos_with_timesfm_if_available(
    chronos_metrics_wh: pd.DataFrame,
) -> Optional[pd.DataFrame]:
    """
    Compare Chronos-2 against Step 6B TimesFM 2.5 when `step06_timesfm_metrics.csv`
    exists on disk from a completed Colab run; otherwise returns `None`.
    """
    timesfm_path = PATHS.results_tables / "step06_timesfm_metrics.csv"
    if not timesfm_path.exists():
        return None

    tfm_wh = pd.read_csv(timesfm_path)
    if tfm_wh.empty or chronos_metrics_wh.empty:
        return None

    c_sub = chronos_metrics_wh[["Well", "Horizon", "Samples", "MAE", "RMSE", "MASE", "KGE"]].rename(
        columns={
            "MAE": "Chronos_MAE",
            "RMSE": "Chronos_RMSE",
            "MASE": "Chronos_MASE",
            "KGE": "Chronos_KGE",
        }
    )
    t_sub = tfm_wh[["Well", "Horizon", "MAE", "RMSE", "MASE", "KGE"]].rename(
        columns={
            "MAE": "TimesFM_MAE",
            "RMSE": "TimesFM_RMSE",
            "MASE": "TimesFM_MASE",
            "KGE": "TimesFM_KGE",
        }
    )
    merged = c_sub.merge(t_sub, on=["Well", "Horizon"], how="inner")
    merged["RMSE_Diff_Chronos_minus_TimesFM"] = merged["Chronos_RMSE"] - merged["TimesFM_RMSE"]
    merged["Chronos_Beats_TimesFM_RMSE"] = merged["Chronos_RMSE"] < merged["TimesFM_RMSE"]
    return merged


# ============================================================
# 4. END-TO-END STEP 6C ORCHESTRATION
# ============================================================

def run_chronos_zero_shot(
    pipeline: Optional[Any] = None,
    runtime_meta: Optional[Dict[str, Any]] = None,
    batch_size: int = 8,
    allow_cpu: bool = False,
    evaluation_splits: Sequence[str] = ("Test", "Conformal_Calibration"),
    save_outputs: bool = True,
    generate_plots: bool = True,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """Execute full Step 6C Chronos-2 zero-shot pipeline and save verified outputs."""
    print("[1/5] Loading verified Step 4 origin tasks & training MASE denominators...")
    tasks, excluded_targets_df, mase_denoms = load_tsfm_origin_tasks(
        wells=DATA_CONFIG.wells,
        evaluation_splits=evaluation_splits,
        max_context_days=2048,
    )
    test_origins_count = sum(1 for t in tasks if t.evaluation_split == "Test")
    cal_origins_count = sum(1 for t in tasks if t.evaluation_split == "Conformal_Calibration")
    print(f"      Loaded {test_origins_count} Test origins and {cal_origins_count} Conformal_Calibration origins.")

    print("[2/5] Initializing Amazon Chronos-2 pretrained pipeline...")
    if pipeline is None:
        pipeline, runtime_meta = load_chronos_model(
            checkpoint_id=CHRONOS_CHECKPOINT,
            allow_cpu=allow_cpu,
        )
    elif runtime_meta is None:
        runtime_meta = {
            "checkpoint": CHRONOS_CHECKPOINT,
            "device": "custom_injected_pipeline",
            "gpu_name": "N/A",
            "vram_total_mb": np.nan,
            "init_seconds": np.nan,
            "python_version": platform.python_version(),
            "torch_version": _safe_pkg_version("torch"),
            "package_name": "chronos-forecasting",
            "package_version": _safe_pkg_version("chronos-forecasting"),
            "model_config": {"pipeline_class": "Chronos2Pipeline"},
        }
    print(
        f"      Checkpoint={runtime_meta.get('checkpoint')} | Device={runtime_meta.get('device')} | "
        f"Init={runtime_meta.get('init_seconds', 'N/A')}s"
    )

    print("[3/5] Running zero-shot rolling-origin inference across all 5 wells...")
    try:
        import torch
        if torch.cuda.is_available() and "cuda" in str(runtime_meta.get("device", "")).lower():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    t0 = time.perf_counter()
    pred_rows, failed_rows = forecast_tasks_chronos(
        pipeline=pipeline,
        tasks=tasks,
        checkpoint_id=str(runtime_meta.get("checkpoint", CHRONOS_CHECKPOINT)),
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

    print("[4/5] Computing metrics, Step 5 comparisons & running validation suite...")
    eval_outputs = evaluate_and_save_tsfm_outputs(
        test_preds_df=test_preds_df,
        conformal_preds_df=conformal_preds_df,
        failed_origins_df=failed_df,
        mase_denominators=mase_denoms,
        model_name=CHRONOS_MODEL_NAME,
        model_tag=CHRONOS_MODEL_TAG,
        runtime_meta=runtime_meta,
        save_outputs=save_outputs,
    )
    eval_outputs["excluded_target_slots"] = excluded_targets_df
    eval_outputs["comparison_vs_timesfm"] = compare_chronos_with_timesfm_if_available(
        eval_outputs["metrics_well_horizon"]
    )

    plots: Dict[str, List[Path]] = {}
    if generate_plots:
        print("[5/5] Generating 300-DPI diagnostic & baseline comparison figures...")
        plots = generate_tsfm_visualizations(
            eval_outputs=eval_outputs,
            model_name=CHRONOS_MODEL_NAME,
            model_tag=CHRONOS_MODEL_TAG,
            save_outputs=save_outputs,
            show_plots=show_plots,
        )
    else:
        print("[5/5] Plot generation skipped (generate_plots=False).")

    eval_outputs["plots"] = plots
    return eval_outputs


if __name__ == "__main__":
    rt = detect_chronos_runtime()
    print("=" * 68)
    print("AMAZON CHRONOS-2 RUNTIME CHECK")
    print("=" * 68)
    for k, v in rt.items():
        print(f"  {k:24s}: {v}")
    if rt["package_version"] == "NOT_INSTALLED":
        print("\n[INFO] `chronos-forecasting` is not installed in this local environment.")
        print("       Run `notebooks/07_Chronos_ZeroShot.ipynb` on Google Colab GPU")
        print("       or install `chronos-forecasting>=2.0` + `accelerate` before execution.")
        sys.exit(0)

    out = run_chronos_zero_shot(save_outputs=True, generate_plots=True, show_plots=False)
    print("\nValidation summary:")
    print(out["validation_checks"][["Check_Name", "Status", "Detail"]].to_string(index=False))
    print("\nOverall Metrics:")
    print(out["metrics_overall"].round(4).to_string(index=False))

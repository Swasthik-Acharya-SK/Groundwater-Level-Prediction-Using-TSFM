"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: moirai_model.py

METHODOLOGY STEP:
Step 6D — Zero-Shot Forecasting: Model 3 (Salesforce Moirai 1.1-R Base)

PURPOSE:
Implements zero-shot groundwater level forecasting using Salesforce's pretrained
Moirai 1.1-R Base model (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`) on the
verified Step 4 rolling-origin schedule (`222` Test origins + `123` pre-test
`Conformal_Calibration` origins) at exact lead times `[7, 30, 90, 180, 365]` d.

WHY THIS FILE IS REQUIRED:
Evaluates a third distinct Time Series Foundation Model architecture (universal
any-variate masked encoder transformer with mixture distribution outputs) in an
isolated `numpy~=1.26.0` / `einops==0.7.*` environment under identical causal
daily-grid histories, exact observed target matching, and leak-free conformal
preparation as Step 5 Baselines, Step 6B TimesFM 2.5, and Step 6C Chronos-2.

INPUTS:
- Preprocessed daily-grid data (`data/processed/{well}_*_processed.csv`)
- Verified Step 4 schedule (`results/tables/step04_origin_schedule.csv`)
- Shared evaluator (`src.evaluation.tsfm_evaluation`)

PROCESS:
1. Inspect Python, PyTorch, CUDA, GPU VRAM, `uni2ts`, `gluonts`, `lightning`,
   `numpy` (`1.26.x`), `einops` (`0.7.x`), and `scipy` versions.
2. Load `MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base")` strictly
   on CUDA GPU unless `allow_cpu=True` is explicitly set (no silent CPU fallback).
3. Wrap contexts per well and exact `context_length_days` bucket into GluonTS
   `ListDataset(..., freq="D")` and `MoiraiForecast(..., patch_size="auto",
   num_samples=100)`, using CUDA OOM batch-size halving down to `batch_size=1`.
4. Draw reproducible probabilistic sample paths (`seed=42`), compute empirical
   `Q10..Q90` quantiles (monotonically ordered) + `Q50` point forecasts (with
   sample mean preserved in `Point_Forecast_Raw`).
5. Score via `tsfm_evaluation`, verify all 10 automated checks, and export CSVs
   + 300-DPI graphs.

EXPECTED OUTPUTS:
- `results/tables/step06_moirai_predictions.csv`
- `results/predictions/step06_moirai_conformal_predictions.csv`
- `results/tables/step06_moirai_metrics.csv`
- `results/tables/step06_moirai_summary.csv`
- `results/tables/step06_moirai_validation_checks.csv`
- `results/tables/step06_moirai_execution_log.csv`
- `results/logs/step06_moirai_failed_origins.csv` (only if failures occur)
- `results/graphs/step06_moirai_*.png` (+ `presentation/figures/`)

EXECUTION ENVIRONMENT:
Primary: Isolated Google Colab GPU runtime (`uni2ts==2.0.0`, `numpy~=1.26.0`,
`einops==0.7.*`, `scipy~=1.11.4`, with session restart after installing numpy).
Secondary: Local isolated `.envs/moirai` or injected mock predictor in `.venv`
for contract testing only. Never mix into Chronos/TimesFM `numpy 2.x` runtimes.

HOW TO RUN:
python -m src.models.moirai_model
(or run `notebooks/08_Moirai_ZeroShot.ipynb` in an isolated Google Colab GPU runtime)

IMPORTANT NOTES:
- Zero-shot only: no weights are fine-tuned or updated on groundwater data.
- `Prediction` uses `Q50` (empirical 50th percentile over `num_samples=100`
  trajectories), while `Point_Forecast_Raw` preserves the empirical sample mean.
- GluonTS `ListDataset` preserves daily frequency (`freq="D"`) and lets
  `AddObservedValuesIndicator` mask `USA`'s internal `5..30`-day `NaN` holes.

============================================================
"""

from __future__ import annotations

import importlib.metadata
import inspect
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

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG
from src.evaluation.tsfm_evaluation import (
    QUANTILE_LEVELS,
    OriginTask,
    evaluate_and_save_tsfm_outputs,
    extract_exact_lead_rows,
    generate_tsfm_visualizations,
    load_tsfm_origin_tasks,
)

MOIRAI_CHECKPOINT = "Salesforce/moirai-1.1-R-base"
MOIRAI_MODEL_NAME = "Moirai 1.1-R Base"
MOIRAI_MODEL_TAG = "moirai"


# ============================================================
# 1. RUNTIME, ISOLATION & GPU ENVIRONMENT INSPECTION
# ============================================================

def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def detect_moirai_runtime() -> Dict[str, Any]:
    """
    Inspect Python, PyTorch, CUDA, VRAM, `uni2ts`, and isolated Moirai
    pins (`numpy~=1.26.0`, `einops==0.7.*`, `gluonts`, `lightning`, `scipy`).
    """
    info: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_version": _safe_pkg_version("torch"),
        "package_name": "uni2ts",
        "package_version": _safe_pkg_version("uni2ts"),
        "gluonts_version": _safe_pkg_version("gluonts"),
        "lightning_version": _safe_pkg_version("lightning"),
        "numpy_version": np.__version__,
        "einops_version": _safe_pkg_version("einops"),
        "scipy_version": _safe_pkg_version("scipy"),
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


def set_moirai_seeds(seed: int = EXPERIMENT_CONFIG.random_seed) -> None:
    """Fix NumPy and PyTorch RNG seeds for reproducible probabilistic sampling."""
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ============================================================
# 2. MOIRAI MODULE & PREDICTOR INITIALIZATION
# ============================================================

def load_moirai_module(
    checkpoint_id: str = MOIRAI_CHECKPOINT,
    allow_cpu: bool = False,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    patch_size: Any = "auto",
    num_samples: int = 100,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load `MoiraiModule.from_pretrained(checkpoint_id)` strictly on CUDA unless
    `allow_cpu=True` is explicitly provided (no silent CPU fallback).
    """
    try:
        import torch
        from uni2ts.model.moirai import MoiraiModule
    except ImportError as exc:
        raise ImportError(
            "Moirai dependencies missing in the active environment. In an isolated "
            "Colab runtime install: !pip install -q \"uni2ts==2.0.0\" \"numpy~=1.26.0\" \"einops==0.7.*\" \"scipy~=1.11.4\" "
            "and restart the Colab runtime if numpy in memory is 2.x."
        ) from exc

    runtime = detect_moirai_runtime()
    if not runtime["numpy_version"].startswith("1.26."):
        raise RuntimeError(
            f"Incompatible NumPy {runtime['numpy_version']} loaded in memory. "
            "uni2ts requires `numpy~=1.26.0`; restart the Colab session after installation."
        )

    if not runtime["cuda_available"] and not allow_cpu:
        raise RuntimeError(
            "CUDA GPU is required for Moirai 1.1-R Base (`allow_cpu=False`). "
            "Refusing silent CPU fallback. Switch Google Colab to a GPU runtime "
            "or pass `allow_cpu=True` explicitly if CPU is intended."
        )

    set_moirai_seeds(seed)
    target_device = "cuda:0" if runtime["cuda_available"] else "cpu"
    if runtime["cuda_available"]:
        torch.cuda.reset_peak_memory_stats()

    t_init = time.perf_counter()
    module = MoiraiModule.from_pretrained(checkpoint_id)
    module = module.to(target_device)
    init_seconds = round(time.perf_counter() - t_init, 2)

    actual_device = target_device
    try:
        first_param = next(module.parameters())
        actual_device = str(first_param.device)
    except StopIteration:
        pass

    if not allow_cpu and "cuda" not in actual_device.lower():
        raise RuntimeError(
            f"MoiraiModule loaded onto '{actual_device}' instead of CUDA; refusing silent CPU execution."
        )

    runtime["device"] = actual_device
    runtime["checkpoint"] = checkpoint_id
    runtime["init_seconds"] = init_seconds
    runtime["model_config"] = {
        "model_class": "MoiraiForecast",
        "module_class": "MoiraiModule",
        "prediction_length": EXPERIMENT_CONFIG.max_forecast_horizon_days,
        "max_context_days": 2048,
        "patch_size": patch_size,
        "num_samples": num_samples,
        "target_dim": 1,
        "freq": "D",
        "seed": seed,
        "init_seconds": init_seconds,
        "allow_cpu": allow_cpu,
    }
    return module, runtime


def build_moirai_predictor(
    module: Any,
    context_length: int,
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    patch_size: Any = "auto",
    num_samples: int = 100,
    batch_size: int = 8,
    device_str: str = "cuda:0",
    moirai_forecast_cls: Optional[Any] = None,
) -> Any:
    """
    Instantiate `MoiraiForecast` around a pre-loaded `MoiraiModule` and build
    its GluonTS predictor for `context_length` and `batch_size`.
    """
    if moirai_forecast_cls is None:
        from uni2ts.model.moirai import MoiraiForecast

        moirai_forecast_cls = MoiraiForecast

    forecast_model = moirai_forecast_cls(
        module=module,
        prediction_length=prediction_length,
        context_length=context_length,
        patch_size=patch_size,
        num_samples=num_samples,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )

    # Ensure model wrapper resides on the verified target device
    if hasattr(forecast_model, "to"):
        forecast_model = forecast_model.to(device_str)

    create_sig = inspect.signature(forecast_model.create_predictor)
    kwargs: Dict[str, Any] = {"batch_size": batch_size}
    if "device" in create_sig.parameters:
        kwargs["device"] = "cuda" if "cuda" in device_str.lower() else device_str
    return forecast_model.create_predictor(**kwargs)


# ============================================================
# 3. GLUONTS DATASET PREP & BATCHED INFERENCE WITH OOM HALVING
# ============================================================

def _make_gluonts_dataset(tasks: Sequence[OriginTask], list_dataset_cls: Optional[Any] = None) -> Any:
    """Build a GluonTS daily-frequency dataset (`freq='D'`) from `OriginTask` sequences."""
    records = [
        {
            "target": np.asarray(t.context_values, dtype=np.float32),
            "start": pd.Timestamp(t.context_start),
            "item_id": f"{t.well}|{t.evaluation_split}|{t.origin_date.date()}",
        }
        for t in tasks
    ]
    if list_dataset_cls is not None:
        return list_dataset_cls(records, freq="D")

    from gluonts.dataset.common import ListDataset

    return ListDataset(records, freq="D")


def _extract_samples_matrix(forecast_obj: Any, horizon: int) -> np.ndarray:
    """Extract `(num_samples, horizon)` float matrix from a GluonTS `Forecast` object."""
    samples = np.asarray(forecast_obj.samples, dtype=float)
    if samples.ndim == 3 and samples.shape[-1] == 1:
        samples = samples[:, :, 0]
    if samples.ndim != 2 or samples.shape[1] < horizon:
        raise ValueError(f"Expected Moirai samples shape (N, >={horizon}), got {samples.shape}")
    return samples[:, :horizon]


def _predict_bucket_with_oom_recovery(
    module: Any,
    bucket_tasks: Sequence[OriginTask],
    context_length: int,
    horizon: int,
    patch_size: Any,
    num_samples: int,
    batch_size: int,
    device_str: str,
    moirai_forecast_cls: Optional[Any] = None,
    list_dataset_cls: Optional[Any] = None,
) -> List[Any]:
    """
    Predict one equal-length `OriginTask` batch; on CUDA OOM, clears CUDA cache
    and recursively halves `batch_size` down to `1` without CPU fallback.
    """
    predictor = build_moirai_predictor(
        module=module,
        context_length=context_length,
        prediction_length=horizon,
        patch_size=patch_size,
        num_samples=num_samples,
        batch_size=min(batch_size, max(1, len(bucket_tasks))),
        device_str=device_str,
        moirai_forecast_cls=moirai_forecast_cls,
    )
    ds = _make_gluonts_dataset(bucket_tasks, list_dataset_cls=list_dataset_cls)
    try:
        return list(predictor.predict(ds))
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and len(bucket_tasks) > 1:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            next_bs = max(1, batch_size // 2)
            mid = len(bucket_tasks) // 2
            left = _predict_bucket_with_oom_recovery(
                module, bucket_tasks[:mid], context_length, horizon, patch_size,
                num_samples, next_bs, device_str, moirai_forecast_cls, list_dataset_cls,
            )
            right = _predict_bucket_with_oom_recovery(
                module, bucket_tasks[mid:], context_length, horizon, patch_size,
                num_samples, next_bs, device_str, moirai_forecast_cls, list_dataset_cls,
            )
            return left + right
        raise


def forecast_tasks_moirai(
    module: Any,
    tasks: Sequence[OriginTask],
    checkpoint_id: str,
    device_str: str,
    horizon: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    patch_size: Any = "auto",
    num_samples: int = 100,
    batch_size: int = 8,
    use_q50_as_point: bool = True,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    moirai_forecast_cls: Optional[Any] = None,
    list_dataset_cls: Optional[Any] = None,
) -> Tuple[List[dict], List[dict]]:
    """
    Generate Moirai 1.1-R Base probabilistic forecasts across `tasks`.
    Uses exact context-length buckets per well so shorter histories avoid
    synthetic left-padding beyond observed bounds.
    """
    pred_rows: List[dict] = []
    failed_rows: List[dict] = []

    if not tasks:
        return pred_rows, failed_rows

    set_moirai_seeds(seed)

    for well in DATA_CONFIG.wells:
        well_tasks = [t for t in tasks if t.well == well]
        if not well_tasks:
            continue

        length_buckets: Dict[int, List[OriginTask]] = defaultdict(list)
        for t in well_tasks:
            length_buckets[t.context_length_days].append(t)

        print(
            f"    -> Forecasting {well}: {len(well_tasks)} origin(s) across "
            f"{len(length_buckets)} context-length bucket(s)..."
        )
        for ctx_len, bucket_tasks in length_buckets.items():
            for start in range(0, len(bucket_tasks), batch_size):
                chunk = bucket_tasks[start : start + batch_size]
                try:
                    forecasts = _predict_bucket_with_oom_recovery(
                        module=module,
                        bucket_tasks=chunk,
                        context_length=ctx_len,
                        horizon=horizon,
                        patch_size=patch_size,
                        num_samples=num_samples,
                        batch_size=batch_size,
                        device_str=device_str,
                        moirai_forecast_cls=moirai_forecast_cls,
                        list_dataset_cls=list_dataset_cls,
                    )
                    if len(forecasts) != len(chunk):
                        raise RuntimeError(
                            f"Expected {len(chunk)} Moirai forecasts, got {len(forecasts)}"
                        )

                    for task, fcst in zip(chunk, forecasts):
                        samples = _extract_samples_matrix(fcst, horizon=horizon)
                        q_matrix = np.quantile(samples, QUANTILE_LEVELS, axis=0).T  # (horizon, 9)
                        pt_mean = samples.mean(axis=0)  # (horizon,)

                        pred_rows.extend(
                            extract_exact_lead_rows(
                                task=task,
                                point_trajectory=pt_mean,
                                quantile_trajectory=q_matrix,
                                model_name=MOIRAI_MODEL_NAME,
                                checkpoint_id=checkpoint_id,
                                device_str=device_str,
                                use_q50_as_point=use_q50_as_point,
                            )
                        )
                except Exception as exc:
                    for task in chunk:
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


# ============================================================
# 4. END-TO-END STEP 6D EVALUATION & ORCHESTRATION
# ============================================================

def finalize_moirai_evaluation(
    test_pred_rows: Sequence[dict],
    conformal_pred_rows: Sequence[dict],
    failed_rows: Sequence[dict],
    mase_denoms: Dict[str, float],
    runtime_meta: Dict[str, Any],
    save_outputs: bool = True,
    generate_plots: bool = True,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """Evaluate split predictions, run all 10 Step 6 validation checks, and export CSV/PNG artifacts."""
    test_preds_df = pd.DataFrame(list(test_pred_rows))
    conformal_preds_df = pd.DataFrame(list(conformal_pred_rows))
    failed_df = pd.DataFrame(list(failed_rows))

    eval_outputs = evaluate_and_save_tsfm_outputs(
        test_preds_df=test_preds_df,
        conformal_preds_df=conformal_preds_df,
        failed_origins_df=failed_df,
        mase_denominators=mase_denoms,
        model_name=MOIRAI_MODEL_NAME,
        model_tag=MOIRAI_MODEL_TAG,
        runtime_meta=runtime_meta,
        save_outputs=save_outputs,
    )

    plots: Dict[str, List[Path]] = {}
    if generate_plots and not test_preds_df.empty:
        plots = generate_tsfm_visualizations(
            eval_outputs=eval_outputs,
            model_name=MOIRAI_MODEL_NAME,
            model_tag=MOIRAI_MODEL_TAG,
            save_outputs=save_outputs,
            show_plots=show_plots,
        )
    eval_outputs["plots"] = plots
    return eval_outputs


def run_moirai_zero_shot(
    module: Optional[Any] = None,
    runtime_meta: Optional[Dict[str, Any]] = None,
    batch_size: int = 8,
    patch_size: Any = "auto",
    num_samples: int = 100,
    allow_cpu: bool = False,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    evaluation_splits: Sequence[str] = ("Test", "Conformal_Calibration"),
    save_outputs: bool = True,
    generate_plots: bool = True,
    show_plots: bool = False,
    moirai_forecast_cls: Optional[Any] = None,
    list_dataset_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute full Step 6D Moirai 1.1-R Base zero-shot pipeline and save verified outputs."""
    print("[1/5] Loading verified Step 4 origin tasks & training MASE denominators...")
    tasks, excluded_targets_df, mase_denoms = load_tsfm_origin_tasks(
        wells=DATA_CONFIG.wells,
        evaluation_splits=evaluation_splits,
        max_context_days=2048,
    )
    test_origins_count = sum(1 for t in tasks if t.evaluation_split == "Test")
    cal_origins_count = sum(1 for t in tasks if t.evaluation_split == "Conformal_Calibration")
    print(f"      Loaded {test_origins_count} Test origins and {cal_origins_count} Conformal_Calibration origins.")

    print("[2/5] Initializing Salesforce Moirai 1.1-R Base pretrained module...")
    if module is None:
        module, runtime_meta = load_moirai_module(
            checkpoint_id=MOIRAI_CHECKPOINT,
            allow_cpu=allow_cpu,
            seed=seed,
            patch_size=patch_size,
            num_samples=num_samples,
        )
    elif runtime_meta is None:
        runtime_meta = {
            "checkpoint": MOIRAI_CHECKPOINT,
            "device": "custom_injected_module",
            "gpu_name": "N/A",
            "vram_total_mb": np.nan,
            "init_seconds": np.nan,
            "python_version": platform.python_version(),
            "torch_version": _safe_pkg_version("torch"),
            "package_name": "uni2ts",
            "package_version": _safe_pkg_version("uni2ts"),
            "model_config": {"patch_size": patch_size, "num_samples": num_samples, "seed": seed},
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
    pred_rows, failed_rows = forecast_tasks_moirai(
        module=module,
        tasks=tasks,
        checkpoint_id=str(runtime_meta.get("checkpoint", MOIRAI_CHECKPOINT)),
        device_str=str(runtime_meta.get("device", "unknown")),
        horizon=EXPERIMENT_CONFIG.max_forecast_horizon_days,
        patch_size=patch_size,
        num_samples=num_samples,
        batch_size=batch_size,
        use_q50_as_point=True,
        seed=seed,
        moirai_forecast_cls=moirai_forecast_cls,
        list_dataset_cls=list_dataset_cls,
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

    test_rows = [r for r in pred_rows if r["Evaluation_Split"] == "Test"]
    cal_rows = [r for r in pred_rows if r["Evaluation_Split"] == "Conformal_Calibration"]
    print(f"      Finished inference in {elapsed_sec:.2f}s | Test rows={len(test_rows)}, Conformal rows={len(cal_rows)}, Failed={len(failed_rows)}")

    print("[4/5] Computing metrics, Step 5 comparisons & running validation suite...")
    print("[5/5] Exporting tables and 300-DPI diagnostic figures...")
    eval_outputs = finalize_moirai_evaluation(
        test_pred_rows=test_rows,
        conformal_pred_rows=cal_rows,
        failed_rows=failed_rows,
        mase_denoms=mase_denoms,
        runtime_meta=runtime_meta,
        save_outputs=save_outputs,
        generate_plots=generate_plots,
        show_plots=show_plots,
    )
    eval_outputs["excluded_target_slots"] = excluded_targets_df
    return eval_outputs


if __name__ == "__main__":
    rt = detect_moirai_runtime()
    print("=" * 68)
    print("SALESFORCE MOIRAI 1.1-R BASE RUNTIME CHECK")
    print("=" * 68)
    for k, v in rt.items():
        print(f"  {k:24s}: {v}")
    if rt["package_version"] == "NOT_INSTALLED":
        print("\n[INFO] `uni2ts` is not installed in this local environment.")
        print("       Run `notebooks/08_Moirai_ZeroShot.ipynb` in an isolated Google Colab GPU")
        print("       runtime (`uni2ts==2.0.0`, `numpy~=1.26.0`, `einops==0.7.*`) before full execution.")
        sys.exit(0)

    out = run_moirai_zero_shot(save_outputs=True, generate_plots=True, show_plots=False)
    print("\nValidation summary:")
    print(out["validation_checks"][["Check_Name", "Status", "Detail"]].to_string(index=False))
    print("\nOverall Metrics:")
    print(out["metrics_overall"].round(4).to_string(index=False))

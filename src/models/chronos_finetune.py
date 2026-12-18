"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: chronos_finetune.py

METHODOLOGY STEP:
Step 7B-1 — Chronos-2 Global LoRA Verification, Smoke Test & Training Pipeline

PURPOSE:
Implements Amazon Chronos-2 (`amazon/chronos-2`) API/PEFT inspection,
leakage-free Global LoRA fine-tuning (`finetune_mode="lora"`, `r=8`,
`lora_alpha=16`) over `Train_Fit` observed-only groundwater sequences, early
stopping strictly on `Train_Val`, tiny-batch smoke-test parameter-update
verification, checkpoint save/reload verification, and frozen model evaluation
via `src/evaluation/tsfm_evaluation.py`.

WHY THIS FILE IS REQUIRED:
Step 7A identified `Chronos2Pipeline.fit(finetune_mode="lora")` as the sole
Step 6 TSFM offering a native, quantile-preserving, Colab-T4-practical PEFT
training API. Wrapping inspection, OOM recovery, parameter-change assertions,
and chronological guards prevents accidental `Val_Conformal` or `Test` leakage
and verifies real optimizer weight updates before running full fine-tuning.

INPUTS:
- Four-way chronological splits from `src.evaluation.finetuning_splits`
- Pretrained Step 6C checkpoint: `amazon/chronos-2`

PROCESS:
1. Verify `chronos-forecasting`, `peft`, `transformers`, `torch`, CUDA GPU,
   `Chronos2Pipeline.fit` signature, and `pipeline.model.named_modules()`.
2. Extract `Train_Fit` (`observed == True` targets, `np.nan` masks elsewhere)
   and causal `Train_Val` inputs (`< Val_Conformal_Start`).
3. In smoke-test mode (`num_steps=4`, `batch_size=2`), verify trainable LoRA
   parameters (`> 0`), actual optimizer weight deltas (`> 0`), `Train_Val`
   eval convergence, monotonic `Q10..Q90` ordering, peak GPU VRAM, and checkpoint
   save/reload equivalence.
4. Expose `train_chronos_global_lora()` (with `EarlyStoppingCallback` on
   `Train_Val` only, OOM batch-halving backoff, seed=42, and failure logging)
   for subsequent full training runs when approved.

EXPECTED OUTPUTS:
- Smoke test verification summary dict & optional smoke checkpoint in scratch/temp
- When full training is run in later approved stages: saved adapter/weights in
  `results/checkpoints/step07_chronos2_lora/` and training logs in `results/logs/`.

EXECUTION ENVIRONMENT:
Primary: Google Colab GPU (`chronos-forecasting>=2.0`, `peft`, `accelerate`).
Secondary: Local `.venv` contract tests using injected mock pipeline only.
Never mix into isolated Moirai (`uni2ts` / `numpy~=1.26.0`) runtimes.

HOW TO RUN:
python -m src.models.chronos_finetune
(or execute `notebooks/10_Chronos2_FineTuning.ipynb` on Google Colab GPU)

IMPORTANT NOTES:
- Never passes `Val_Conformal` or `Test` observations to `fit()` or early stopping.
- Never silently falls back to CPU unless `allow_cpu=True` is explicitly set.
- Step 7B-1 stops after smoke-test verification; full fine-tuning is NOT run
  by default from `__main__`.

============================================================
"""

from __future__ import annotations

import importlib.metadata
import inspect
import json
import math
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, PATHS, ensure_directories
from src.evaluation.finetuning_splits import (
    WellPartition,
    build_chronos_training_corpus,
    build_four_way_partitions,
    build_train_val_observed_eval_tasks,
    validate_finetuning_splits,
)
from src.evaluation.tsfm_evaluation import QUANTILE_LEVELS
from src.models.chronos_model import CHRONOS_CHECKPOINT, detect_chronos_runtime, load_chronos_model

DEFAULT_CHRONOS_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "self_attention.q",
    "self_attention.v",
    "self_attention.k",
    "self_attention.o",
    "output_patch_embedding.output_layer",
)


def _safe_pkg_version(pkg_name: str) -> str:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


# ============================================================
# 1. PHASE 3 API, PEFT & MODULE TARGET VERIFICATION
# ============================================================

def inspect_chronos_finetune_api(pipeline: Optional[Any] = None) -> Dict[str, Any]:
    """
    Verify installed `chronos-forecasting`, `peft`, `transformers`, `accelerate`,
    `Chronos2Pipeline.fit` signature, TrainingArguments kwargs compatibility
    (`eval_strategy` vs `evaluation_strategy`), and `pipeline.model.named_modules()`.
    """
    runtime = detect_chronos_runtime()
    info: Dict[str, Any] = {
        **runtime,
        "peft_version": _safe_pkg_version("peft"),
        "fit_available": False,
        "fit_signature_params": [],
        "eval_strategy_kwarg": None,
        "matched_lora_target_modules": [],
        "total_named_modules": 0,
    }

    try:
        from chronos import Chronos2Pipeline

        if hasattr(Chronos2Pipeline, "fit"):
            sig = inspect.signature(Chronos2Pipeline.fit)
            info["fit_available"] = True
            info["fit_signature_params"] = list(sig.parameters.keys())
    except ImportError:
        pass

    try:
        from transformers import TrainingArguments

        ta_params = inspect.signature(TrainingArguments.__init__).parameters
        info["eval_strategy_kwarg"] = (
            "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
        )
    except ImportError:
        pass

    if pipeline is not None and hasattr(pipeline, "model"):
        all_names = [name for name, _ in pipeline.model.named_modules() if name]
        info["total_named_modules"] = len(all_names)
        matched = [
            target
            for target in DEFAULT_CHRONOS_LORA_TARGET_MODULES
            if any(name.endswith(target) for name in all_names)
        ]
        info["matched_lora_target_modules"] = matched

    return info


# ============================================================
# 2. REPRODUCIBLE SEEDS, CALLBACK AUDIT & LORA HELPERS
# ============================================================

def _set_training_seeds(seed: int = EXPERIMENT_CONFIG.random_seed) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _snapshot_target_weights(pipeline: Any, target_suffixes: Sequence[str]) -> Dict[str, np.ndarray]:
    """Capture detached CPU numpy snapshots of target parameter weights prior to fit()."""
    snaps: Dict[str, np.ndarray] = {}
    model = getattr(pipeline, "model", None)
    if model is None or not hasattr(model, "named_parameters"):
        return snaps
    for name, param in model.named_parameters():
        if any(s in name for s in target_suffixes):
            snaps[name] = param.detach().cpu().float().numpy().copy()
    return snaps


def _snapshot_frozen_weights(pipeline: Any, target_suffixes: Sequence[str]) -> Dict[str, np.ndarray]:
    """Capture non-LoRA frozen base model weights (embeddings, norms, MLP/input patches)."""
    snaps: Dict[str, np.ndarray] = {}
    model = getattr(pipeline, "model", None)
    if model is None or not hasattr(model, "named_parameters"):
        return snaps
    for name, param in model.named_parameters():
        if ("lora_" not in name.lower()) and (not any(s in name for s in target_suffixes)):
            snaps[name] = param.detach().cpu().float().numpy().copy()
    return snaps


def _strip_peft_name(name: str) -> str:
    """Normalize PEFT-wrapped parameter names (`base_model.model.` / `.base_layer`) to base names."""
    clean = name[len("base_model.model."):] if name.startswith("base_model.model.") else name
    clean = clean.replace(".base_layer.", ".")
    return clean


def _compute_frozen_deltas(pre_frozen: Dict[str, np.ndarray], post_pipeline: Any) -> Tuple[float, int]:
    """Verify frozen non-target base weights remained unchanged (`delta <= 1e-6`)."""
    model = getattr(post_pipeline, "model", None)
    if model is None or not hasattr(model, "named_parameters") or not pre_frozen:
        return 0.0, 0
    post_params = {_strip_peft_name(k): v for k, v in model.named_parameters()}
    max_delta = 0.0
    checked = 0
    for name, pre_arr in pre_frozen.items():
        if name in post_params:
            post_arr = post_params[name].detach().cpu().float().numpy()
            if post_arr.shape == pre_arr.shape:
                d = float(np.max(np.abs(post_arr - pre_arr)))
                max_delta = max(max_delta, d)
                checked += 1
    return max_delta, checked


def _compute_weight_deltas(
    pre_snaps: Dict[str, np.ndarray],
    post_pipeline: Any,
    target_suffixes: Sequence[str],
) -> Tuple[float, int]:
    """
    Compare parameter snapshots before and after `fit()` across target layers
    (including merged weights returned via `merge_and_unload()`).
    Returns `(max_abs_delta, num_changed_tensors)`.
    """
    model = getattr(post_pipeline, "model", None)
    if model is None or not hasattr(model, "named_parameters") or not pre_snaps:
        return 0.0, 0

    max_delta = 0.0
    changed_count = 0
    post_params = dict(model.named_parameters())

    for pre_name, pre_arr in pre_snaps.items():
        if pre_name in post_params:
            post_arr = post_params[pre_name].detach().cpu().float().numpy()
            if post_arr.shape == pre_arr.shape:
                d = float(np.max(np.abs(post_arr - pre_arr)))
                max_delta = max(max_delta, d)
                if d > 1e-8:
                    changed_count += 1

    # Also check unmerged lora_* parameters if pipeline kept a PeftModel wrapper
    for name, param in post_params.items():
        if "lora_B" in name and any(s in name for s in target_suffixes):
            arr = param.detach().cpu().float().numpy()
            d = float(np.max(np.abs(arr)))
            max_delta = max(max_delta, d)
            if d > 1e-8:
                changed_count += 1

    return max_delta, changed_count


def _build_audit_callback(audit_state: Dict[str, Any]) -> Optional[Any]:
    """Create a Hugging Face TrainerCallback recording trainable params and train/eval loss logs."""
    try:
        from transformers import TrainerCallback
    except ImportError:
        return None

    class _AuditCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if model is not None and hasattr(model, "parameters"):
                total = sum(p.numel() for p in model.parameters())
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                lora_names = [
                    n for n, p in model.named_parameters() if p.requires_grad and "lora_" in n.lower()
                ]
                audit_state["total_params"] = int(total)
                audit_state["trainable_params"] = int(trainable)
                audit_state["trainable_pct"] = round(100.0 * trainable / total, 4) if total > 0 else 0.0
                audit_state["trainable_lora_tensors"] = len(lora_names)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                entry = {"step": int(state.global_step), **logs}
                audit_state.setdefault("loss_history", []).append(entry)

    return _AuditCallback()


def _build_lora_config(lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05) -> Any:
    """Return a `peft.LoraConfig` targeting Chronos-2 attention + output patch layers."""
    cfg_dict = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": list(DEFAULT_CHRONOS_LORA_TARGET_MODULES),
        "lora_dropout": lora_dropout,
        "bias": "none",
    }
    try:
        from peft import LoraConfig

        return LoraConfig(**cfg_dict)
    except ImportError:
        return cfg_dict


# ============================================================
# 3. FIT WRAPPER WITH OOM BACKOFF & CHECKPOINT VERIFICATION
# ============================================================

def _filter_fit_kwargs(pipeline: Any, extra_kwargs: Dict[str, Any], callbacks: List[Any]) -> Tuple[Dict[str, Any], Optional[List[Any]]]:
    """Safely filter kwargs against live `pipeline.fit` and `TrainingArguments` signatures."""
    fit_sig = inspect.signature(pipeline.fit)
    params = fit_sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    allowed_ta_keys: Optional[set] = None
    try:
        from transformers import TrainingArguments

        allowed_ta_keys = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    except ImportError:
        pass

    filtered: Dict[str, Any] = {}
    for k, v in extra_kwargs.items():
        if k in params:
            filtered[k] = v
        elif has_var_kw:
            if allowed_ta_keys is None or k in allowed_ta_keys:
                filtered[k] = v

    cb_arg = cb_list_val = callbacks if callbacks else None
    if cb_list_val is not None and ("callbacks" not in params) and (not has_var_kw):
        cb_arg = None
    return filtered, cb_arg


def _fit_with_oom_backoff(
    pipeline: Any,
    train_inputs: List[Dict[str, np.ndarray]],
    val_inputs: List[Dict[str, np.ndarray]],
    prediction_length: int,
    context_length: int,
    batch_size: int,
    learning_rate: float,
    num_steps: int,
    lora_config: Any,
    output_dir: Path,
    finetuned_ckpt_name: str,
    use_fp16: bool,
    eval_steps: int,
    early_stopping_patience: Optional[int],
    seed: int,
    callbacks: List[Any],
    eval_strategy_kwarg: str,
    resume_from_checkpoint: Optional[str] = None,
) -> Tuple[Any, int]:
    """
    Invoke `pipeline.fit(finetune_mode='lora', ...)` with automatic batch-size
    halving backoff down to `1` on CUDA OutOfMemoryError (never silently switching to CPU).
    """
    cur_bs = max(1, int(batch_size))
    last_exc: Optional[Exception] = None

    while cur_bs >= 1:
        extra_kwargs: Dict[str, Any] = {
            "seed": seed,
            "data_seed": seed,
            "logging_steps": max(1, min(eval_steps, 10)),
            "save_total_limit": 2,
            "report_to": "none",
        }
        if resume_from_checkpoint:
            extra_kwargs["resume_from_checkpoint"] = str(resume_from_checkpoint)
        if use_fp16:
            extra_kwargs["fp16"] = True
            extra_kwargs["bf16"] = False
        if val_inputs:
            extra_kwargs[eval_strategy_kwarg] = "steps"
            extra_kwargs["eval_steps"] = eval_steps
            extra_kwargs["save_strategy"] = "steps"
            extra_kwargs["save_steps"] = eval_steps
            if early_stopping_patience is not None:
                extra_kwargs["load_best_model_at_end"] = True
                extra_kwargs["metric_for_best_model"] = "eval_loss"

        cb_list = list(callbacks)
        if early_stopping_patience is not None and val_inputs:
            try:
                from transformers import EarlyStoppingCallback

                cb_list.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))
            except ImportError:
                pass

        safe_extra, safe_callbacks = _filter_fit_kwargs(pipeline, extra_kwargs, cb_list)

        try:
            call_kwargs: Dict[str, Any] = {
                "inputs": train_inputs,
                "prediction_length": prediction_length,
                "validation_inputs": val_inputs if val_inputs else None,
                "finetune_mode": "lora",
                "lora_config": lora_config,
                "context_length": context_length,
                "batch_size": cur_bs,
                "learning_rate": learning_rate,
                "num_steps": num_steps,
                "output_dir": str(output_dir),
                "finetuned_ckpt_name": finetuned_ckpt_name,
                **safe_extra,
            }
            if safe_callbacks is not None or "callbacks" in inspect.signature(pipeline.fit).parameters:
                call_kwargs["callbacks"] = safe_callbacks

            ft_pipe = pipeline.fit(**call_kwargs)
            return ft_pipe, cur_bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                last_exc = exc
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                cur_bs = max(1, cur_bs // 2)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Chronos-2 LoRA fit failed unexpectedly.")


# ============================================================
# 4. PHASE 5 TINY SMOKE TEST & FULL TRAINING PIPELINE
# ============================================================

def run_chronos_lora_smoke_test(
    pipeline: Optional[Any] = None,
    runtime_meta: Optional[Dict[str, Any]] = None,
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    context_length: int = 512,
    num_steps: int = 4,
    batch_size: int = 2,
    learning_rate: float = 1e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    use_fp16: bool = True,
    allow_cpu: bool = False,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    checkpoint_dir: Optional[Path] = None,
    pipeline_loader_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Execute Step 7B-1 Phase 5 Tiny Smoke Test (NOT full training):
    1. Build & validate strictly leak-free `Train_Fit` / `Train_Val` splits.
    2. Inspect `Chronos2Pipeline.fit` & module layers.
    3. Run `num_steps=4`, `batch_size=2` LoRA optimization strictly on `Train_Fit`.
    4. Assert trainable LoRA parameters > 0 and non-zero optimizer weight change.
    5. Run validation forecast on `Train_Val` and assert ordered `Q10..Q90`.
    6. Verify checkpoint save & reload round-trip equivalence + log peak GPU VRAM.
    """
    print("[1/5] Building & verifying leak-free Step 7B-1 four-way partitions...")
    partitions = build_four_way_partitions()
    train_inputs, val_inputs, corpus_df = build_chronos_training_corpus(
        partitions, prediction_length=prediction_length, use_observed_only_targets=True
    )
    split_checks = validate_finetuning_splits(partitions, corpus_df)
    if not bool(split_checks["Passed"].all()):
        raise AssertionError(f"Split leakage validation failed:\n{split_checks}")

    print("[2/5] Loading pretrained Chronos-2 base pipeline & inspecting fit/PEFT API...")
    if pipeline is None:
        pipeline, runtime_meta = load_chronos_model(checkpoint_id=CHRONOS_CHECKPOINT, allow_cpu=allow_cpu)
    elif runtime_meta is None:
        runtime_meta = {"checkpoint": CHRONOS_CHECKPOINT, "device": "cuda:0"}

    api_info = inspect_chronos_finetune_api(pipeline)
    if pipeline_loader_cls is None:
        from chronos import Chronos2Pipeline

        pipeline_loader_cls = Chronos2Pipeline

    eval_kwarg = api_info.get("eval_strategy_kwarg") or "eval_strategy"
    device_str = str(runtime_meta.get("device", "cpu"))
    use_fp16_effective = bool(use_fp16 and "cuda" in device_str.lower())

    print("[3/5] Running tiny LoRA smoke test (num_steps=4, batch_size=2, Train_Fit ONLY)...")
    _set_training_seeds(seed)
    pre_snaps = _snapshot_target_weights(pipeline, DEFAULT_CHRONOS_LORA_TARGET_MODULES)
    pre_frozen = _snapshot_frozen_weights(pipeline, DEFAULT_CHRONOS_LORA_TARGET_MODULES)

    # Pre-fit smoke sample on a single Train_Val task
    val_eval_tasks = build_train_val_observed_eval_tasks(partitions)
    smoke_eval_task = next(t for t in val_eval_tasks if t["well"] == "USA")
    smoke_ctx = smoke_eval_task["context_values"][None, None, :]
    pre_q, _ = pipeline.predict_quantiles(
        inputs=smoke_ctx,
        prediction_length=prediction_length,
        quantile_levels=list(QUANTILE_LEVELS),
    )
    pre_q_np = pre_q[0].detach().cpu().numpy()[0] if hasattr(pre_q[0], "detach") else np.asarray(pre_q[0])[0]

    audit_state: Dict[str, Any] = {"loss_history": []}
    cb = _build_audit_callback(audit_state)
    lora_cfg = _build_lora_config(lora_r=lora_r, lora_alpha=lora_alpha)

    try:
        import torch

        if torch.cuda.is_available() and "cuda" in device_str.lower():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    tmp_ctx_mgr = None
    if checkpoint_dir is None:
        tmp_ctx_mgr = tempfile.TemporaryDirectory()
        out_dir = Path(tmp_ctx_mgr.name)
    else:
        out_dir = Path(checkpoint_dir)
        ensure_directories([out_dir])

    ckpt_name = "smoke_lora_ckpt"
    try:
        t0 = time.perf_counter()
        ft_pipeline, used_bs = _fit_with_oom_backoff(
            pipeline=pipeline,
            train_inputs=train_inputs,
            val_inputs=val_inputs,
            prediction_length=prediction_length,
            context_length=context_length,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_steps=num_steps,
            lora_config=lora_cfg,
            output_dir=out_dir,
            finetuned_ckpt_name=ckpt_name,
            use_fp16=use_fp16_effective,
            eval_steps=max(1, num_steps // 2),
            early_stopping_patience=None,
            seed=seed,
            callbacks=[cb] if cb is not None else [],
            eval_strategy_kwarg=eval_kwarg,
        )
        train_sec = round(time.perf_counter() - t0, 2)

        peak_vram_mb = np.nan
        try:
            import torch

            if torch.cuda.is_available() and "cuda" in device_str.lower():
                peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 1)
        except ImportError:
            pass

        print("[4/5] Verifying trainable LoRA parameters, weight deltas & Train_Val Q10..Q90...")
        max_w_delta, changed_tensors = _compute_weight_deltas(
            pre_snaps, ft_pipeline, DEFAULT_CHRONOS_LORA_TARGET_MODULES
        )
        max_frozen_delta, checked_frozen = _compute_frozen_deltas(pre_frozen, ft_pipeline)
        frozen_unchanged = bool(max_frozen_delta <= 1e-6)

        post_eval_pipe = ft_pipeline
        if hasattr(getattr(ft_pipeline, "model", None), "merge_and_unload"):
            import copy
            from chronos import Chronos2Pipeline as _C2P

            merged_m = copy.deepcopy(ft_pipeline.model).merge_and_unload()
            merged_m.eval()
            post_eval_pipe = _C2P(model=merged_m)

        post_q, _ = post_eval_pipe.predict_quantiles(
            inputs=smoke_ctx,
            prediction_length=prediction_length,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        post_q_np = post_q[0].detach().cpu().numpy()[0] if hasattr(post_q[0], "detach") else np.asarray(post_q[0])[0]
        pred_delta = float(np.max(np.abs(post_q_np - pre_q_np)))
        quantiles_finite = bool(np.isfinite(post_q_np).all())
        quantiles_monotonic = bool(np.all(np.diff(post_q_np, axis=1) >= -1e-6))

        print("[5/5] Verifying saved checkpoint reload integrity...")
        saved_ckpt_path = out_dir / ckpt_name
        if not saved_ckpt_path.exists():
            # Some Chronos2Pipeline builds save directly to out_dir
            saved_ckpt_path = out_dir

        device_map_val = "cuda" if "cuda" in device_str.lower() else "cpu"
        reloaded_pipe = pipeline_loader_cls.from_pretrained(str(saved_ckpt_path), device_map=device_map_val)
        reloaded_q, _ = reloaded_pipe.predict_quantiles(
            inputs=smoke_ctx,
            prediction_length=prediction_length,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        reloaded_q_np = (
            reloaded_q[0].detach().cpu().numpy()[0]
            if hasattr(reloaded_q[0], "detach")
            else np.asarray(reloaded_q[0])[0]
        )
        reload_max_diff = float(np.max(np.abs(reloaded_q_np - post_q_np)))

        trainable_params = int(audit_state.get("trainable_params", 0))
        weights_updated = bool(max_w_delta > 1e-8 or changed_tensors > 0 or pred_delta > 1e-8)

        smoke_checks = pd.DataFrame(
            [
                {
                    "Check_Name": "Trainable_LoRA_Parameters_Exist",
                    "Passed": trainable_params > 0,
                    "Detail": f"trainable={trainable_params}, total={audit_state.get('total_params', 0)}, pct={audit_state.get('trainable_pct', 0.0)}%",
                },
                {
                    "Check_Name": "Optimizer_Weight_Update_Verified",
                    "Passed": weights_updated,
                    "Detail": f"max_weight_delta={max_w_delta:.3e}, changed_tensors={changed_tensors}, max_pred_delta={pred_delta:.3e}",
                },
                {
                    "Check_Name": "Frozen_Base_Weights_Unchanged",
                    "Passed": frozen_unchanged,
                    "Detail": f"checked_frozen_tensors={checked_frozen}, max_frozen_delta={max_frozen_delta:.3e}",
                },
                {
                    "Check_Name": "Train_Val_Evaluation_Ran",
                    "Passed": any("eval_loss" in row for row in audit_state.get("loss_history", [])),
                    "Detail": f"log_entries={len(audit_state.get('loss_history', []))}",
                },
                {
                    "Check_Name": "Quantile_Q10_Q90_Finite_And_Ordered",
                    "Passed": bool(quantiles_finite and quantiles_monotonic),
                    "Detail": f"shape={post_q_np.shape}, finite={quantiles_finite}, monotonic={quantiles_monotonic}",
                },
                {
                    "Check_Name": "Checkpoint_Save_Reload_Equivalent",
                    "Passed": bool(reload_max_diff <= 1e-4),
                    "Detail": f"ckpt_path={saved_ckpt_path}, max_reload_diff={reload_max_diff:.3e}",
                },
            ]
        )
        smoke_checks["Status"] = np.where(smoke_checks["Passed"], "PASS", "FAIL")

        return {
            "api_info": api_info,
            "split_checks": split_checks,
            "smoke_checks": smoke_checks,
            "loss_history": pd.DataFrame(audit_state.get("loss_history", [])),
            "runtime_summary": {
                "checkpoint": CHRONOS_CHECKPOINT,
                "device": device_str,
                "used_batch_size": used_bs,
                "num_steps": num_steps,
                "prediction_length": prediction_length,
                "context_length": context_length,
                "train_seconds": train_sec,
                "peak_vram_mb": peak_vram_mb,
                "trainable_params": trainable_params,
                "total_params": audit_state.get("total_params", 0),
                "max_weight_delta": max_w_delta,
                "max_pred_delta": pred_delta,
                "reload_max_diff": reload_max_diff,
            },
            "sample_quantiles": post_q_np,
            "finetuned_pipeline": ft_pipeline,
        }
    finally:
        if tmp_ctx_mgr is not None:
            tmp_ctx_mgr.cleanup()


def train_chronos_global_lora(
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    context_length: int = 1024,
    num_steps: int = 400,
    batch_size: int = 4,
    learning_rate: float = 1e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    early_stopping_patience: int = 5,
    eval_steps: int = 25,
    use_fp16: bool = True,
    allow_cpu: bool = False,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    checkpoint_dir: Path = PATHS.root / "models" / "step07" / "chronos2_global_lora",
    pipeline: Optional[Any] = None,
    runtime_meta: Optional[Dict[str, Any]] = None,
    pipeline_loader_cls: Optional[Any] = None,
    overwrite_existing: bool = False,
    auto_resume: bool = True,
) -> Dict[str, Any]:
    """
    Step 7C Full Global LoRA Fine-Tuning Workflow:
    - Uses all 5 wells via `Train_Fit` exclusively for gradient updates.
    - Uses `Train_Val` strictly for validation & `EarlyStoppingCallback`.
    - Keeps `Val_Conformal` and `Test` completely untouched.
    - Uses LoRA (`r=8`, `lora_alpha=16`), `prediction_length=365`, `seed=42`, and
      OOM batch-halving backoff starting from a conservative batch size.
    - Saves best checkpoint, final adapter, training/validation histories,
      config, execution log, GPU memory report, and Section 6 verification checks
      under `models/step07/chronos2_global_lora/`.
    """
    started_utc = datetime.now(timezone.utc).isoformat()
    t_start = time.perf_counter()

    partitions = build_four_way_partitions()
    train_inputs, val_inputs, corpus_df = build_chronos_training_corpus(
        partitions, prediction_length=prediction_length, use_observed_only_targets=True
    )
    split_checks = validate_finetuning_splits(partitions, corpus_df)
    if not bool(split_checks["Passed"].all()):
        raise AssertionError(f"Split leakage validation failed:\n{split_checks}")

    train_wells = sorted(corpus_df.loc[corpus_df["Split"] == "Train_Fit", "Well"].unique().tolist())
    all_wells_ok = set(train_wells) == set(DATA_CONFIG.wells)
    if not all_wells_ok:
        raise AssertionError(f"Not all 5 wells represented in Train_Fit corpus: {train_wells}")

    if pipeline is None:
        pipeline, runtime_meta = load_chronos_model(checkpoint_id=CHRONOS_CHECKPOINT, allow_cpu=allow_cpu)
    elif runtime_meta is None:
        runtime_meta = {"checkpoint": CHRONOS_CHECKPOINT, "device": "cuda:0"}

    api_info = inspect_chronos_finetune_api(pipeline)
    if pipeline_loader_cls is None:
        from chronos import Chronos2Pipeline

        pipeline_loader_cls = Chronos2Pipeline

    eval_kwarg = api_info.get("eval_strategy_kwarg") or "eval_strategy"
    device_str = str(runtime_meta.get("device", "cpu"))
    use_fp16_effective = bool(use_fp16 and "cuda" in device_str.lower())

    _set_training_seeds(seed)
    checkpoint_dir = Path(checkpoint_dir)
    ensure_directories([checkpoint_dir, PATHS.results_logs])

    best_ckpt_name = "best_lora_checkpoint"
    final_adapter_dir = checkpoint_dir / "final_lora_adapter"

    # Protect valid completed checkpoints against silent overwrite
    existing_checks_p = checkpoint_dir / "validation_checks.csv"
    existing_exec_p = checkpoint_dir / "execution_log.json"
    if (
        (checkpoint_dir / best_ckpt_name).exists()
        and final_adapter_dir.exists()
        and existing_checks_p.exists()
        and existing_exec_p.exists()
        and not overwrite_existing
    ):
        existing_chk = pd.read_csv(existing_checks_p)
        if not existing_chk.empty and bool(existing_chk["Passed"].all()):
            raise FileExistsError(
                f"Verified Chronos-2 LoRA checkpoint already exists at {checkpoint_dir}. "
                "Refusing to silently overwrite a valid checkpoint (pass overwrite_existing=True only to retrain intentionally)."
            )

    # Detect interrupted Trainer checkpoint-* directory for safe Colab disconnect recovery
    resume_ckpt_str: Optional[str] = None
    if auto_resume:
        ckpt_candidates = sorted(
            [p for p in checkpoint_dir.glob("checkpoint-*") if p.is_dir()],
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpt_candidates:
            resume_ckpt_str = str(ckpt_candidates[-1])
            print(f"[RESUME] Detected intermediate Colab checkpoint: {resume_ckpt_str}")

    pre_snaps = _snapshot_target_weights(pipeline, DEFAULT_CHRONOS_LORA_TARGET_MODULES)
    pre_frozen = _snapshot_frozen_weights(pipeline, DEFAULT_CHRONOS_LORA_TARGET_MODULES)
    val_eval_tasks = build_train_val_observed_eval_tasks(partitions)
    probe_task = next(t for t in val_eval_tasks if t["well"] == "USA")
    probe_ctx = probe_task["context_values"][None, None, :]
    pre_q, _ = pipeline.predict_quantiles(
        inputs=probe_ctx,
        prediction_length=prediction_length,
        quantile_levels=list(QUANTILE_LEVELS),
    )
    pre_q_np = pre_q[0].detach().cpu().numpy()[0] if hasattr(pre_q[0], "detach") else np.asarray(pre_q[0])[0]

    audit_state: Dict[str, Any] = {"loss_history": []}
    cb = _build_audit_callback(audit_state)
    lora_cfg = _build_lora_config(lora_r=lora_r, lora_alpha=lora_alpha)

    try:
        import torch

        if torch.cuda.is_available() and "cuda" in device_str.lower():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    try:
        t_fit0 = time.perf_counter()
        ft_pipe, used_bs = _fit_with_oom_backoff(
            pipeline=pipeline,
            train_inputs=train_inputs,
            val_inputs=val_inputs,
            prediction_length=prediction_length,
            context_length=context_length,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_steps=num_steps,
            lora_config=lora_cfg,
            output_dir=checkpoint_dir,
            finetuned_ckpt_name=best_ckpt_name,
            use_fp16=use_fp16_effective,
            eval_steps=eval_steps,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
            callbacks=[cb] if cb is not None else [],
            eval_strategy_kwarg=eval_kwarg,
            resume_from_checkpoint=resume_ckpt_str,
        )
        train_sec = round(time.perf_counter() - t_fit0, 2)
        oom_retries = int(max(0, round(math.log2(max(1, batch_size) / max(1, used_bs)))))

        # GPU memory report
        peak_allocated_mb = None
        peak_reserved_mb = None
        vram_total_mb = runtime_meta.get("vram_total_mb")
        try:
            import torch

            if torch.cuda.is_available() and "cuda" in device_str.lower():
                peak_allocated_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
                peak_reserved_mb = round(float(torch.cuda.max_memory_reserved()) / (1024.0 ** 2), 2)
                vram_total_mb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 2), 2)
        except ImportError:
            pass

        # Guarantee saved best_lora_checkpoint & explicit final_lora_adapter directory
        best_ckpt_path = checkpoint_dir / best_ckpt_name
        if not best_ckpt_path.exists():
            ensure_directories([best_ckpt_path])
            if hasattr(ft_pipe, "save_pretrained"):
                ft_pipe.save_pretrained(str(best_ckpt_path))
            elif hasattr(getattr(ft_pipe, "model", None), "save_pretrained"):
                ft_pipe.model.save_pretrained(str(best_ckpt_path))

        ensure_directories([final_adapter_dir])
        if hasattr(getattr(ft_pipe, "model", None), "save_pretrained"):
            ft_pipe.model.save_pretrained(str(final_adapter_dir))
        elif hasattr(ft_pipe, "save_pretrained"):
            ft_pipe.save_pretrained(str(final_adapter_dir))
        else:
            with open(final_adapter_dir / "adapter_metadata.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "note": "Pipeline model did not expose standalone save_pretrained(); see best_lora_checkpoint.",
                        "best_checkpoint": str(best_ckpt_path),
                    },
                    f,
                    indent=2,
                )

        # Weight-update, frozen-base invariance & post-fit quantile checks
        max_w_delta, changed_tensors = _compute_weight_deltas(
            pre_snaps, ft_pipe, DEFAULT_CHRONOS_LORA_TARGET_MODULES
        )
        max_frozen_delta, checked_frozen = _compute_frozen_deltas(pre_frozen, ft_pipe)
        frozen_unchanged = bool(max_frozen_delta <= 1e-6)
        post_eval_pipe = ft_pipe
        if hasattr(getattr(ft_pipe, "model", None), "merge_and_unload"):
            import copy
            from chronos import Chronos2Pipeline as _C2P

            merged_m = copy.deepcopy(ft_pipe.model).merge_and_unload()
            merged_m.eval()
            post_eval_pipe = _C2P(model=merged_m)

        post_q, _ = post_eval_pipe.predict_quantiles(
            inputs=probe_ctx,
            prediction_length=prediction_length,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        post_q_np = post_q[0].detach().cpu().numpy()[0] if hasattr(post_q[0], "detach") else np.asarray(post_q[0])[0]
        pred_delta = float(np.max(np.abs(post_q_np - pre_q_np)))
        quantiles_finite = bool(np.isfinite(post_q_np).all())
        quantiles_monotonic = bool(np.all(np.diff(post_q_np, axis=1) >= -1e-6))

        # Verify checkpoint reload works cleanly
        t_reload0 = time.perf_counter()
        device_map_val = "cuda" if "cuda" in device_str.lower() else "cpu"
        reloaded_pipe = pipeline_loader_cls.from_pretrained(str(best_ckpt_path), device_map=device_map_val)
        reloaded_q, _ = reloaded_pipe.predict_quantiles(
            inputs=probe_ctx,
            prediction_length=prediction_length,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        reloaded_q_np = (
            reloaded_q[0].detach().cpu().numpy()[0]
            if hasattr(reloaded_q[0], "detach")
            else np.asarray(reloaded_q[0])[0]
        )
        reload_sec = round(time.perf_counter() - t_reload0, 2)
        reload_max_diff = float(np.max(np.abs(reloaded_q_np - post_q_np)))

        # Separate Training & Validation histories cleanly
        raw_loss_df = pd.DataFrame(audit_state.get("loss_history", []))
        train_hist_df = (
            raw_loss_df[raw_loss_df["loss"].notna()].copy().reset_index(drop=True)
            if not raw_loss_df.empty and "loss" in raw_loss_df.columns
            else pd.DataFrame(columns=["step", "loss"])
        )
        val_hist_df = (
            raw_loss_df[raw_loss_df["eval_loss"].notna()].copy().reset_index(drop=True)
            if not raw_loss_df.empty and "eval_loss" in raw_loss_df.columns
            else pd.DataFrame(columns=["step", "eval_loss"])
        )
        histories_complete = bool(not train_hist_df.empty and not val_hist_df.empty)

        trainable_params = int(audit_state.get("trainable_params", 0))
        weights_updated = bool(max_w_delta > 1e-8 or changed_tensors > 0 or pred_delta > 1e-8)
        reload_ok = bool(reload_max_diff <= 1e-4)
        final_adapter_files = [p for p in final_adapter_dir.rglob("*") if p.is_file()]
        final_adapter_ok = bool(final_adapter_dir.exists() and len(final_adapter_files) > 0)
        test_pred_files = list(PATHS.results_tables.glob("step07*_predictions*")) + list(
            PATHS.results_predictions.glob("step07*test*")
        )

        verification_checks = pd.DataFrame(
            [
                {
                    "Check_Name": "All_Five_Wells_Represented_In_Train_Fit",
                    "Passed": all_wells_ok,
                    "Detail": f"wells={train_wells}",
                },
                {
                    "Check_Name": "Zero_Conformal_Or_Test_Contamination",
                    "Passed": bool(split_checks["Passed"].all()),
                    "Detail": f"split_checks_passed={int(split_checks['Passed'].sum())}/{len(split_checks)}",
                },
                {
                    "Check_Name": "Trainable_LoRA_Parameters_Exist",
                    "Passed": trainable_params > 0,
                    "Detail": f"trainable={trainable_params}, total={audit_state.get('total_params', 0)}, pct={audit_state.get('trainable_pct', 0.0)}%",
                },
                {
                    "Check_Name": "Optimizer_Weight_Update_Verified",
                    "Passed": weights_updated,
                    "Detail": f"max_weight_delta={max_w_delta:.3e}, changed_tensors={changed_tensors}, max_pred_delta={pred_delta:.3e}",
                },
                {
                    "Check_Name": "Frozen_Base_Weights_Unchanged",
                    "Passed": frozen_unchanged,
                    "Detail": f"checked_frozen_tensors={checked_frozen}, max_frozen_delta={max_frozen_delta:.3e}",
                },
                {
                    "Check_Name": "Training_And_Validation_Histories_Complete",
                    "Passed": histories_complete,
                    "Detail": f"train_rows={len(train_hist_df)}, val_rows={len(val_hist_df)}",
                },
                {
                    "Check_Name": "Checkpoint_Reload_Equivalent",
                    "Passed": reload_ok,
                    "Detail": f"ckpt={best_ckpt_path}, reload_max_diff={reload_max_diff:.3e}",
                },
                {
                    "Check_Name": "Final_Adapter_And_Base_Model_Identified",
                    "Passed": final_adapter_ok,
                    "Detail": f"base={CHRONOS_CHECKPOINT}, adapter_files={[p.name for p in final_adapter_files]}",
                },
                {
                    "Check_Name": "Quantile_Q10_Q90_Finite_And_Ordered",
                    "Passed": bool(quantiles_finite and quantiles_monotonic),
                    "Detail": f"shape={post_q_np.shape}, finite={quantiles_finite}, monotonic={quantiles_monotonic}",
                },
                {
                    "Check_Name": "Zero_Test_Predictions_Generated",
                    "Passed": len(test_pred_files) == 0,
                    "Detail": f"step07 test predictions on disk={len(test_pred_files)}",
                },
            ]
        )
        verification_checks["Status"] = np.where(verification_checks["Passed"], "PASS", "FAIL")

        # Save all Step 7C Section 5 deliverables inside checkpoint_dir
        train_hist_df.to_csv(checkpoint_dir / "training_history.csv", index=False)
        val_hist_df.to_csv(checkpoint_dir / "validation_history.csv", index=False)
        verification_checks.to_csv(checkpoint_dir / "validation_checks.csv", index=False)
        if not raw_loss_df.empty:
            raw_loss_df.to_csv(PATHS.results_logs / "step07_chronos_lora_loss_history.csv", index=False)

        bf16_active = False
        try:
            import torch as _t

            bf16_active = bool((not use_fp16_effective) and _t.cuda.is_available() and _t.cuda.get_device_capability(0)[0] >= 8)
        except Exception:
            bf16_active = False

        training_config = {
            "step": "Step 7C — Chronos-2 Global LoRA Fine-Tuning",
            "checkpoint": CHRONOS_CHECKPOINT,
            "finetune_mode": "lora",
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.05,
            "target_modules": list(DEFAULT_CHRONOS_LORA_TARGET_MODULES),
            "prediction_length": prediction_length,
            "context_length": context_length,
            "requested_batch_size": batch_size,
            "used_batch_size": used_bs,
            "gradient_accumulation_steps": 1,
            "oom_retries": oom_retries,
            "optimizer": "adamw_torch_fused",
            "lr_scheduler_type": "linear",
            "weight_decay": 0.0,
            "learning_rate": learning_rate,
            "num_steps": num_steps,
            "eval_steps": eval_steps,
            "early_stopping_patience": early_stopping_patience,
            "use_fp16": use_fp16_effective,
            "bf16_enabled": bf16_active,
            "precision_mode": "fp16" if use_fp16_effective else ("bf16" if bf16_active else "fp32"),
            "seed": seed,
            "wells_included": train_wells,
            "package_versions": {
                "chronos_forecasting": api_info.get("package_version"),
                "transformers": api_info.get("transformers_version"),
                "peft": api_info.get("peft_version"),
                "torch": api_info.get("torch_version"),
            },
        }
        with open(checkpoint_dir / "training_config.json", "w", encoding="utf-8") as f:
            json.dump(training_config, f, indent=2)

        gpu_report = {
            "device": device_str,
            "gpu_name": runtime_meta.get("gpu_name", "N/A"),
            "vram_total_mb": vram_total_mb,
            "peak_allocated_vram_mb": peak_allocated_mb,
            "peak_reserved_vram_mb": peak_reserved_mb,
            "fp16_enabled": use_fp16_effective,
            "bf16_enabled": bf16_active,
            "precision_mode": "fp16" if use_fp16_effective else ("bf16" if bf16_active else "fp32"),
            "requested_batch_size": batch_size,
            "used_batch_size": used_bs,
            "oom_retries": oom_retries,
        }
        with open(checkpoint_dir / "gpu_memory_report.json", "w", encoding="utf-8") as f:
            json.dump(gpu_report, f, indent=2)
        pd.DataFrame([gpu_report]).to_csv(checkpoint_dir / "gpu_memory_report.csv", index=False)

        finished_utc = datetime.now(timezone.utc).isoformat()
        total_sec = round(time.perf_counter() - t_start, 2)
        best_val_loss = float(val_hist_df["eval_loss"].min()) if not val_hist_df.empty else np.nan
        final_train_loss = float(train_hist_df["loss"].iloc[-1]) if not train_hist_df.empty else np.nan

        exec_log = {
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "total_seconds": total_sec,
            "train_seconds": train_sec,
            "reload_seconds": reload_sec,
            "device": device_str,
            "used_batch_size": used_bs,
            "oom_retries": oom_retries,
            "trainable_params": trainable_params,
            "total_params": int(audit_state.get("total_params", 0)),
            "trainable_pct": float(audit_state.get("trainable_pct", 0.0)),
            "final_train_loss": final_train_loss,
            "best_val_loss": best_val_loss,
            "max_weight_delta": max_w_delta,
            "changed_tensors": changed_tensors,
            "max_pred_delta": pred_delta,
            "reload_max_diff": reload_max_diff,
            "wells_count": len(train_wells),
            "best_checkpoint_path": str(best_ckpt_path),
            "final_adapter_path": str(final_adapter_dir),
            "all_verification_checks_passed": bool(verification_checks["Passed"].all()),
        }
        pd.DataFrame([exec_log]).to_csv(checkpoint_dir / "execution_log.csv", index=False)
        with open(checkpoint_dir / "execution_log.json", "w", encoding="utf-8") as f:
            json.dump(exec_log, f, indent=2)

        return {
            "finetuned_pipeline": ft_pipe,
            "reloaded_pipeline": reloaded_pipe,
            "checkpoint_dir": checkpoint_dir,
            "checkpoint_path": best_ckpt_path,
            "final_adapter_path": final_adapter_dir,
            "used_batch_size": used_bs,
            "training_config": training_config,
            "training_history": train_hist_df,
            "validation_history": val_hist_df,
            "loss_history": raw_loss_df,
            "gpu_memory_report": gpu_report,
            "execution_log": exec_log,
            "verification_checks": verification_checks,
            "split_checks": split_checks,
            "audit_state": audit_state,
            "runtime_meta": runtime_meta,
            "sample_trainval_quantiles": post_q_np,
        }
    except Exception as exc:
        err_path = PATHS.results_logs / "step07_chronos_lora_training_failures.json"
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump({"error": f"{type(exc).__name__}: {exc}"}, f, indent=2)
        raise


if __name__ == "__main__":
    api = inspect_chronos_finetune_api(pipeline=None)
    print("=" * 68)
    print("CHRONOS-2 GLOBAL LORA API READINESS CHECK")
    print("=" * 68)
    for k, v in api.items():
        print(f"  {k:28s}: {v}")
    if not api["fit_available"] or api["peft_version"] == "NOT_INSTALLED":
        print("\n[INFO] Chronos-2 / PEFT dependencies not installed locally.")
        print("       Run `notebooks/10_Chronos2_FineTuning.ipynb` on Google Colab GPU")
        print("       to execute Phase 3 API audit and Phase 5 LoRA smoke test.")
        sys.exit(0)
    print("\n[READY] Dependencies detected. Use `notebooks/10_Chronos2_FineTuning.ipynb` for smoke test.")

"""Isolated Chronos-2 Zero-Shot inference worker (in-process or `.envs/chronos` subprocess CLI).

Never imports Streamlit and never generates simulated predictions.
Supports CPU and CUDA execution with native NaN gap masking and raw Q10..Q90 outputs.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CHRONOS_CHECKPOINT: str = "amazon/chronos-2"
QUANTILE_LEVELS: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
QUANTILE_COLUMNS: Tuple[str, ...] = tuple(f"Q{int(round(q * 100))}" for q in QUANTILE_LEVELS)


def get_process_memory_mb() -> Dict[str, Optional[float]]:
    """Return current and peak resident process memory (MB) cleanly across Windows/POSIX."""
    if os.name == "nt":
        try:
            class _MEM(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_MEM),
                wintypes.DWORD,
            ]
            mem = _MEM()
            mem.cb = ctypes.sizeof(mem)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(mem), mem.cb):
                return {
                    "working_set_mb": round(mem.WorkingSetSize / 1048576.0, 2),
                    "peak_working_set_mb": round(mem.PeakWorkingSetSize / 1048576.0, 2),
                }
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            status_path = Path("/proc/self/status")
            if status_path.exists():
                rss_kb = None
                hwm_kb = None
                for line in status_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("VmRSS:"):
                        rss_kb = float(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm_kb = float(line.split()[1])
                return {
                    "working_set_mb": round(rss_kb / 1024.0, 2) if rss_kb is not None else None,
                    "peak_working_set_mb": round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None,
                }
        except Exception:  # noqa: BLE001
            pass
    return {"working_set_mb": None, "peak_working_set_mb": None}


def _safe_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def _has_local_hf_snapshot(repo_id: str) -> bool:
    slug = f"models--{repo_id.replace('/', '--')}"
    hub_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snapshots_dir = hub_dir / slug / "snapshots"
    return snapshots_dir.exists() and any(snapshots_dir.iterdir())


def load_chronos_pipeline(
    checkpoint_id: str = CHRONOS_CHECKPOINT,
    prefer_gpu: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load `Chronos2Pipeline` without silently hiding dependency gaps.
    Uses `local_files_only=True` first when cached locally so offline environments do not hang on retries.
    """
    has_snapshot = _has_local_hf_snapshot(checkpoint_id)
    if has_snapshot:
        # Must be set before importing transformers/chronos so offline constant is respected cleanly.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from chronos import Chronos2Pipeline

    cuda_ok = bool(prefer_gpu and torch.cuda.is_available())
    device_map = "cuda" if cuda_ok else "cpu"

    load_kwargs: Dict[str, Any] = {"device_map": device_map}
    # On CPU-only Linux containers (e.g., Streamlit Community Cloud), load weights in bfloat16
    # to halve model RAM footprint while keeping numerical parity cleanly within memory limits.
    if device_map == "cpu" and os.name != "nt":
        load_kwargs["dtype"] = torch.bfloat16

    t_load0 = time.perf_counter()
    if has_snapshot:
        try:
            pipeline = Chronos2Pipeline.from_pretrained(
                checkpoint_id,
                local_files_only=True,
                **load_kwargs,
            )
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            try:
                pipeline = Chronos2Pipeline.from_pretrained(checkpoint_id, **load_kwargs)
            except Exception:
                pipeline = Chronos2Pipeline.from_pretrained(checkpoint_id, device_map=device_map)
    else:
        try:
            pipeline = Chronos2Pipeline.from_pretrained(checkpoint_id, **load_kwargs)
        except Exception:
            pipeline = Chronos2Pipeline.from_pretrained(checkpoint_id, device_map=device_map)

    load_seconds = round(time.perf_counter() - t_load0, 3)

    actual_device = device_map
    model_obj = getattr(pipeline, "model", None)
    if model_obj is not None and hasattr(model_obj, "parameters"):
        try:
            actual_device = str(next(model_obj.parameters()).device)
        except StopIteration:
            pass

    gpu_name = str(torch.cuda.get_device_name(0)) if ("cuda" in actual_device and torch.cuda.is_available()) else "N/A"
    mem_after_load = get_process_memory_mb()

    meta: Dict[str, Any] = {
        "checkpoint": checkpoint_id,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "chronos_version": _safe_pkg_version("chronos-forecasting"),
        "transformers_version": _safe_pkg_version("transformers"),
        "device": actual_device,
        "gpu_name": gpu_name,
        "load_seconds": load_seconds,
        "memory_after_load_mb": mem_after_load,
    }
    return pipeline, meta


def execute_chronos_tasks(
    pipeline: Any,
    tasks: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Execute a list of `{task_id, context_values, prediction_length}` dicts on a loaded
    `Chronos2Pipeline`. Preserves internal NaNs and returns raw `Q10..Q90` + `Q50` median.
    """
    results: List[Dict[str, Any]] = []
    for task in tasks:
        task_id = str(task["task_id"])
        ctx_arr = np.asarray(task["context_values"], dtype=np.float32)
        pred_len = int(task["prediction_length"])

        if ctx_arr.ndim != 1 or len(ctx_arr) < 2:
            raise ValueError(f"Task `{task_id}` must have 1D context of length >= 2 (got {ctx_arr.shape}).")
        if int(np.isfinite(ctx_arr).sum()) < 2:
            raise ValueError(f"Task `{task_id}` contains fewer than 2 finite numeric context observations.")
        if pred_len < 1:
            raise ValueError(f"Task `{task_id}` invalid prediction_length={pred_len}.")

        input_3d = ctx_arr[None, None, :]
        t0 = time.perf_counter()
        q_list, m_list = pipeline.predict_quantiles(
            inputs=input_3d,
            prediction_length=pred_len,
            quantile_levels=list(QUANTILE_LEVELS),
        )
        inf_sec = round(time.perf_counter() - t0, 4)

        q_arr = q_list[0].detach().cpu().numpy()[0] if hasattr(q_list[0], "detach") else np.asarray(q_list[0])[0]
        m_arr = m_list[0].detach().cpu().numpy()[0] if hasattr(m_list[0], "detach") else np.asarray(m_list[0])[0]

        q_arr = np.asarray(q_arr, dtype=float)
        m_arr = np.asarray(m_arr, dtype=float).reshape(-1)
        if q_arr.shape != (pred_len, len(QUANTILE_LEVELS)):
            raise RuntimeError(
                f"Unexpected quantile output shape {q_arr.shape}; expected ({pred_len}, {len(QUANTILE_LEVELS)})."
            )
        if not np.isfinite(q_arr).all() or not np.isfinite(m_arr).all():
            raise RuntimeError(f"Non-finite (NaN/Inf) output returned by Chronos-2 for task `{task_id}`.")

        crossing_steps = int(np.sum(np.any(np.diff(q_arr, axis=1) < -1e-6, axis=1)))
        results.append(
            {
                "task_id": task_id,
                "context_length": int(len(ctx_arr)),
                "context_nan_count": int(np.isnan(ctx_arr).sum()),
                "prediction_length": pred_len,
                "inference_seconds": inf_sec,
                "quantile_crossing_steps": crossing_steps,
                "q_matrix": q_arr.tolist(),
                "median": m_arr.tolist(),
            }
        )
    return results


def _cli_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Chronos-2 Zero-Shot worker CLI.")
    parser.add_argument("--input-json", required=True, help="Path to JSON payload describing inference tasks.")
    parser.add_argument("--output-json", required=True, help="Path where inference outputs/telemetry JSON is written.")
    args = parser.parse_args(argv)

    in_path = Path(args.input_json)
    out_path = Path(args.output_json)
    payload = json.loads(in_path.read_text(encoding="utf-8"))

    prefer_gpu = bool(payload.get("prefer_gpu", True))
    checkpoint_id = str(payload.get("checkpoint", CHRONOS_CHECKPOINT))
    tasks = list(payload.get("tasks", []))

    t_total0 = time.perf_counter()
    try:
        pipeline, meta = load_chronos_pipeline(checkpoint_id=checkpoint_id, prefer_gpu=prefer_gpu)
        task_results = execute_chronos_tasks(pipeline=pipeline, tasks=tasks)
        mem_end = get_process_memory_mb()
        response = {
            "ok": True,
            "error": None,
            "runtime_meta": {
                **meta,
                "total_wall_seconds": round(time.perf_counter() - t_total0, 3),
                "memory_after_inference_mb": mem_end,
            },
            "results": task_results,
        }
    except Exception as exc:  # noqa: BLE001
        response = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "runtime_meta": {
                "checkpoint": checkpoint_id,
                "python_version": platform.python_version(),
                "memory_on_error_mb": get_process_memory_mb(),
            },
            "results": [],
        }

    out_path.write_text(json.dumps(response), encoding="utf-8")
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())

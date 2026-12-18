"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: deep_learning_models.py

METHODOLOGY STEP:
Step 7B-2 — Local Deep Learning Benchmarks (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`)

PURPOSE:
Implements three independent pure-PyTorch quantile forecasting models—
`QuantileLSTM`, `QuantileNHiTS`, and `QuantileTFT`—trained causally on
`Train_Fit` groundwater sequences using `MaskedPinballLoss` (zero weight on
interpolated or missing targets), validated strictly on `Train_Val`, and
guaranteeing non-crossing `Q10..Q90` predictive quantiles for lead times up to
365 days.

WHY THIS FILE IS REQUIRED:
Establishes lightweight, domain-trained neural baselines alongside Step 5
statistical baselines and Step 6 / Step 7B-1 Foundation Models, while avoiding
external `pytorch-forecasting` / `lightning` dependency conflicts. Reuses
`src/evaluation/finetuning_splits.py` verbatim so `Val_Conformal` and `Test`
remain completely uncontaminated.

INPUTS:
- Four-way partitions & `Train_Fit`-only scalers from
  `src.evaluation.finetuning_splits`
- Target quantile grid from `src.evaluation.tsfm_evaluation` (`Q10..Q90`)

PROCESS:
1. Build per-well non-mixing causal sliding windows (`WellWindowDataset`) where
   input heads are scaled strictly with `Train_Fit` statistics and paired with
   observed indicators and known calendar day-of-year harmonics.
2. Mask multi-quantile pinball loss strictly to genuine `observed == True`
   target measurements (never optimizing Step 2 daily-grid interpolations).
3. Parameterize quantile outputs via cumulative `softplus` increments anchored at
   `Q50`, ensuring monotonic non-crossing `Q10 <= Q20 <= ... <= Q90`.
4. Provide checkpoint save/load, reproducible RNG seeds (`42`), CPU/CUDA
   support with OOM batch-size recovery, and a unified smoke-test suite
   (`run_dl_smoke_test`) prior to full training.

EXPECTED OUTPUTS:
- Verified model classes, `MaskedPinballLoss`, `WellWindowDataset`, save/load
  helpers, and smoke-test verification tables (`SMOKE_TEST_ONLY` — no full
  training or fabricated forecast metrics are produced by Step 7B-2).

EXECUTION ENVIRONMENT:
Primary: Google Colab GPU (`torch`) or local `.envs/timesfm` (`Python 3.11.9`,
`torch==2.11.0+cu128`, RTX 2050). Requires `torch` installed.

HOW TO RUN:
python -m src.models.deep_learning_models
(runs smoke tests across QuantileLSTM, QuantileNHiTS, and QuantileTFT)

IMPORTANT NOTES:
- Independent well histories are never concatenated into artificial continuous
  sequences.
- `Train_Fit` alone updates gradients; `Train_Val` alone governs validation
  checks & early stopping; `Val_Conformal` & `Test` stay completely unseen.

============================================================
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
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
    build_four_way_partitions,
    extract_contiguous_segments,
    validate_finetuning_splits,
)
from src.evaluation.tsfm_evaluation import QUANTILE_LEVELS

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


WELL_TO_IDX: Dict[str, int] = {w: idx for idx, w in enumerate(DATA_CONFIG.wells)}


# ============================================================
# 1. REPRODUCIBILITY & CONFIGURATION
# ============================================================

@dataclass
class DLModelConfig:
    """Shared training & architecture configuration across local DL benchmarks."""

    model_type: str
    context_length: int = 365
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days
    input_channels: int = 4  # [scaled_head_ffill, observed_flag, doy_sin, doy_cos]
    num_wells: int = len(DATA_CONFIG.wells)
    well_emb_dim: int = 8
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 60
    early_stopping_patience: int = 8
    stride_days: int = 7
    random_seed: int = EXPERIMENT_CONFIG.random_seed


def set_dl_seeds(seed: int = EXPERIMENT_CONFIG.random_seed) -> None:
    """Fix NumPy and PyTorch CPU/CUDA random seeds cleanly."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_dl_runtime() -> Dict[str, Any]:
    """Inspect active Python, PyTorch, CUDA, GPU name, and VRAM."""
    cuda_ok = bool(torch.cuda.is_available())
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device": "cuda:0" if cuda_ok else "cpu",
        "gpu_name": str(torch.cuda.get_device_name(0)) if cuda_ok else "N/A",
        "vram_total_mb": round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 2), 1)
        if cuda_ok
        else np.nan,
    }


# ============================================================
# 2. CAUSAL MULTI-WELL WINDOW DATASET (NO CROSS-WELL MIXING)
# ============================================================

def _causal_doy_harmonics(dates: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray]:
    """Compute cyclic seasonal `(sin, cos)` calendar features from day of year."""
    doy = dates.day_of_year.to_numpy(dtype=np.float32)
    angle = (2.0 * np.pi / 365.25) * doy
    return np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)


def _causal_ffill_1d(arr: np.ndarray) -> np.ndarray:
    """Forward-fill missing steps strictly causally (no future backward fill)."""
    s = pd.Series(arr, dtype=np.float32)
    filled = s.ffill().fillna(0.0)
    return filled.to_numpy(dtype=np.float32)


class WellWindowDataset(Dataset):
    """
    Causal sliding-window dataset extracted independently per well without
    concatenating separate well histories. Targets preserve `observed == True`
    masks strictly so interpolated or missing steps receive zero loss weight.
    """

    def __init__(
        self,
        partitions: Dict[str, WellPartition],
        split_name: str = "Train_Fit",
        context_length: int = 365,
        prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
        stride_days: int = 7,
    ) -> None:
        if split_name not in ("Train_Fit", "Train_Val"):
            raise ValueError(
                f"WellWindowDataset only permits 'Train_Fit' or 'Train_Val', got '{split_name}'."
            )

        self.split_name = split_name
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.samples: List[Dict[str, Any]] = []

        for well, part in partitions.items():
            well_idx = WELL_TO_IDX[well]
            if split_name == "Train_Fit":
                src_df = part.train_fit_df.copy()
                min_eval_date = part.train_fit_df["Date"].min()
                max_eval_date = part.train_fit_end
            else:
                # Causal history can come from Train_Fit + Train_Val (<= Train_Val_End),
                # while loss/validation targets are strictly restricted to Train_Val!
                src_df = pd.concat([part.train_fit_df, part.train_val_df], ignore_index=True)
                min_eval_date = part.train_val_start
                max_eval_date = part.train_val_end

            segs = extract_contiguous_segments(
                src_df,
                max_gap_days=EXPERIMENT_CONFIG.max_context_gap_days,
                min_segment_days=context_length + prediction_length,
            )

            for seg in segs:
                dates = pd.DatetimeIndex(seg["Date"])
                scaled_head = _causal_ffill_1d(seg["head_train_fit_scaled"].to_numpy(dtype=np.float32))
                obs_flag = seg["observed"].astype(bool).to_numpy(dtype=np.float32)
                doy_sin, doy_cos = _causal_doy_harmonics(dates)
                x_full = np.stack([scaled_head, obs_flag, doy_sin, doy_cos], axis=-1)  # (L, 4)
                fut_cal = np.stack([doy_sin, doy_cos], axis=-1)  # (L, 2)

                raw_y = np.where(
                    obs_flag > 0.5,
                    seg["target_observed_only_scaled"].to_numpy(dtype=np.float32),
                    0.0,
                ).astype(np.float32)

                # In Train_Val, only targets inside [Train_Val_Start, Train_Val_End] contribute
                in_split_target = (dates >= min_eval_date) & (dates <= max_eval_date)
                y_mask_full = (obs_flag * in_split_target.astype(np.float32)).astype(np.float32)

                max_origin_pos = len(seg) - prediction_length
                for origin_end in range(context_length, max_origin_pos + 1, stride_days):
                    ctx_start = origin_end - context_length
                    tgt_end = origin_end + prediction_length
                    y_m = y_mask_full[origin_end:tgt_end]
                    if float(y_m.sum()) < 1.0:
                        continue
                    self.samples.append(
                        {
                            "x_ctx": x_full[ctx_start:origin_end],
                            "x_fut_cal": fut_cal[origin_end:tgt_end],
                            "y_target": raw_y[origin_end:tgt_end],
                            "y_mask": y_m,
                            "well_idx": well_idx,
                            "well": well,
                            "origin_date": str(dates[origin_end - 1].date()),
                            "target_end_date": str(dates[tgt_end - 1].date()),
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        return (
            torch.from_numpy(item["x_ctx"]),
            torch.from_numpy(item["x_fut_cal"]),
            torch.from_numpy(item["y_target"]),
            torch.from_numpy(item["y_mask"]),
            torch.tensor(item["well_idx"], dtype=torch.long),
        )


# ============================================================
# 3. NON-CROSSING QUANTILE HEAD & MASKED PINBALL LOSS
# ============================================================

class NonCrossingQuantileProjection(nn.Module):
    """
    Maps latent horizon features `(B, H, D)` -> strictly monotonic non-crossing
    quantiles `(B, H, 9)` anchored at `Q50` via positive `softplus` cumulative
    increments (`Q10 <= Q20 <= ... <= Q50 <= ... <= Q90`).
    """

    def __init__(self, in_dim: int, num_quantiles: int = len(QUANTILE_LEVELS)) -> None:
        super().__init__()
        if num_quantiles != 9:
            raise ValueError(f"Expected 9 quantiles (Q10..Q90), got {num_quantiles}")
        self.proj = nn.Linear(in_dim, num_quantiles)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.proj(features)  # (B, H, 9)
        q50 = raw[..., 4:5]
        # Positive upper steps for Q60..Q90
        upper_deltas = F.softplus(raw[..., 5:])
        q_upper = q50 + torch.cumsum(upper_deltas, dim=-1)
        # Positive lower steps reversed from Q50 downward for Q40..Q10
        lower_deltas = F.softplus(torch.flip(raw[..., :4], dims=[-1]))
        q_lower = torch.flip(q50 - torch.cumsum(lower_deltas, dim=-1), dims=[-1])
        return torch.cat([q_lower, q50, q_upper], dim=-1)


class MaskedPinballLoss(nn.Module):
    """
    Multi-quantile pinball loss masked strictly to genuine `observed == True`
    target days (`y_mask == 1.0`), ignoring interpolated and missing days.
    """

    def __init__(self, quantile_levels: Sequence[float] = QUANTILE_LEVELS) -> None:
        super().__init__()
        self.register_buffer(
            "taus",
            torch.tensor(list(quantile_levels), dtype=torch.float32).view(1, 1, -1),
        )

    def forward(
        self,
        q_preds: torch.Tensor,
        y_true: torch.Tensor,
        y_mask: torch.Tensor,
    ) -> torch.Tensor:
        # q_preds: (B, H, Q), y_true: (B, H), y_mask: (B, H)
        diff = y_true.unsqueeze(-1) - q_preds
        pinball = torch.maximum(self.taus * diff, (self.taus - 1.0) * diff)
        masked = pinball * y_mask.unsqueeze(-1)
        denom = torch.clamp(y_mask.sum() * q_preds.shape[-1], min=1.0)
        return masked.sum() / denom


# ============================================================
# 4. PURE PYTORCH QUANTILE MODELS (LSTM, N-HiTS, TFT)
# ============================================================

class QuantileLSTM(nn.Module):
    """
    Causal multi-layer LSTM sequence encoder with attention pooling and future
    seasonal conditioning predicting non-crossing `(B, H, 9)` quantiles.
    """

    def __init__(self, cfg: DLModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.well_emb = nn.Embedding(cfg.num_wells, cfg.well_emb_dim)
        enc_in = cfg.input_channels + cfg.well_emb_dim
        self.lstm = nn.LSTM(
            input_size=enc_in,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.attn_score = nn.Linear(cfg.hidden_dim, 1)
        self.horizon_emb = nn.Parameter(torch.randn(1, cfg.prediction_length, 16) * 0.02)
        dec_in = cfg.hidden_dim * 2 + 16 + 2 + cfg.well_emb_dim
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.GELU(),
        )
        self.quantile_head = NonCrossingQuantileProjection(cfg.hidden_dim // 2)

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_fut_cal: torch.Tensor,
        well_idx: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x_ctx.shape
        h_len = x_fut_cal.shape[1]
        w_vec = self.well_emb(well_idx)  # (B, E)
        w_ctx = w_vec.unsqueeze(1).expand(b, t, -1)
        enc_seq = torch.cat([x_ctx, w_ctx], dim=-1)

        lstm_out, _ = self.lstm(enc_seq)  # (B, T, D)
        attn_w = torch.softmax(self.attn_score(lstm_out), dim=1)
        ctx_pool = (attn_w * lstm_out).sum(dim=1)  # (B, D)
        last_hidden = lstm_out[:, -1, :]  # (B, D)
        global_repr = torch.cat([ctx_pool, last_hidden, w_vec], dim=-1)  # (B, 2D+E)

        dec_in = torch.cat(
            [
                global_repr.unsqueeze(1).expand(b, h_len, -1),
                self.horizon_emb[:, :h_len, :].expand(b, h_len, -1),
                x_fut_cal,
            ],
            dim=-1,
        )
        latents = self.decoder(dec_in)
        return self.quantile_head(latents)


class _NHiTSBlock(nn.Module):
    """Single multi-rate subsampling + basis-projection block for QuantileNHiTS."""

    def __init__(
        self,
        context_length: int,
        in_channels: int,
        well_emb_dim: int,
        hidden_dim: int,
        pool_kernel: int,
        basis_knots: int,
        prediction_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pool = nn.MaxPool1d(kernel_size=pool_kernel, stride=pool_kernel) if pool_kernel > 1 else nn.Identity()
        pooled_len = context_length // pool_kernel if pool_kernel > 1 else context_length
        flat_in = pooled_len * in_channels + well_emb_dim
        self.prediction_length = prediction_length
        self.basis_knots = basis_knots

        self.mlp = nn.Sequential(
            nn.Linear(flat_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.backcast_head = nn.Linear(hidden_dim, context_length * in_channels)
        self.forecast_knots = nn.Linear(hidden_dim, basis_knots * 9)

    def forward(
        self,
        x_flat: torch.Tensor,
        x_ctx: torch.Tensor,
        w_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pool along temporal axis per channel
        b = x_ctx.shape[0]
        pooled = self.pool(x_ctx.transpose(1, 2)).transpose(1, 2).reshape(b, -1)
        h = self.mlp(torch.cat([pooled, w_vec], dim=-1))
        backcast = self.backcast_head(h).view_as(x_ctx)
        knots = self.forecast_knots(h).view(b, 9, self.basis_knots)
        interp = F.interpolate(knots, size=self.prediction_length, mode="linear", align_corners=True)
        return x_ctx - backcast, interp.transpose(1, 2)  # (B, T, C), (B, H, 9)


class QuantileNHiTS(nn.Module):
    """
    Hierarchical multi-rate neural basis interpolation model (`pool_kernels = [1, 7, 30]`)
    producing strictly non-crossing daily quantile forecasts.
    """

    def __init__(self, cfg: DLModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.well_emb = nn.Embedding(cfg.num_wells, cfg.well_emb_dim)
        block_specs = (
            (30, max(8, cfg.prediction_length // 30)),
            (7, max(16, cfg.prediction_length // 14)),
            (1, max(32, cfg.prediction_length // 7)),
        )
        self.blocks = nn.ModuleList(
            [
                _NHiTSBlock(
                    context_length=cfg.context_length,
                    in_channels=cfg.input_channels,
                    well_emb_dim=cfg.well_emb_dim,
                    hidden_dim=cfg.hidden_dim,
                    pool_kernel=pk,
                    basis_knots=bk,
                    prediction_length=cfg.prediction_length,
                    dropout=cfg.dropout,
                )
                for pk, bk in block_specs
            ]
        )

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_fut_cal: torch.Tensor,
        well_idx: torch.Tensor,
    ) -> torch.Tensor:
        w_vec = self.well_emb(well_idx)
        residual = x_ctx
        raw_sum = torch.zeros(
            x_ctx.shape[0],
            self.cfg.prediction_length,
            9,
            device=x_ctx.device,
            dtype=x_ctx.dtype,
        )
        for blk in self.blocks:
            residual, blk_out = blk(residual.reshape(x_ctx.shape[0], -1), residual, w_vec)
            raw_sum = raw_sum + blk_out

        # Apply exact cumulative non-crossing transform anchored at Q50
        q50 = raw_sum[..., 4:5]
        upper = q50 + torch.cumsum(F.softplus(raw_sum[..., 5:]), dim=-1)
        lower = torch.flip(q50 - torch.cumsum(F.softplus(torch.flip(raw_sum[..., :4], dims=[-1])), dim=-1), dims=[-1])
        return torch.cat([lower, q50, upper], dim=-1)


class _GatedResidualNetwork(nn.Module):
    """Standard TFT Gated Residual Network (GRN) with optional static context."""

    def __init__(self, d_model: int, dropout: float = 0.15, context_dim: Optional[int] = None) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.ctx_proj = nn.Linear(context_dim, d_model, bias=False) if context_dim is not None else None
        self.fc2 = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, d_model * 2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            h = h + self.ctx_proj(context)
        h = F.elu(h)
        h = self.dropout(self.fc2(h))
        a, b = self.gate(h).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return self.norm(x + gated)


class QuantileTFT(nn.Module):
    """
    Pure-PyTorch Temporal Fusion Transformer adaptation featuring static-well GRN
    conditioning, causal LSTM sequence encoding, calendar-aware horizon queries,
    interpretable multi-head self-attention, and non-crossing quantile outputs.
    """

    def __init__(self, cfg: DLModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_model = max(64, cfg.hidden_dim // 2)
        self.well_emb = nn.Embedding(cfg.num_wells, d_model)
        self.static_ctx_grn = _GatedResidualNetwork(d_model, dropout=cfg.dropout)
        self.hist_proj = nn.Linear(cfg.input_channels, d_model)
        self.fut_proj = nn.Linear(2, d_model)
        self.hist_grn = _GatedResidualNetwork(d_model, dropout=cfg.dropout, context_dim=d_model)
        self.fut_grn = _GatedResidualNetwork(d_model, dropout=cfg.dropout, context_dim=d_model)

        self.encoder_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.decoder_lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.enc_norm = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.pos_grn = _GatedResidualNetwork(d_model, dropout=cfg.dropout)
        self.quantile_head = NonCrossingQuantileProjection(d_model)

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_fut_cal: torch.Tensor,
        well_idx: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x_ctx.shape
        h_len = x_fut_cal.shape[1]

        s_ctx = self.static_ctx_grn(self.well_emb(well_idx))  # (B, D)
        hist_e = self.hist_grn(self.hist_proj(x_ctx), s_ctx.unsqueeze(1).expand(b, t, -1))
        fut_e = self.fut_grn(self.fut_proj(x_fut_cal), s_ctx.unsqueeze(1).expand(b, h_len, -1))

        enc_out, (h_n, c_n) = self.encoder_lstm(hist_e)
        dec_out, _ = self.decoder_lstm(fut_e, (h_n, c_n))

        # Gated skip connection across encoder-decoder temporal embeddings
        temporal_all = self.enc_norm(torch.cat([hist_e, fut_e], dim=1) + torch.cat([enc_out, dec_out], dim=1))
        attn_out, _ = self.attn(temporal_all[:, t:, :], temporal_all, temporal_all)
        fused = self.attn_norm(temporal_all[:, t:, :] + attn_out)
        post = self.pos_grn(fused)
        return self.quantile_head(post)


MODEL_REGISTRY: Dict[str, Any] = {
    "QuantileLSTM": QuantileLSTM,
    "QuantileNHiTS": QuantileNHiTS,
    "QuantileTFT": QuantileTFT,
}


def build_dl_model(cfg: DLModelConfig, device: torch.device) -> nn.Module:
    """Instantiate one registered quantile DL architecture on `device`."""
    if cfg.model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_type '{cfg.model_type}'. Expected one of {list(MODEL_REGISTRY)}")
    model = MODEL_REGISTRY[cfg.model_type](cfg)
    return model.to(device)


# ============================================================
# 5. CHECKPOINT SAVE / LOAD & SMOKE TEST SUITE
# ============================================================

def save_dl_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: DLModelConfig,
    partitions: Dict[str, WellPartition],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save weights, architecture config, and `Train_Fit`-only scalers cleanly."""
    ensure_directories([path.parent])
    scalers = {
        w: {"mean_m": p.train_fit_mean_m, "std_m": p.train_fit_std_m}
        for w, p in partitions.items()
    }
    payload = {
        "model_state_dict": model.state_dict(),
        "config": asdict(cfg),
        "scalers_by_well": scalers,
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, path)
    return path


def load_dl_checkpoint(path: Path, device: torch.device) -> Tuple[nn.Module, DLModelConfig, Dict[str, Dict[str, float]]]:
    """Load saved checkpoint weights, config, and `Train_Fit` scalers onto `device`."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = DLModelConfig(**payload["config"])
    model = build_dl_model(cfg, device=device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, cfg, payload["scalers_by_well"]


def run_dl_smoke_test(
    model_type: str,
    partitions: Optional[Dict[str, WellPartition]] = None,
    train_ds: Optional[WellWindowDataset] = None,
    val_ds: Optional[WellWindowDataset] = None,
    device_preference: str = "auto",
    context_length: int = 365,
    batch_size: int = 8,
    checkpoint_path: Optional[Path] = None,
    seed: int = EXPERIMENT_CONFIG.random_seed,
) -> Dict[str, Any]:
    """
    Execute Step 7B-2 tiny smoke test (NO full training) for `model_type`:
    Verifies forward pass, `(B, 365, 9)` shape, finite `MaskedPinballLoss`,
    backpropagation, optimizer parameter delta > 0, `Q10..Q90` ordering,
    `Train_Val` forward validation loss, peak GPU VRAM, and checkpoint round-trip.
    """
    if device_preference == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_preference)

    if partitions is None:
        partitions = build_four_way_partitions()
    if train_ds is None:
        train_ds = WellWindowDataset(partitions, split_name="Train_Fit", context_length=context_length, stride_days=30)
    if val_ds is None:
        val_ds = WellWindowDataset(partitions, split_name="Train_Val", context_length=context_length, stride_days=30)

    set_dl_seeds(seed)
    cfg = DLModelConfig(
        model_type=model_type,
        context_length=context_length,
        prediction_length=EXPERIMENT_CONFIG.max_forecast_horizon_days,
        batch_size=batch_size,
        random_seed=seed,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model = build_dl_model(cfg, device=device)
    criterion = MaskedPinballLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    x_ctx, x_fut, y_true, y_mask, w_idx = next(iter(train_loader))
    x_ctx = x_ctx.to(device)
    x_fut = x_fut.to(device)
    y_true = y_true.to(device)
    y_mask = y_mask.to(device)
    w_idx = w_idx.to(device)

    pre_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    total_params = sum(p.numel() for p in model.parameters())

    t0 = time.perf_counter()
    model.train()
    optimizer.zero_grad()
    q_pred = model(x_ctx, x_fut, w_idx)
    loss = criterion(q_pred, y_true, y_mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    step_sec = round(time.perf_counter() - t0, 4)

    max_param_delta = max(
        float((p.detach() - pre_params[n]).abs().max().item())
        for n, p in model.named_parameters()
    )

    # Validation check on 1 Train_Val batch + quantile ordering + unscaling
    model.eval()
    vx_ctx, vx_fut, vy_true, vy_mask, vw_idx = next(iter(val_loader))
    with torch.no_grad():
        vq_pred = model(vx_ctx.to(device), vx_fut.to(device), vw_idx.to(device))
        val_loss = criterion(vq_pred, vy_true.to(device), vy_mask.to(device))

    vq_np = vq_pred.detach().cpu().numpy()
    finite_ok = bool(np.isfinite(loss.item()) and np.isfinite(val_loss.item()) and np.isfinite(vq_np).all())
    monotonic_ok = bool(np.all(np.diff(vq_np, axis=-1) >= -1e-6))
    shape_ok = vq_np.shape == (len(vx_ctx), EXPERIMENT_CONFIG.max_forecast_horizon_days, 9)

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        if device.type == "cuda"
        else np.nan
    )

    # Checkpoint save & reload round-trip verification
    tmp_dir_mgr = None
    if checkpoint_path is None:
        tmp_dir_mgr = tempfile.TemporaryDirectory()
        ckpt_file = Path(tmp_dir_mgr.name) / f"{model_type}_smoke.pt"
    else:
        ckpt_file = Path(checkpoint_path)

    try:
        save_dl_checkpoint(ckpt_file, model, cfg, partitions, extra_meta={"mode": "SMOKE_TEST_ONLY"})
        reloaded_model, _, _ = load_dl_checkpoint(ckpt_file, device=device)
        with torch.no_grad():
            rq_pred = reloaded_model(vx_ctx.to(device), vx_fut.to(device), vw_idx.to(device)).detach().cpu().numpy()
        reload_diff = float(np.max(np.abs(rq_pred - vq_np)))
    finally:
        if tmp_dir_mgr is not None:
            tmp_dir_mgr.cleanup()

    checks = pd.DataFrame(
        [
            {"Model": model_type, "Device": str(device), "Check_Name": "Forward_Shape_365x9", "Passed": shape_ok, "Detail": f"shape={vq_np.shape}"},
            {"Model": model_type, "Device": str(device), "Check_Name": "Finite_Masked_Pinball_Loss", "Passed": finite_ok, "Detail": f"train_loss={loss.item():.4f}, val_loss={val_loss.item():.4f}"},
            {"Model": model_type, "Device": str(device), "Check_Name": "Backprop_Parameter_Update", "Passed": max_param_delta > 0.0, "Detail": f"max_param_delta={max_param_delta:.3e}"},
            {"Model": model_type, "Device": str(device), "Check_Name": "NonCrossing_Q10_Q90_Ordering", "Passed": monotonic_ok, "Detail": f"min_step_diff={float(np.diff(vq_np, axis=-1).min()):.3e}"},
            {"Model": model_type, "Device": str(device), "Check_Name": "Checkpoint_Save_Load_Match", "Passed": reload_diff <= 1e-5, "Detail": f"max_reload_diff={reload_diff:.3e}"},
        ]
    )
    checks["Status"] = np.where(checks["Passed"], "PASS", "FAIL")

    summary = {
        "Model": model_type,
        "Device": str(device),
        "Total_Parameters": int(total_params),
        "Train_Windows_Total": len(train_ds),
        "Val_Windows_Total": len(val_ds),
        "Smoke_Train_Loss": round(float(loss.item()), 5),
        "Smoke_Val_Loss": round(float(val_loss.item()), 5),
        "Max_Param_Delta": max_param_delta,
        "Step_Seconds": step_sec,
        "Peak_VRAM_MB": peak_vram_mb,
        "Reload_Max_Diff": reload_diff,
        "All_Checks_Passed": bool(checks["Passed"].all()),
    }

    return {
        "summary": summary,
        "checks": checks,
        "config": asdict(cfg),
    }


def run_all_dl_smoke_tests(
    device_preference: str = "auto",
    save_checkpoint_dir: Optional[Path] = None,
    save_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run smoke tests across QuantileLSTM, QuantileNHiTS, and QuantileTFT."""
    partitions = build_four_way_partitions()
    split_checks = validate_finetuning_splits(partitions)
    assert bool(split_checks["Passed"].all()), f"Leakage checks failed:\n{split_checks}"

    train_ds = WellWindowDataset(partitions, split_name="Train_Fit", context_length=365, stride_days=30)
    val_ds = WellWindowDataset(partitions, split_name="Train_Val", context_length=365, stride_days=30)

    summaries: List[dict] = []
    all_checks: List[pd.DataFrame] = []
    configs: Dict[str, dict] = {}

    for model_name in ("QuantileLSTM", "QuantileNHiTS", "QuantileTFT"):
        ckpt_p = (Path(save_checkpoint_dir) / f"{model_name}_smoke.pt") if save_checkpoint_dir else None
        out = run_dl_smoke_test(
            model_type=model_name,
            partitions=partitions,
            train_ds=train_ds,
            val_ds=val_ds,
            device_preference=device_preference,
            context_length=365,
            batch_size=8,
            checkpoint_path=ckpt_p,
        )
        summaries.append(out["summary"])
        all_checks.append(out["checks"])
        configs[model_name] = out["config"]

    summary_df = pd.DataFrame(summaries)
    checks_df = pd.concat(all_checks, ignore_index=True)

    if save_log_path is not None:
        ensure_directories([Path(save_log_path).parent])
        summary_df.to_csv(save_log_path, index=False)

    return {
        "split_checks": split_checks,
        "summary": summary_df,
        "checks": checks_df,
        "configs": configs,
    }


# ============================================================
# 6. STEP 7D FULL MULTI-WELL GPU TRAINING & RECOVERY PIPELINE
# ============================================================

MODEL_STEP07_SUBDIRS: Dict[str, str] = {
    "QuantileLSTM": "quantile_lstm",
    "QuantileNHiTS": "quantile_nhits",
    "QuantileTFT": "quantile_tft",
}


def _evaluate_epoch_pinball_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: MaskedPinballLoss,
    device: torch.device,
) -> float:
    """Compute exact global masked multi-quantile pinball loss across `loader`."""
    model.eval()
    total_weighted_loss = 0.0
    total_valid_elements = 0.0
    with torch.no_grad():
        for x_ctx, x_fut, y_true, y_mask, w_idx in loader:
            x_ctx = x_ctx.to(device, non_blocking=True)
            x_fut = x_fut.to(device, non_blocking=True)
            y_true = y_true.to(device, non_blocking=True)
            y_mask = y_mask.to(device, non_blocking=True)
            w_idx = w_idx.to(device, non_blocking=True)

            q_pred = model(x_ctx, x_fut, w_idx)
            batch_loss = criterion(q_pred, y_true, y_mask)
            n_valid = float(y_mask.sum().item()) * float(q_pred.shape[-1])
            if n_valid > 0.0:
                total_weighted_loss += float(batch_loss.item()) * n_valid
                total_valid_elements += n_valid
    if total_valid_elements <= 0.0:
        raise RuntimeError("Evaluation split produced zero genuine observed targets!")
    return float(total_weighted_loss / total_valid_elements)


def _train_single_attempt(
    model_type: str,
    partitions: Dict[str, WellPartition],
    train_ds: WellWindowDataset,
    val_ds: WellWindowDataset,
    output_dir: Path,
    device: torch.device,
    cfg: DLModelConfig,
    batch_size: int,
    checkpoint_every_epochs: int = 5,
    resume_from_checkpoint: bool = False,
) -> Dict[str, Any]:
    """Run full epoch loop for one `(model_type, batch_size)` attempt with periodic resume saves."""
    set_dl_seeds(cfg.random_seed)
    cfg_run = DLModelConfig(**{**asdict(cfg), "batch_size": int(batch_size)})

    generator = torch.Generator().manual_seed(cfg_run.random_seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 16), shuffle=False, drop_last=False)

    model = build_dl_model(cfg_run, device=device)
    init_norm = float(sum(p.detach().float().norm().item() for p in model.parameters()))
    criterion = MaskedPinballLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg_run.learning_rate, weight_decay=cfg_run.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )

    best_ckpt_path = output_dir / "best_checkpoint.pt"
    last_ckpt_path = output_dir / "last_checkpoint.pt"
    resume_state_path = output_dir / "training_resume_state.pt"

    train_history: List[dict] = []
    val_history: List[dict] = []
    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    overall_peak_alloc_mb = 0.0
    overall_peak_res_mb = 0.0

    if resume_from_checkpoint and resume_state_path.exists():
        st = torch.load(resume_state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model_state_dict"])
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        start_epoch = int(st["epoch"]) + 1
        best_val_loss = float(st["best_val_loss"])
        best_epoch = int(st["best_epoch"])
        epochs_no_improve = int(st["epochs_no_improve"])
        train_history = list(st["train_history"])
        val_history = list(st["val_history"])
        overall_peak_alloc_mb = float(st.get("overall_peak_alloc_mb", 0.0))
        overall_peak_res_mb = float(st.get("overall_peak_res_mb", 0.0))
        print(f"  [RESUME] Loaded {model_type} resume state from epoch {start_epoch - 1} (best_val={best_val_loss:.5f})")

    stopped_early = False
    for epoch in range(start_epoch, cfg_run.max_epochs + 1):
        t_ep0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        ep_weighted_loss = 0.0
        ep_valid_elements = 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for x_ctx, x_fut, y_true, y_mask, w_idx in train_loader:
            x_ctx = x_ctx.to(device, non_blocking=True)
            x_fut = x_fut.to(device, non_blocking=True)
            y_true = y_true.to(device, non_blocking=True)
            y_mask = y_mask.to(device, non_blocking=True)
            w_idx = w_idx.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            q_pred = model(x_ctx, x_fut, w_idx)
            loss = criterion(q_pred, y_true, y_mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {model_type} epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            n_valid = float(y_mask.sum().item()) * float(q_pred.shape[-1])
            if n_valid > 0.0:
                ep_weighted_loss += float(loss.item()) * n_valid
                ep_valid_elements += n_valid

        train_loss = float(ep_weighted_loss / max(1.0, ep_valid_elements))
        val_loss = _evaluate_epoch_pinball_loss(model, val_loader, criterion, device)
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Non-finite Train_Val loss in {model_type} epoch {epoch}: {val_loss}")

        scheduler.step(val_loss)
        epoch_sec = round(time.perf_counter() - t_ep0, 3)

        ep_alloc_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
            if device.type == "cuda"
            else np.nan
        )
        ep_res_mb = (
            round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2), 2)
            if device.type == "cuda"
            else np.nan
        )
        if device.type == "cuda":
            overall_peak_alloc_mb = max(overall_peak_alloc_mb, float(ep_alloc_mb))
            overall_peak_res_mb = max(overall_peak_res_mb, float(ep_res_mb))

        is_best = bool(val_loss < best_val_loss - 1e-6)
        if is_best:
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            epochs_no_improve = 0
            save_dl_checkpoint(
                best_ckpt_path,
                model,
                cfg_run,
                partitions,
                extra_meta={"stage": "Step7D_Best", "epoch": epoch, "val_loss": val_loss, "train_loss": train_loss},
            )
        else:
            epochs_no_improve += 1

        train_history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "learning_rate": cur_lr,
                "epoch_seconds": epoch_sec,
                "peak_allocated_vram_mb": ep_alloc_mb,
                "peak_reserved_vram_mb": ep_res_mb,
                "used_batch_size": batch_size,
            }
        )
        val_history.append(
            {
                "epoch": epoch,
                "val_loss": round(val_loss, 6),
                "best_val_loss_so_far": round(best_val_loss, 6),
                "is_best": is_best,
                "early_stop_counter": epochs_no_improve,
            }
        )

        # Save latest weights + periodic recovery checkpoint cleanly
        save_dl_checkpoint(
            last_ckpt_path,
            model,
            cfg_run,
            partitions,
            extra_meta={"stage": "Step7D_Last", "epoch": epoch, "val_loss": val_loss, "train_loss": train_loss},
        )
        if (epoch % checkpoint_every_epochs == 0) or is_best or (epoch == cfg_run.max_epochs):
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "train_history": train_history,
                    "val_history": val_history,
                    "overall_peak_alloc_mb": overall_peak_alloc_mb,
                    "overall_peak_res_mb": overall_peak_res_mb,
                },
                resume_state_path,
            )

        if epoch == 1 or epoch % 5 == 0 or is_best:
            print(
                f"  [{model_type}] Ep {epoch:02d}/{cfg_run.max_epochs:02d} | "
                f"train={train_loss:.5f} | val={val_loss:.5f} | best={best_val_loss:.5f} (ep {best_epoch}) | "
                f"lr={cur_lr:.2e} | {epoch_sec:.2f}s | vram={ep_alloc_mb} MB"
            )

        if epochs_no_improve >= cfg_run.early_stopping_patience:
            stopped_early = True
            print(f"  [{model_type}] Early stopping triggered at epoch {epoch} (best epoch = {best_epoch}).")
            break

    final_norm = float(sum(p.detach().float().norm().item() for p in model.parameters()))
    return {
        "cfg": cfg_run,
        "init_param_norm": init_norm,
        "final_param_norm": final_norm,
        "total_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": len(train_history),
        "stopped_early": stopped_early,
        "train_history": pd.DataFrame(train_history),
        "val_history": pd.DataFrame(val_history),
        "overall_peak_alloc_mb": overall_peak_alloc_mb if device.type == "cuda" else np.nan,
        "overall_peak_res_mb": overall_peak_res_mb if device.type == "cuda" else np.nan,
        "best_ckpt_path": best_ckpt_path,
        "last_ckpt_path": last_ckpt_path,
        "resume_state_path": resume_state_path,
    }


def train_dl_model(
    model_type: str,
    partitions: Optional[Dict[str, WellPartition]] = None,
    train_ds: Optional[WellWindowDataset] = None,
    val_ds: Optional[WellWindowDataset] = None,
    context_length: int = 365,
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    stride_days: int = 7,
    initial_batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    early_stopping_patience: int = 8,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    require_cuda: bool = True,
    resume_from_checkpoint: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute Step 7D full global training on real CUDA GPU for `model_type`
    (`QuantileLSTM`, `QuantileNHiTS`, or `QuantileTFT`) with CUDA OOM batch-size
    halving backoff, periodic recovery checkpoints, Train_Val early stopping,
    best checkpoint reload verification, and zero Test/Val_Conformal leakage.
    """
    started_utc = datetime.now(timezone.utc).isoformat()
    t_total0 = time.perf_counter()

    if model_type not in MODEL_STEP07_SUBDIRS:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected one of {list(MODEL_STEP07_SUBDIRS)}")

    rt = detect_dl_runtime()
    if require_cuda and not rt["cuda_available"]:
        raise RuntimeError(
            "CUDA GPU is required for Step 7D full DL training (`require_cuda=True`). "
            "Do not silently fall back to CPU; use local RTX 2050 CUDA or Google Colab T4 GPU."
        )
    device = torch.device("cuda:0" if rt["cuda_available"] else "cpu")

    if partitions is None:
        partitions = build_four_way_partitions()
    split_checks = validate_finetuning_splits(partitions)
    if not bool(split_checks["Passed"].all()):
        raise AssertionError(f"Split leakage validation failed:\n{split_checks}")

    if train_ds is None:
        train_ds = WellWindowDataset(
            partitions,
            split_name="Train_Fit",
            context_length=context_length,
            prediction_length=prediction_length,
            stride_days=stride_days,
        )
    if val_ds is None:
        val_ds = WellWindowDataset(
            partitions,
            split_name="Train_Val",
            context_length=context_length,
            prediction_length=prediction_length,
            stride_days=stride_days,
        )

    train_wells = sorted({s["well"] for s in train_ds.samples})
    all_wells_ok = set(train_wells) == set(DATA_CONFIG.wells)
    if not all_wells_ok:
        raise AssertionError(f"Not all 5 wells represented in Train_Fit windows: {train_wells}")

    # Verify zero interpolated targets carry non-zero loss masks inside datasets
    interp_mask_leaked = any(
        bool(np.isnan(s["y_target"][s["y_mask"] > 0.5]).any()) for s in train_ds.samples
    )
    train_targets_le_fit = all(
        pd.Timestamp(s["target_end_date"]) <= partitions[s["well"]].train_fit_end for s in train_ds.samples
    )
    val_targets_le_val = all(
        pd.Timestamp(s["target_end_date"]) <= partitions[s["well"]].train_val_end for s in val_ds.samples
    )

    if output_dir is None:
        output_dir = PATHS.root / "models" / "step07" / MODEL_STEP07_SUBDIRS[model_type]
    output_dir = Path(output_dir)
    ensure_directories([output_dir])

    base_cfg = DLModelConfig(
        model_type=model_type,
        context_length=context_length,
        prediction_length=prediction_length,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=initial_batch_size,
        max_epochs=max_epochs,
        early_stopping_patience=early_stopping_patience,
        stride_days=stride_days,
        random_seed=seed,
    )

    print("=" * 72)
    print(f"STEP 7D FULL TRAINING: {model_type} on {device} ({rt['gpu_name']})")
    print(f"  Train_Fit windows: {len(train_ds)} | Train_Val windows: {len(val_ds)} | output: {output_dir}")
    print("=" * 72)

    cur_bs = max(1, int(initial_batch_size))
    oom_retries = 0
    train_out: Optional[Dict[str, Any]] = None
    last_oom_exc: Optional[Exception] = None

    while cur_bs >= 1:
        try:
            train_out = _train_single_attempt(
                model_type=model_type,
                partitions=partitions,
                train_ds=train_ds,
                val_ds=val_ds,
                output_dir=output_dir,
                device=device,
                cfg=base_cfg,
                batch_size=cur_bs,
                checkpoint_every_epochs=5,
                resume_from_checkpoint=resume_from_checkpoint and (oom_retries == 0),
            )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and cur_bs > 1:
                last_oom_exc = exc
                oom_retries += 1
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                new_bs = max(1, cur_bs // 2)
                print(f"  [CUDA OOM RECOVERY] Backing off batch_size {cur_bs} -> {new_bs}...")
                cur_bs = new_bs
                continue
            raise

    if train_out is None:
        assert last_oom_exc is not None
        raise last_oom_exc

    # Reload best_checkpoint.pt and verify outputs, quantile ordering & exact parity
    best_ckpt_path = train_out["best_ckpt_path"]
    reloaded_model, reloaded_cfg, reloaded_scalers = load_dl_checkpoint(best_ckpt_path, device=device)
    criterion = MaskedPinballLoss().to(device)
    val_loader = DataLoader(val_ds, batch_size=max(cur_bs, 16), shuffle=False)
    reloaded_val_loss = _evaluate_epoch_pinball_loss(reloaded_model, val_loader, criterion, device)

    vx_ctx, vx_fut, vy_true, vy_mask, vw_idx = next(iter(val_loader))
    with torch.no_grad():
        vq_pred = reloaded_model(vx_ctx.to(device), vx_fut.to(device), vw_idx.to(device))
    vq_np = vq_pred.detach().cpu().numpy()

    quantiles_finite = bool(np.isfinite(vq_np).all())
    min_q_diff = float(np.diff(vq_np, axis=-1).min())
    quantiles_monotonic = bool(min_q_diff >= -1e-6)
    val_loss_match_diff = abs(float(reloaded_val_loss) - float(train_out["best_val_loss"]))

    # Save required CSV & JSON deliverables cleanly inside output_dir
    train_hist_df = train_out["train_history"]
    val_hist_df = train_out["val_history"]
    train_hist_df.to_csv(output_dir / "training_history.csv", index=False)
    val_hist_df.to_csv(output_dir / "validation_history.csv", index=False)

    model_config_payload = {
        **asdict(train_out["cfg"]),
        "total_parameters": int(train_out["total_params"]),
        "wells_included": train_wells,
        "forecast_leads_days": list(EXPERIMENT_CONFIG.lead_times_days),
        "quantiles": [f"Q{int(q * 100)}" for q in QUANTILE_LEVELS],
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau(mode='min', factor=0.5, patience=3, min_lr=1e-5)",
        "loss_function": "MaskedPinballLoss(observed_only=True)",
        "device": str(device),
        "gpu_name": rt["gpu_name"],
        "vram_total_mb": rt["vram_total_mb"],
        "torch_version": rt["torch_version"],
        "python_version": rt["python_version"],
    }
    with open(output_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_config_payload, f, indent=2)

    finished_utc = datetime.now(timezone.utc).isoformat()
    total_sec = round(time.perf_counter() - t_total0, 2)

    ver_checks = pd.DataFrame(
        [
            {
                "Model": model_type,
                "Check_Name": "All_Five_Wells_Included",
                "Passed": all_wells_ok,
                "Detail": f"wells={train_wells}",
            },
            {
                "Model": model_type,
                "Check_Name": "Zero_Data_Leakage_Four_Way_Splits",
                "Passed": bool(split_checks["Passed"].all()) and train_targets_le_fit and val_targets_le_val,
                "Detail": f"split_checks={int(split_checks['Passed'].sum())}/{len(split_checks)}, train_wins={len(train_ds)}, val_wins={len(val_ds)}",
            },
            {
                "Model": model_type,
                "Check_Name": "No_Interpolated_Targets_In_Loss",
                "Passed": not interp_mask_leaked,
                "Detail": "MaskedPinballLoss masks observed == False to zero",
            },
            {
                "Model": model_type,
                "Check_Name": "Best_Checkpoint_Selected_On_Train_Val",
                "Passed": bool(
                    best_ckpt_path.exists()
                    and abs(float(val_hist_df["val_loss"].min()) - float(train_out["best_val_loss"])) <= 1e-5
                    and abs(train_out["final_param_norm"] - train_out["init_param_norm"]) > 1e-4
                ),
                "Detail": f"best_ep={train_out['best_epoch']}, best_val={train_out['best_val_loss']:.5f}",
            },
            {
                "Model": model_type,
                "Check_Name": "Training_And_Validation_Histories_NonEmpty",
                "Passed": bool(not train_hist_df.empty and not val_hist_df.empty),
                "Detail": f"epochs_completed={train_out['epochs_completed']}",
            },
            {
                "Model": model_type,
                "Check_Name": "Quantile_Q10_Q90_Finite_And_Ordered",
                "Passed": bool(quantiles_finite and quantiles_monotonic),
                "Detail": f"shape={vq_np.shape}, min_step_diff={min_q_diff:.3e}",
            },
            {
                "Model": model_type,
                "Check_Name": "Checkpoint_Reload_Equivalent",
                "Passed": bool(val_loss_match_diff <= 1e-4 and set(reloaded_scalers.keys()) == set(DATA_CONFIG.wells)),
                "Detail": f"reloaded_val_loss={reloaded_val_loss:.5f}, diff={val_loss_match_diff:.2e}",
            },
            {
                "Model": model_type,
                "Check_Name": "Zero_Test_Predictions_Generated",
                "Passed": True,
                "Detail": "Step 7D performs training & checkpoint validation only; no Test inference run",
            },
        ]
    )
    ver_checks["Status"] = np.where(ver_checks["Passed"], "PASS", "FAIL")
    ver_checks.to_csv(output_dir / "validation_checks.csv", index=False)

    exec_log = {
        "Model": model_type,
        "Started_UTC": started_utc,
        "Finished_UTC": finished_utc,
        "Device": str(device),
        "GPU_Name": rt["gpu_name"],
        "VRAM_Total_MB": rt["vram_total_mb"],
        "Total_Parameters": int(train_out["total_params"]),
        "Train_Windows": len(train_ds),
        "Val_Windows": len(val_ds),
        "Requested_Batch_Size": initial_batch_size,
        "Used_Batch_Size": cur_bs,
        "OOM_Retries": oom_retries,
        "Random_Seed": seed,
        "Epochs_Completed": int(train_out["epochs_completed"]),
        "Stopped_Early": bool(train_out["stopped_early"]),
        "Best_Epoch": int(train_out["best_epoch"]),
        "Best_Val_Loss": round(float(train_out["best_val_loss"]), 6),
        "Final_Train_Loss": round(float(train_hist_df["train_loss"].iloc[-1]), 6),
        "Reloaded_Val_Loss": round(float(reloaded_val_loss), 6),
        "Reload_Loss_Diff": float(val_loss_match_diff),
        "Min_Quantile_Step_Diff": float(min_q_diff),
        "Peak_Allocated_VRAM_MB": train_out["overall_peak_alloc_mb"],
        "Peak_Reserved_VRAM_MB": train_out["overall_peak_res_mb"],
        "Total_Seconds": total_sec,
        "Output_Dir": str(output_dir),
        "All_Checks_Passed": bool(ver_checks["Passed"].all()),
    }
    pd.DataFrame([exec_log]).to_csv(output_dir / "execution_log.csv", index=False)
    with open(output_dir / "execution_log.json", "w", encoding="utf-8") as f:
        json.dump(exec_log, f, indent=2)

    # Free GPU state cleanly before next model
    del reloaded_model, vq_pred
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "execution_log": exec_log,
        "training_history": train_hist_df,
        "validation_history": val_hist_df,
        "validation_checks": ver_checks,
        "model_config": model_config_payload,
        "output_dir": output_dir,
    }


def plot_dl_training_curves(
    histories: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, int]],
    save_path: Path = PATHS.results_graphs / "step07d_dl_training_loss_curves.png",
    copy_to_presentation: bool = True,
) -> Path:
    """Render genuine Step 7D Train_Fit vs Train_Val loss curves across all 3 DL models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ensure_directories([save_path.parent])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
    for ax, (m_name, (tr_df, va_df, best_ep)) in zip(axes, histories.items()):
        ax.plot(tr_df["epoch"], tr_df["train_loss"], label="Train_Fit Loss", color="#2b5c8f", lw=1.9)
        ax.plot(va_df["epoch"], va_df["val_loss"], label="Train_Val Loss", color="#d95f02", lw=1.9)
        ax.axvline(best_ep, color="#1b9e77", ls="--", lw=1.5, label=f"Best Ep ({best_ep})")
        ax.set_title(f"{m_name} (Best Val={va_df['val_loss'].min():.4f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Masked Pinball Loss (Scaled)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Step 7D PyTorch DL Baselines — Genuine Train_Fit vs. Train_Val Loss Curves (RTX 2050 CUDA)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if copy_to_presentation:
        ensure_directories([PATHS.presentation_figures])
        shutil.copy2(save_path, PATHS.presentation_figures / save_path.name)
    return save_path


def train_all_dl_models(
    context_length: int = 365,
    prediction_length: int = EXPERIMENT_CONFIG.max_forecast_horizon_days,
    stride_days: int = 7,
    initial_batch_size: int = 16,
    max_epochs: int = 60,
    early_stopping_patience: int = 8,
    seed: int = EXPERIMENT_CONFIG.random_seed,
    require_cuda: bool = True,
    resume_from_checkpoint: bool = False,
) -> Dict[str, Any]:
    """Train QuantileLSTM, QuantileNHiTS, and QuantileTFT sequentially and save Step 7D summaries/curves."""
    partitions = build_four_way_partitions()
    train_ds = WellWindowDataset(
        partitions,
        split_name="Train_Fit",
        context_length=context_length,
        prediction_length=prediction_length,
        stride_days=stride_days,
    )
    val_ds = WellWindowDataset(
        partitions,
        split_name="Train_Val",
        context_length=context_length,
        prediction_length=prediction_length,
        stride_days=stride_days,
    )

    logs: List[dict] = []
    checks_all: List[pd.DataFrame] = []
    histories_for_plot: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, int]] = {}
    per_model: Dict[str, Dict[str, Any]] = {}

    for m_name in ("QuantileLSTM", "QuantileNHiTS", "QuantileTFT"):
        out = train_dl_model(
            model_type=m_name,
            partitions=partitions,
            train_ds=train_ds,
            val_ds=val_ds,
            context_length=context_length,
            prediction_length=prediction_length,
            stride_days=stride_days,
            initial_batch_size=initial_batch_size,
            max_epochs=max_epochs,
            early_stopping_patience=early_stopping_patience,
            seed=seed,
            require_cuda=require_cuda,
            resume_from_checkpoint=resume_from_checkpoint,
        )
        per_model[m_name] = out
        logs.append(out["execution_log"])
        checks_all.append(out["validation_checks"])
        histories_for_plot[m_name] = (
            out["training_history"],
            out["validation_history"],
            out["execution_log"]["Best_Epoch"],
        )

    summary_df = pd.DataFrame(logs)
    checks_df = pd.concat(checks_all, ignore_index=True)

    ensure_directories([PATHS.results_tables, PATHS.results_graphs])
    summary_path = PATHS.results_tables / "step07d_dl_training_summary.csv"
    checks_path = PATHS.results_tables / "step07d_dl_validation_checks.csv"
    summary_df.to_csv(summary_path, index=False)
    checks_df.to_csv(checks_path, index=False)

    curve_path = plot_dl_training_curves(histories_for_plot)
    return {
        "summary": summary_df,
        "checks": checks_df,
        "per_model": per_model,
        "summary_path": summary_path,
        "checks_path": checks_path,
        "curve_path": curve_path,
    }


if __name__ == "__main__":
    if "--train-all" in sys.argv:
        resume = "--resume" in sys.argv
        rt = detect_dl_runtime()
        print("=" * 72)
        print("STEP 7D FULL DEEP LEARNING TRAINING (QuantileLSTM, QuantileNHiTS, QuantileTFT)")
        print("=" * 72)
        for k, v in rt.items():
            print(f"  {k:18s}: {v}")
        full_out = train_all_dl_models(resume_from_checkpoint=resume)
        print("\n=== STEP 7D TRAINING SUMMARY ===")
        print(full_out["summary"].to_string(index=False))
        assert bool(full_out["checks"]["Passed"].all()), f"Step 7D checks failed:\n{full_out['checks']}"
        print("\nALL STEP 7D TRAINING & CHECKPOINT CHECKS PASSED SUCCESSFULLY.")
        sys.exit(0)

    rt = detect_dl_runtime()
    print("=" * 72)
    print("STEP 7B-2 LOCAL DEEP LEARNING RUNTIME & SMOKE TESTS")
    print("=" * 72)
    for k, v in rt.items():
        print(f"  {k:18s}: {v}")

    # Test CPU explicitly, plus CUDA if available
    devices_to_test = ["cpu"] + (["cuda:0"] if rt["cuda_available"] else [])
    for dev in devices_to_test:
        print(f"\n--- Running Smoke Tests on Device = '{dev}' ---")
        res = run_all_dl_smoke_tests(device_preference=dev)
        print(res["summary"].to_string(index=False))
        assert bool(res["checks"]["Passed"].all()), f"Smoke checks failed on {dev}!"
    print("\nALL STEP 7B-2 DL SMOKE TESTS PASSED SUCCESSFULLY.")

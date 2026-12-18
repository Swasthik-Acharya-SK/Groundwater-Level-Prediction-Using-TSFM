# Step 7B-2 Implementation Report: Pure-PyTorch Quantile Deep Learning Baselines

- **Project:** Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)
- **Step:** Step 7B-2 — Local Deep Learning Benchmarks (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`)
- **Status:** Implemented & Smoke-Test Verified (`CPU` + `cuda:0` NVIDIA GeForce RTX 2050); Full Training Pending
- **Preservation Check:** Zero modifications to Steps 0–6E (`timesfm_model.py`, `chronos_model.py`, `moirai_model.py`, `baselines.py`, `experimental_design.py`, `point_metrics.py`, `tsfm_evaluation.py`, `zeroshot_comparison.py`) or Step 7B-1 (`finetuning_splits.py`, `chronos_finetune.py`, `10_Chronos2_FineTuning.ipynb`).

---

## 1. Deliverables Created

1. **`src/models/deep_learning_models.py`** (pure PyTorch — zero `pytorch-forecasting` / `lightning` conflicts):
   - **`DLModelConfig`**: Shared hyperparameter & architecture configuration (`context_length=365`, `prediction_length=365`, `input_channels=4`, `num_wells=5`, `well_emb_dim=8`, `hidden_dim=128`, `num_layers=2`, `num_heads=4`, `dropout=0.15`, `learning_rate=1e-3`, `weight_decay=1e-4`, `batch_size=32`, `max_epochs=60`, `early_stopping_patience=8`, `stride_days=7`, `random_seed=42`).
   - **`WellWindowDataset`**: Causal per-well window extractor consuming `build_four_way_partitions()` from `src/evaluation/finetuning_splits.py` without concatenating distinct wells. Features: `[scaled_head_ffill, observed_flag, doy_sin, doy_cos]` (`x_ctx`), known future seasonal harmonics `[doy_sin, doy_cos]` (`x_fut_cal`), `Train_Fit`-scaled target array (`y_target`), and binary observation mask (`y_mask`).
   - **`NonCrossingQuantileProjection`**: Cumulative `softplus` parameterization anchored at `Q50` outputting `Q10..Q90` (`9` quantile levels matching `src.evaluation.tsfm_evaluation.QUANTILE_LEVELS`) with strictly non-decreasing monotonicity (`Q10 <= Q20 <= ... <= Q90`).
   - **`MaskedPinballLoss`**: Multi-quantile pinball loss weighted strictly by `y_mask` (`observed == True` targets only; Step 2 interpolated values and missing days receive exact zero weight).
   - **Architectures**:
     - `QuantileLSTM` (`255,874` trainable parameters)
     - `QuantileNHiTS` (`942,190` trainable parameters, multi-rate pooling `[30, 7, 1]` + linear basis interpolation)
     - `QuantileTFT` (`160,137` trainable parameters, static well GRNs, causal LSTM encoder/decoder, `MultiheadAttention`, post-GRN)
   - **Utilities**: `build_dl_model()`, `save_dl_checkpoint()`, `load_dl_checkpoint()`, `detect_dl_runtime()`, `set_dl_seeds()`, `run_dl_smoke_test()`, `run_all_dl_smoke_tests()`.

2. **`notebooks/11_Deep_Learning_Baselines.ipynb`** (40 cells, Section 14 academic format, dual Colab/local `.envs/timesfm` compatibility, executed end-to-end on `timesfm-py311`):
   - Covers all 12 requested sections: environment/GPU audit, data loading, window construction, leakage checks, LSTM/N-HiTS/TFT initialization & smoke tests, loss/VRAM comparison, and `SMOKE_TEST_ONLY` checkpoint + log saving.

---

## 2. Leakage-Control Architecture

- **Chronological Partition Separation:** `Train_Fit` alone updates gradients; `Train_Val` alone serves validation/early stopping; `Val_Conformal` and `Test` are never touched by `WellWindowDataset`.
- **Causal Contexts & Imputation:** Input sequences use strictly forward-fill (`_causal_ffill_1d`) within each contiguous well segment without breaking or interpolating `> 30`-day gaps.
- **Train-Only Scaling:** Means and standard deviations come exclusively from `Train_Fit` genuine observations (`validate_finetuning_splits`).
- **Interpolated Target Exclusion:** Loss is zeroed wherever `observed == False`, preserving Sweden weekly measurement cadence in gradient updates.

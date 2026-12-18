# Step 7B-2 Smoke Test Verification Report (`SMOKE_TEST_ONLY`)

- **Execution Scope:** Single-batch (`batch_size=8`, `stride_days=30`, `context_length=365`, `prediction_length=365`) mechanics, gradient update, non-crossing quantile, leakage, and checkpoint parity tests ONLY. **Full training has NOT been started and no predictive accuracy metrics are reported.**
- **Notebook Executed:** `notebooks/11_Deep_Learning_Baselines.ipynb` via `timesfm-py311` (`Python 3.11.9`, `torch==2.11.0+cu128`, `NVIDIA GeForce RTX 2050`, `4095.5 MB VRAM`) using `jupyter nbconvert --execute`.

---

## 1. Window Extraction & Leakage Checks

Using `WellWindowDataset` (`context_length=365`, `prediction_length=365`, `stride_days=30`):
- **`Train_Fit` Windows Extracted:** `613` windows across the 5 monitoring wells (isolated per well).
- **`Train_Val` Windows Extracted:** `60` validation windows strictly bounded inside `[Train_Val_Start, Train_Val_End]`.

| Check Stage | Checks Evaluated | Passed | Status |
| :--- | :---: | :---: | :---: |
| `Split_Leakage` (`finetuning_splits.validate_finetuning_splits`) | 5 | 5 | `PASS` |
| `Window_Leakage` (`Train_Fit` & `Train_Val` bounds, finiteness, zero cross-well concatenation) | 4 | 4 | `PASS` |
| `Model_Smoke` (`cuda:0` — 5 checks × 3 models) | 15 | 15 | `PASS` |
| `CPU_Parity_Smoke` (`cpu` — 5 checks × 3 models) | 15 | 15 | `PASS` |
| **Total Verification Checks** | **39** | **39** | **`PASS`** |

---

## 2. Genuine Smoke Test Measurements (`results/logs/step07b2_dl_smoke_test_log.csv`)

All values below come directly from the executed smoke-test CSV (`Run_Stage = SMOKE_TEST_ONLY`):

| Model | Device | Parameters | Smoke Train Loss | Smoke Val Loss | Max Param Delta | Step Time (s) | Peak VRAM (MB) | Reload Max Diff | Checks Passed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuantileLSTM` | `cuda:0` | 255,874 | 0.34383 | 0.32842 | 1.000e-03 | 0.7798 | 72.96 | 0.0 | `True` (5/5) |
| `QuantileNHiTS` | `cuda:0` | 942,190 | 0.34354 | 0.30636 | 1.000e-03 | 0.0450 | 36.70 | 0.0 | `True` (5/5) |
| `QuantileTFT` | `cuda:0` | 160,137 | 0.37609 | 0.31168 | 1.000e-03 | 0.0970 | 182.74 | 0.0 | `True` (5/5) |
| `QuantileLSTM` | `cpu` | 255,874 | 0.34385 | 0.32842 | 1.000e-03 | 0.1636 | — | 0.0 | `True` (5/5) |
| `QuantileNHiTS` | `cpu` | 942,190 | 0.34323 | 0.30725 | 1.000e-03 | 0.0173 | — | 0.0 | `True` (5/5) |
| `QuantileTFT` | `cpu` | 160,137 | 0.37549 | 0.31163 | 1.000e-03 | 0.3574 | — | 0.0 | `True` (5/5) |

Per-model quantile monotonicity (`min_step_diff` on `Q10..Q90` across `(8, 365, 9)` validation outputs on `cuda:0`):
- `QuantileLSTM`: `min_step_diff = 6.259e-01` (`PASS`)
- `QuantileNHiTS`: `min_step_diff = 3.653e-01` (`PASS`)
- `QuantileTFT`: `min_step_diff = 2.697e-01` (`PASS`)

---

## 3. Generated Artifacts (`SMOKE_TEST_ONLY`)

- `results/checkpoints/step07b2_smoke/QuantileLSTM_smoke.pt`
- `results/checkpoints/step07b2_smoke/QuantileNHiTS_smoke.pt`
- `results/checkpoints/step07b2_smoke/QuantileTFT_smoke.pt`
- `results/logs/step07b2_dl_smoke_test_log.csv`
- `results/tables/step07b2_dl_validation_checks.csv`
- `results/graphs/step07b2_dl_smoke_comparison.png`

---

## 4. Next Recommended Step

Await approval before launching full model training runs:
1. Full **Chronos-2 LoRA** fine-tuning on Colab GPU (`notebooks/10_Chronos2_FineTuning.ipynb`).
2. Full supervised training of **`QuantileLSTM`**, **`QuantileNHiTS`**, and **`QuantileTFT`** with `Train_Val` early stopping (`patience=8`, `stride_days=7`), followed by rolling-origin evaluation (`Step 8`) and split-conformal interval calibration (`Step 9`).

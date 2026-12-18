# Step 7D Training Report: Full GPU Training of Quantile LSTM, N-HiTS & TFT

- **Project:** Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)
- **Step:** Step 7D — Full Training of `QuantileLSTM`, `QuantileNHiTS`, and `QuantileTFT`
- **Execution Hardware:** Local `NVIDIA GeForce RTX 2050` (`cuda:0`, `4095.5 MB VRAM`), `.envs/timesfm` (`Python 3.11.9`, `torch==2.11.0+cu128`)
- **Status:** **ALL THREE MODELS TRAINED, EARLY-STOPPED, AND CHECKPOINT-VERIFIED (`24/24 PASS`)**
- **Preservation Guarantee:** Steps 0–6E (including `step06_timesfm_*.csv` & Step 5 baselines), Step 7B-1, `notebooks/10`–`12`, and Chronos-2 configurations remain completely preserved. **Zero Test predictions were generated in Step 7D.**

---

## 1. Shared Experimental & Training Protocol (`seed=42`)

- **Monitoring Wells (Global Multi-Well):** `Germany`, `Netherlands`, `Sweden_1`, `Sweden_2`, `USA` — independent per-well histories with zero cross-well sequence concatenation.
- **Chronological Partition Separation (`src/evaluation/finetuning_splits.py`):**
  - Gradient updates (`Train_Fit`): **`2,619`** causal sliding windows (`context_length=365`, `prediction_length=365`, `stride_days=7`).
  - Model selection & early stopping (`Train_Val`): **`258`** validation windows strictly bounded inside `[Train_Val_Start, Train_Val_End]`.
  - `Val_Conformal` & `Test`: **Completely reserved and unseen.**
- **Loss & Optimization:** `MaskedPinballLoss` over quantiles `Q10..Q90` (exact zero weight where `observed == False`), `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)`, gradient norm clipping (`1.0`), `batch_size=16` (conservative initial batch size with CUDA OOM backoff; zero OOMs occurred), `max_epochs=60`, `early_stopping_patience=8`, `random_seed=42`.

---

## 2. Genuine RTX 2050 CUDA Training Results

All numbers below come directly from `results/tables/step07d_dl_training_summary.csv` and per-model epoch CSVs:

| Model | Parameters | Batch / OOM Retries | Epochs Completed (Stop Reason) | Best Epoch | `Train_Fit` Loss (Ep 1 -> Final) | Best `Train_Val` Loss | Peak Alloc / Res VRAM (MB) | Duration (s) | Status |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: | :---: |
| **`QuantileLSTM`** | 255,874 | `16` / `0` | `16` (Early Stop, pat=8) | **8** | `0.27579 -> 0.13780` | **0.165043** | `126.79 / 190.0` | 44.00 | **Success** |
| **`QuantileNHiTS`** | 942,190 | `16` / `0` | `11` (Early Stop, pat=8) | **3** | `0.23995 -> 0.14553` | **0.190442** | `33.30 / 104.0` | 28.50 | **Success** |
| **`QuantileTFT`** | 160,137 | `16` / `0` | `9` (Early Stop, pat=8) | **1** | `0.22740 -> 0.11245` | **0.177685** | `351.71 / 446.0` | 54.93 | **Success** |

### Scientific Observations From Real Loss Trajectories
1. **Validation Minimum & Early Overfitting Dynamics:** Across all three architectures, `Train_Fit` masked pinball loss decreased monotonically every epoch (`0.276 -> 0.138` LSTM, `0.240 -> 0.146` N-HiTS, `0.227 -> 0.112` TFT), whereas `Train_Val` loss reached its minimum early (`Epoch 8` for `QuantileLSTM`, `Epoch 3` for `QuantileNHiTS`, `Epoch 1` for `QuantileTFT`) before diverging upward as overlapping 7-day windows (`2,619` samples across 5 wells) began memorizing training trajectories.
2. **Value of Leak-Free `Train_Val` Early Stopping:** Selecting `best_checkpoint.pt` strictly on `Train_Val` protected generalization without consulting `Val_Conformal` or `Test`. Among the three architectures on `Train_Val` pinball loss, `QuantileLSTM` (`0.165043`) outperformed `QuantileTFT` (`0.177685`) and `QuantileNHiTS` (`0.190442`).
3. **Local GPU Efficiency:** All three models fit comfortably within the 4 GB RTX 2050 VRAM (`<= 351.71 MB` allocated, `< 10%` of GPU memory), finishing all three runs combined in `~127.4 s` (~2.1 min) with zero OOM fallbacks.

---

## 3. Saved Artifacts & Graphs

Each model saved its complete artifact suite cleanly:
- `models/step07/quantile_lstm/`
- `models/step07/quantile_nhits/`
- `models/step07/quantile_tft/`
  - Containing: `best_checkpoint.pt`, `last_checkpoint.pt`, `training_resume_state.pt`, `model_config.json`, `training_history.csv`, `validation_history.csv`, `execution_log.csv`, `execution_log.json`, `validation_checks.csv`.
- Cross-model outputs:
  - `results/tables/step07d_dl_training_summary.csv`
  - `results/tables/step07d_dl_validation_checks.csv`
  - `results/graphs/step07d_dl_training_loss_curves.png` (and `presentation/figures/step07d_dl_training_loss_curves.png`)

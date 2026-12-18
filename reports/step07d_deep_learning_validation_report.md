# Step 7D Validation Report: Quantile LSTM, N-HiTS & TFT Checkpoints

- **Project:** Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)
- **Step:** Step 7D — Deep Learning Training & Checkpoint Verification
- **Hardware Verified:** `cuda:0` (`NVIDIA GeForce RTX 2050`, `4095.5 MB VRAM`)
- **Result:** **24 / 24 Checks PASSED** (`8/8` per model across `QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`)

---

## 1. Automated Verification Matrix (`results/tables/step07d_dl_validation_checks.csv`)

| Verification Check | `QuantileLSTM` | `QuantileNHiTS` | `QuantileTFT` | Verified Evidence |
| :--- | :---: | :---: | :---: | :--- |
| **1. `All_Five_Wells_Included`** | `PASS` | `PASS` | `PASS` | `['Germany', 'Netherlands', 'Sweden_1', 'Sweden_2', 'USA']` present in `Train_Fit` (`2,619` windows). |
| **2. `Zero_Data_Leakage_Four_Way_Splits`** | `PASS` | `PASS` | `PASS` | `validate_finetuning_splits()` `5/5 PASS`; all `Train_Fit` targets `<= Train_Fit_End`; all `Train_Val` targets `<= Train_Val_End`. |
| **3. `No_Interpolated_Targets_In_Loss`** | `PASS` | `PASS` | `PASS` | `MaskedPinballLoss` applies exact `0.0` loss mask wherever `observed == False`. |
| **4. `Best_Checkpoint_Selected_On_Train_Val`** | `PASS` | `PASS` | `PASS` | `best_checkpoint.pt` matches minimum `Train_Val` loss (`0.16504` ep 8, `0.19044` ep 3, `0.17769` ep 1) and weight norm changed from init. |
| **5. `Training_And_Validation_Histories_NonEmpty`** | `PASS` | `PASS` | `PASS` | Complete epoch CSVs (`16`, `11`, `9` epochs) with LR schedule, timing, and per-epoch VRAM. |
| **6. `Quantile_Q10_Q90_Finite_And_Ordered`** | `PASS` | `PASS` | `PASS` | Shape `(16, 365, 9)` finite everywhere; `min_step_diff` = `3.033e-02` (LSTM), `3.201e-02` (N-HiTS), `6.875e-02` (TFT). |
| **7. `Checkpoint_Reload_Equivalent`** | `PASS` | `PASS` | `PASS` | Reloaded `best_checkpoint.pt` reproduces `Train_Val` masked loss with `Reload_Loss_Diff = 0.00e+00` and preserves all 5 `Train_Fit` scalers. |
| **8. `Zero_Test_Predictions_Generated`** | `PASS` | `PASS` | `PASS` | Step 7D strictly completes training & checkpoint verification; zero `Test` inference executed. |

---

## 2. Preservation & Scope Confirmation

- Zero files modified inside `data/raw/`, `data/processed/`, `Step 5` baseline CSVs, `Step 6` TimesFM CSVs, `notebooks/10`–`12`, or `chronos_finetune.py`.
- `Step 8` evaluation (`222` Test origins) remains intentionally paused until Step 7C Chronos-2 LoRA Colab training outputs are synced (or explicit approval is granted to run Step 8 evaluation).

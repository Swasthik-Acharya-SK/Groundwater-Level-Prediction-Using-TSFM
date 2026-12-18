# Step 7E Unified Training Audit Report

- **Project:** Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)
- **Step:** Step 7E — Unified Training Checkpoint, Leakage & Reproducibility Audit
- **Audit Script:** `src/evaluation/training_audit.py` (executed read-only on `cuda:0` RTX 2050, `.envs/timesfm`)
- **Deep Learning Models Status:** **3/3 `VERIFIED_READY`** (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`) — **18/18** model checks + **5/5** leakage checks **`PASS`** (`23/23 PASS`)
- **Chronos-2 Global LoRA Status:** **`PENDING_COLAB_GPU`** (`9/9` artifacts missing under `models/step07/chronos2_global_lora/`; zero replacement artifacts fabricated)

---

## 1. Checkpoint Inventory Audit (`results/tables/step07e_checkpoint_audit.csv`)

| Model Directory | Expected Artifacts | Present | Missing | Overall Directory Status |
| :--- | :---: | :---: | :---: | :---: |
| `models/step07/quantile_lstm/` | 9 | **9** | 0 | `VERIFIED_READY` |
| `models/step07/quantile_nhits/` | 9 | **9** | 0 | `VERIFIED_READY` |
| `models/step07/quantile_tft/` | 9 | **9** | 0 | `VERIFIED_READY` |
| `models/step07/chronos2_global_lora/` | 9 | 0 | **9** | `PENDING_COLAB_GPU` (Directory absent on disk) |

Missing Chronos-2 items explicitly reported: `best_lora_checkpoint`, `final_lora_adapter`, `training_config.json`, `training_history.csv`, `validation_history.csv`, `execution_log.csv`, `execution_log.json`, `gpu_memory_report.json`, and `validation_checks.csv`.

---

## 2. Unified Training & Reproducibility Summary (`results/tables/step07e_training_summary.csv`)

| Model | Audit Status | Hardware | Params | Seed | Wells | Epochs (Best) | Best `Train_Val` Loss | Recomputed `Train_Val` Loss | `best` vs `last` Diff | Reload Weight Diff | Full `Train_Val` Output Shape | Min `Q10..Q90` Step Diff | Peak VRAM (MB) |
| :--- | :---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`QuantileLSTM`** | `VERIFIED_READY` | `cuda:0` (`RTX 2050`) | 255,874 | 42 | 5/5 | 16 (**8**) | 0.165043 | 0.165043 | 0.353783 | `0.0` | `(258, 365, 9)` | `0.024802` | 126.79 |
| **`QuantileNHiTS`** | `VERIFIED_READY` | `cuda:0` (`RTX 2050`) | 942,190 | 42 | 5/5 | 11 (**3**) | 0.190442 | 0.190442 | 0.239946 | `0.0` | `(258, 365, 9)` | `0.007344` | 33.30 |
| **`QuantileTFT`** | `VERIFIED_READY` | `cuda:0` (`RTX 2050`) | 160,137 | 42 | 5/5 | 9 (**1**) | 0.177685 | 0.177685 | 0.421524 | `0.0` | `(258, 365, 9)` | `0.056094` | 351.71 |
| **`Chronos2_Global_LoRA`** | `PENDING_COLAB_GPU` | Pending Colab T4 | — | 42 | — | — | — | — | — | — | `PENDING` | — | — |

---

## 3. Leakage, Reproducibility & Integrity Findings (`results/tables/step07e_validation_checks.csv`)

1. **Zero Data Leakage (`5/5 PASS`):** `validate_finetuning_splits()` verified disjoint `Train_Fit < Train_Val < Val_Conformal < Test` dates across all 5 wells. Auditing all `2,619` `Train_Fit` and `258` `Train_Val` sliding windows verified exact `<= Train_Fit_End` and `<= Train_Val_End` date ceilings, exact zero weight on interpolated/missing targets (`MaskedPinballLoss`), and `0` Step 7 Test prediction files on disk.
2. **Exact Best-Checkpoint Preservation (`18/18 PASS`):** Every DL model's reloaded `best_checkpoint.pt` tensor dict matches saved weights identically (`max_weight_diff = 0.00e+00`), differs substantively from `last_checkpoint.pt` (`0.240–0.422`), preserves exact `Train_Fit` mean/std scalers within `1e-9` across all 5 wells, and reproduces recorded `Best_Val_Loss` across all `258` held-out `Train_Val` windows within `2.05e-07`.
3. **Strict Non-Crossing Quantiles:** Evaluating reloaded best weights across all `258 × 365` held-out `Train_Val` horizon steps produced zero `NaN`/`Inf` values and strictly non-decreasing `Q10..Q90` ordering (`min_q_diff >= 7.344e-03`).
4. **Pending External Execution:** **Step 7C Chronos-2 Global LoRA** awaits manual execution of `notebooks/12_Chronos2_Global_LoRA_Training.ipynb` on Google Colab T4 GPU before Chronos-2 fine-tuned evaluation can proceed alongside Steps 6–8.

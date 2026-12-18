# STEP 7A EXPERIMENTAL DESIGN — Leak-Free Chronological Protocol for TSFM Fine-Tuning & Local DL

**Date:** 2026-12-14  
**Scope:** Strictly leak-free chronological partitioning, context/target rules, and shared-vs-well-specific experimental strategy for Step 7 fine-tuning and local deep learning models (`LSTM`, `N-HiTS`, `TFT`), preserving Steps 4, 5, 6, and 9 boundaries identically.

---

## 1. Chronological Four-Way Partitioning (Preserving Step 4 & Step 9 Separation)

To prevent **Test leakage** AND **Step 9 Conformal Calibration bias**, Step 7 introduces an internal validation holdout (`Train_Val`) strictly **inside** Step 4's original `Training` period (`Date < Val_Conformal_Start`), leaving the 2-year `Val_Conformal` reserve untouched during all gradient updates, early stopping, and hyperparameter selection:

| Well | `Train_Fit` (Weights / Gradients) | `Train_Val` (Early Stopping / LR / HPO) | `Val_Conformal` (**Reserved Untouched for Step 9**) | Boundary Gap | `Test` (**Untouched Evaluation Only**) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Netherlands** | `2000-01-01 .. 2012-09-08` (`4,599` obs) | `2012-09-09 .. 2013-09-09` (`366` obs) | `2013-09-10 .. 2015-09-10` (`731` obs) | `378` d (`379` d diff) | `2016-09-23 .. 2020-11-27` (`1,527` obs, `26` origins) |
| **USA** | `2002-03-01 .. 2013-12-24` (`4,209` obs) | `2013-12-25 .. 2014-12-25` (`366` obs) | `2014-12-26 .. 2016-12-26` (`693` obs) | `22` d | `2017-01-18 .. 2021-12-31` (`1,774` obs, `49` origins) |
| **Sweden_1** | `2001-01-02 .. 2012-12-27` (`626` obs) | `2012-12-28 .. 2013-12-28` (`52` obs) | `2013-12-29 .. 2015-12-29` (`105` obs) | `0` d | `2016-01-05 .. 2020-12-29` (`261` obs, `49` origins) |
| **Sweden_2** | `2001-01-02 .. 2012-12-27` (`626` obs) | `2012-12-28 .. 2013-12-28` (`52` obs) | `2013-12-29 .. 2015-12-29` (`105` obs) | `0` d | `2016-01-05 .. 2020-12-29` (`261` obs, `49` origins) |
| **Germany** | `2002-05-01 .. 2013-12-29` (`4,261` obs) | `2013-12-30 .. 2014-12-30` (`366` obs) | `2014-12-31 .. 2016-12-31` (`732` obs) | `0` d | `2017-01-01 .. 2021-12-31` (`1,826` obs, `49` origins) |

### Critical Non-Leakage Invariants
1. **Hard Target Isolation During `Train_Fit`:** Every sliding training window `(context_end, context_end + horizon]` MUST end at `target_date <= Train_Fit_End` (`Train_Val` and `Val_Conformal` observations never appear in training targets or gradients).
2. **Causal `Train_Val` Evaluation:** Validation windows for early stopping & hyperparameter choice use historical context `<= val_origin` with `target_date <= Train_End` (`< Val_Conformal_Start`), leaving `[Val_Conformal_Start, calibration_end]` **100% unseen** so Step 9 conformal nonconformity residuals remain genuinely out-of-sample!
3. **Training-Only Scaling:** For local DL models (`LSTM`, `N-HiTS`, `TFT`), `StandardScaler` (or per-well z-score) MUST be fitted strictly on `Train_Fit` genuine observations (`observed == True` within `Train_Fit`), never on `Train_Val`, `Val_Conformal`, or `Test`. *(Note: Chronos-2 & TimesFM apply per-window causal RevIN / InstanceNorm internally on physical meter values, preserving meter-unit interpretability.)*
4. **Identical Step 6 Evaluation Protocol:** Once a Step 7 model checkpoint is frozen, inference runs via `src/evaluation/tsfm_evaluation.py` across the **exact same `222` Test origins (`1,105` matched observed targets)** and **`123` Conformal_Calibration origins (`494` targets)** using exact leads `[7, 30, 90, 180, 365]` d, `MAX_GAP = 30`, `MIN_CTX = 365`, and `±3` d Swedish weekly matching.

---

## 2. Shared / Global Multi-Well Fine-Tuning vs. Well-Specific Fine-Tuning

| Criterion | Shared / Global Fine-Tuning (Across All 5 Wells) | Well-Specific Fine-Tuning (5 Separate Models) |
| :--- | :--- | :--- |
| **Sample Size (`Train_Fit` genuine obs)** | **14,321** genuine observations (`~11–13` yrs × `5` diverse aquifers) | Daily wells: `4,209–4,599` obs; **Swedish weekly wells: only `626` genuine obs** (`~12` yrs) |
| **365-Day Independent Seasonal Cycles** | **~55 well-years** of seasonal recharge/drawdown dynamics | Only **`~11` years** per well (~11 distinct annual cycles; `Sweden_1`/`Sweden_2` too small for 200M TSFM weights) |
| **Cross-Aquifer Generalization** | Learns shared groundwater recession curves, memory, & multi-scale seasonality while RevIN/InstanceNorm handles elevation offsets (`11 m` vs `375 m`) | Risks memorizing single-well noise or overfitting short-term drought spells |
| **Compute & Checkpoints on Colab T4** | **1 checkpoint** per model (`~5–15 min` total GPU training) | **5 checkpoints** per model (`5x` compute, 5x storage/checkpoint management) |
| **Weekly Target Distortion Risk** | Manageable by weighting or sampling daily vs weekly series carefully (`1x` vs `5x` Sweden interpolation awareness) | **High risk** in `Sweden_1`/`Sweden_2` because `~86%` of daily grid rows are linearly interpolated |

### Scientifically Defensible Recommendation
- **Primary Strategy — Shared / Global Parameter-Efficient Fine-Tuning (`Chronos-2 Global LoRA` + Global Local DL Baselines):**
  Train one shared adapter (`Chronos-2 LoRA`, `r=8`) across all 5 `Train_Fit` series using scale-invariant internal normalization (or per-well z-score for `LSTM`/`N-HiTS`/`TFT`) and validate on the pooled 5-well `Train_Val` split (`observed == True` targets only).
- **Controlled Ablation (Daily Wells Only, Optional):**
  On daily wells (`Netherlands`, `USA`, `Germany` with `> 4,200` genuine daily points), optional **per-well LoRA** can be tested as an ablation *only after* verifying the Global LoRA model beats zero-shot on `Train_Val`. **Per-well weight fine-tuning is NOT scientifically defensible on weekly `Sweden_1` / `Sweden_2` (`626` genuine `Train_Fit` points)** due to extreme sample scarcity.

---

## 3. Handling Swedish Weekly Observations & `USA` `NaN` Holes During Training
1. **`USA` Missing Days (`99` internal `NaN`s in `Train`):** Keep `NaN` intact for `Chronos2Pipeline.fit()` (which masks missing values natively during patching); for PyTorch DL models (`LSTM`/`N-HiTS`/`TFT`), fill input-window gaps causally (`<= 30` d) with an explicit missingness indicator channel while computing loss **strictly on genuine `observed == True` targets** (`mask_observed`).
2. **`Sweden_1` & `Sweden_2` Weekly Targets (`626` obs + `4,066` interp in `Train`):**
   - Option A (for `Chronos2Pipeline.fit`): Keep the Step 2 daily-grid `<= 7` d continuous series as `target` for regular daily `prediction_length=365` batching (since Chronos-2 expects regular grids when training with fixed `prediction_length=365`), OR test passing raw weekly observations alongside daily wells. Because all 5 wells use `freq="D"` in Step 4/6 evaluation, training `Chronos-2` on the causal daily-grid `Train_Fit` segments preserves exact `365`-step horizon alignment, while **`Train_Val` early stopping scores strictly on genuine `observed == True` (`±3` d) Swedish measurements** so interpolated points never select checkpoints!
   - Option B (for `LSTM`, `N-HiTS`, `TFT`): Masked MSE / Quantile Loss evaluates loss **strictly where `target_observed == True`**, giving zero gradient weight to linearly interpolated days!

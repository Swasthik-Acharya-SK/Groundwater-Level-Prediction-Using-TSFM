# METHODOLOGY SPECIFICATION — Groundwater Level Prediction Using TSFMs

**Project:** Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year  
**Last Updated:** 2026-12-13  

---

## 1. Study Sites & Data Source

Data are sourced from the [Groundwater Time Series Modelling Challenge (`gwmodeling/challenge`)](https://github.com/gwmodeling/challenge):

| Well | Hydrogeological Setting | Raw Frequency | Raw Files |
| :--- | :--- | :--- | :--- |
| **Netherlands** | Unconfined peat over fine sand (Drenthe) | Daily | `heads.csv`, `heads_full.csv` |
| **USA** | Confined fractured bedrock (Connecticut) | Daily | `heads.csv`, `heads_full.csv` |
| **Sweden_1** | Unconfined fractured granite | Weekly | `heads.csv`, `heads_full.csv` |
| **Sweden_2** | Unconfined glacial till over granite | Weekly | `heads.csv`, `heads_full.csv` |
| **Germany** | Confined Malm karst, partly artesian (Bavaria) | Daily | `heads.csv`, `heads_full.csv` |

---

## 2. Step-by-Step Confirmed Methodology

### Step 1: Dataset Collection and Understanding
- Clone `gwmodeling/challenge` into `data/raw/` without modifying original files.
- Standardize date column detection (`Unnamed: 0` in Netherlands vs. `Date` in the remaining wells) and verify units (hydraulic head in meters), duplicates (including checking `Sweden_1/heads_full.csv`), observation spans, and post-calibration gaps.

### Step 2: Data Preprocessing and Quality Control
- **Duplicate Resolution (`Sweden_1/heads_full.csv`):**
  - `2016-11-01`: exact duplicate (`241.51 m`, `241.51 m`) -> retain one canonical observation (`duplicate_exact = True`).
  - `2017-06-13`: conflicting duplicate (`241.58 m`, `241.32 m`) -> canonical analytical value set to arithmetic mean (`241.45 m`), preserving both raw values in `raw_values_if_duplicate` and flagging `duplicate_conflict = True`; sensitivity across `mean`, `first`, and `last` documented.
- Reindex each series onto a continuous daily calendar grid (`freq="D"`).
- **Short-gap linear interpolation only:**
  - Daily wells (`Netherlands`, `USA`, `Germany`): interpolate gaps up to **4 days** (`gap_days <= 4`).
  - Weekly wells (`Sweden_1`, `Sweden_2`): interpolate gaps up to **7 days** (`gap_days <= 7`).
  - Longer gaps (including the 379-day Netherlands post-calibration gap / 378 missing calendar days and 23-day USA boundary gap) remain `NaN` and are never bridged.
- Preserve explicit boolean columns: `observed`, `interpolated`, `missing`, `potential_spike`, `duplicate_exact`, and `duplicate_conflict`.
- **Spike detection:** Compute `1.5 × IQR` bounds strictly on consecutive observed first differences inside the calibration period (`heads.csv`) and flag potential spikes (`potential_spike = True/False`) across calibration and full series without deleting observations.
- **Scaling:** Fit `CalibrationStandardScaler` (zero-mean, unit-variance `ddof=0` matching `StandardScaler`) strictly on original calibration observations (`observed == True` within `heads.csv` span) and transform the full series without refitting.

### Step 3: Aquifer Descriptors and Exploratory Analysis
- **Metadata Extraction (`README.md`, `locations.csv`, `scripts/table_01.tex`):** Separate documented categorical characteristics (confinement, formation, cover, climate) from numerical site attributes (coordinates, elevation, borehole/screen depth, climate averages), explicitly flagging unstated hydraulic coefficients (`Hydraulic_Conductivity`, `Transmissivity`, `Storativity_Specific_Yield`) and missing `Sweden_1` `table_01.tex` climate records as `Not Reported`.
- **Calibration-Only Hydrological Descriptors (`data/processed/{well}_calibration_processed.csv`):**
  - Seasonal amplitude (m): raw day-of-year mean range and `±7`-day cyclic smoothed DOY range
  - Linear long-term trend (m/yr): OLS slope over calibration years
  - Inter-annual standard deviation (m): sample std of annual means across complete years (`>= 300` daily-grid days)
  - Autocorrelation at lags `7, 30, 90, 180, 365` days (`ACF_365`)
  - Decorrelation e-folding lag (days until `ACF < 1/e`)
- Compare computed descriptors transparently against Phase-1 Slide 14 without adjusting formulas to force artificial agreement.

### Step 4: Experimental Design & Rolling-Origin Protocol
- **Chronological Partition:**
  - **Training set:** Calibration period prior to the final 2 years (`date < calibration_end - 2 years`).
  - **Validation / Conformal Calibration set:** Final 2 years of `heads.csv` (`calibration_end - 2 years <= date <= calibration_end`), yielding `23–25` (7d), `21–24` (30d), `20–22` (90d), `16–19` (180d), and `12–13` (365d) pre-test rolling origins at `STEP = 30`.
  - **Test set:** Post-calibration observations in `heads_full.csv` (`date > calibration_end`).
- **Rolling-Origin Rules (Independently Recalculated & Verified):**
  - Origin cadence: `STEP = 30` days within each well's test period, snapped to the latest genuine `observed == True` date `<= scheduled_date` (eliminating future-observation leakage from Step 2 short-gap linear interpolation), leaving at least `365` days before test end.
  - Context constraints: Strictly `Date <= origin`, `MIN_CTX = 365` non-null daily-grid days, and **never crossing gaps `> MAX_GAP = 30` days** (`13` early Netherlands origins `2016-09-23` through `2017-09-18` are excluded because post-379-day-gap contiguous context is only `1..361 < 365` days, yielding **`26 + 49*4 = 222` valid test origins**).
- **Exact-Lead Scoring & Weekly Alignment:**
  - Evaluate strictly at lead times `H in [7, 30, 90, 180, 365]` days (exact target date `origin + H`, not averaged over `1..H`).
  - Score **only against genuine uninterpolated observations (`observed == True`)**:
    - Daily wells: exact date match `target_date` (`USA` yields `47, 47, 48, 49, 49` hits across `[7, 30, 90, 180, 365]` d due to 2 internal missing days).
    - Weekly wells (`Sweden_1`, `Sweden_2`): unique nearest genuine observation within `±3` days of `target_date` (`49/49` hits across all 5 leads).

### Step 5: Naive Baselines
- Evaluate three causal statistical baselines strictly using genuine `observed == True` measurements on the identical `222`-origin Step 4 schedule (`1,105` matched target slots; `5` internal `USA` missing slots excluded identically):
  - **Persistence:** $\hat{y}(o + H) = y(o)$, where $y(o)$ is the genuine observation at origin $o$. Captures short-term aquifer autocorrelation (`7–30` d) but ignores seasonal phase and long-term drift (worst at `180` d, half a cycle out of phase).
  - **Seasonal Naive:** $\hat{y}(o + H) = y(t_{\text{prev}})$, where $t_{\text{prev}}$ is the latest genuine observation $\le (o + H - 365\text{ d})$. Assumes strict year-over-year stationarity; at $H = 365$ days, $t_{\text{prev}} = o$ on daily wells, so Seasonal Naive converges mathematically to Persistence.
  - **Day-of-Year (DOY) Climatology:** $\hat{y}(o + H) = \bar{y}_{\text{DOY}\pm 7}$ computed strictly from `Training` genuine observations (`Date < cal_end - 2 years`) within a cyclic $\pm 7$-day day-of-year window. Stable at long horizons (`90–365` d) but cannot adapt to multi-year droughts or regime shifts (`Netherlands` test `MASE > 1.6`).
- **Evaluation & Scale-Aggregation Note:** Report `MAE`, `RMSE`, training-only `MASE`, and `KGE` separately by `(Well, Model, Horizon)`. Pooled `KGE` across wells spanning `11 m` to `375 m` elevation inflates correlation to `~1.0`, so aggregate horizon comparisons report `Mean_Well_KGE` alongside well-level metrics.

### Step 6: Zero-Shot Time Series Foundation Models
- Evaluate **Google TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`)**, **Amazon Chronos-2 (`amazon/chronos-2`)**, and **Salesforce Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`)** strictly in zero-shot mode (zero fine-tuning on groundwater data) under the verified Step 4 rolling-origin protocol (`222` valid test origins, `1,105` exact-lead observed targets, plus `123` pre-test `Conformal_Calibration` origins / `494` matched calibration slots for leak-free Step 9 preparation).
- **Shared Evaluation Interface (`src/evaluation/tsfm_evaluation.py`):** Loads causal daily-grid histories (`Date <= origin`, max `2,048` d, no bridging gaps `> 30` d, minimum `365` non-null days; internal `5..30` d `USA` gaps preserved cleanly as `NaN` in source tasks), scores exact lead horizons `[7, 30, 90, 180, 365]` d via `Q50` (`Prediction = Q50`, `Point_Forecast_Raw` logged alongside `Q10..Q90`), verifies 9 leakage/quantile/alignment checks, and compares against Step 5 baselines.
- **Step 6B — TimesFM 2.5 Configuration (`src/models/timesfm_model.py`, `notebooks/06_TimesFM_ZeroShot.ipynb`):** Uses `timesfm[torch]==2.0.2` with `ForecastConfig(max_context=2048, max_horizon=512, normalize_inputs=True, per_core_batch_size=1, use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True)` to prevent discrete-quantile interval collapse, with CUDA OOM batch backoff and explicit CPU/GPU device verification.
- **Step 6C — Chronos-2 Configuration (`src/models/chronos_model.py`, `notebooks/07_Chronos_ZeroShot.ipynb`):** Uses `chronos-forecasting>=2.0` (`Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")`, `allow_cpu=False` default so CPU is never silently substituted) with native single-pass `prediction_length=365`, 3D tensor `(B, 1, T)` length-bucketed batching, preserved interior `NaN` masking on `USA`'s uninterpolated `5..30` d gaps, raw unmodified `Q10..Q90` quantile extraction via `predict_quantiles()`, CUDA OOM halving recovery, and conditional comparison against `step06_timesfm_metrics.csv` when synced.
- **Step 6D — Moirai 1.1-R Base Configuration (`src/models/moirai_model.py`, `notebooks/08_Moirai_ZeroShot.ipynb`):** Runs strictly in an **isolated runtime** (`uni2ts==2.0.0`, `numpy~=1.26.0`, `einops==0.7.*`, `scipy~=1.11.4`, with a Colab session restart guard before `uni2ts` imports) loading `MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base")` on CUDA (`allow_cpu=False`). Contexts are packaged into daily GluonTS `ListDataset(..., freq="D")` buckets by exact length (`391..1,142` d for `Netherlands`, `2,048` d for the other four wells) with `patch_size="auto"`, `num_samples=100` (`seed=42`), empirical `Q10..Q90` (`Q50` as standardized `Prediction`, sample mean preserved as `Point_Forecast_Raw`), and recursive CUDA OOM batch halving.
- **Step 6E — Cross-Model Zero-Shot Comparison (`src/evaluation/zeroshot_comparison.py`, `notebooks/09_ZeroShot_Comparison.ipynb`):** Audits exported Step 5 and Steps 6B–6D CSVs and execution logs (`step06e_missing_files_audit.csv`), verifies zero duplicates and exact `1,105`-target alignment (`step06e_validation_checks.csv`), and scores both point accuracy (`MAE`, `RMSE`, training-only `MASE`, `KGE`, `Mean_Well_KGE`) and uncalibrated probabilistic accuracy (`WIS`, `PICP_80/60/40`, `Mean_Width_80/60/40`, `Quantile_Crossing_Rate`) across all available genuine models, generating `step06_model_comparison.csv`, `step06_probabilistic_comparison.csv`, and 5 300-DPI figures once Colab GPU TSFM outputs are synced.

### Step 7: Fine-Tuning and Deep Learning Baselines
- **Step 7A Feasibility & Design (`reports/step07a_finetuning_*.md`):**
  - Chronological four-way separation preserves Step 9 independence: split Step 4's `Training` period (`Date < Val_Conformal_Start`) into `Train_Fit` (`< Train_End - 1 year`) and `Train_Val` (final `1` year of `Training`), keeping the reserved 2-year `Val_Conformal` window (`[calibration_end - 2y, calibration_end]`) and `Test` 100% untouched by gradients, early stopping, and hyperparameter selection.
  - **Primary TSFM Fine-Tuning Candidate:** **Amazon Chronos-2 (`amazon/chronos-2`) Global LoRA** via `Chronos2Pipeline.fit(finetune_mode="lora", prediction_length=365)` across pooled `Train_Fit` segments (preserving quantile loss & `Q10..Q90` outputs, fitting comfortably on Colab T4 15 GB with `fp16=True`).
  - **Conditional / Non-Fine-Tuned TSFMs:** PyPI `timesfm==2.0.2` lacks `.fit()` (`decode()` wraps `torch.no_grad()`; HF LoRA requires switching to `google/timesfm-2.5-200m-transformers` with native `horizon_length=128`), and `uni2ts==2.0.0` Moirai fine-tuning requires Hydra CLI + Arrow datasets in isolated `numpy 1.26` over 91M weights; both remain zero-shot + Step 9 conformalized unless explicitly approved as extensions.
  - **Local Deep Learning Benchmarks:** Implement pure PyTorch quantile **`LSTM`**, **`N-HiTS`**, and **`TFT`** trained on `Train_Fit` z-score standardized histories using masked multi-quantile pinball loss strictly over genuine `observed == True` targets.
- **Step 7B-1 Shared Splits & Chronos-2 LoRA Pipeline (`src/evaluation/finetuning_splits.py`, `src/models/chronos_finetune.py`, `notebooks/10_Chronos2_FineTuning.ipynb`):** Enforces chronological 4-way splits (`Train_Fit < Train_Val < Val_Conformal < Test`), fits scalers strictly on `Train_Fit` genuine observations, masks all interpolated/missing rows to `np.nan` in `target_observed_only` (`Interpolated_Points_In_Target = 0`), builds independent per-well training/validation inputs, inspects live `Chronos2Pipeline.fit` + `named_modules()`, and verifies a tiny 4-step LoRA smoke test (`r=8`, `alpha=16`, `fp16=True`, weight delta + checkpoint reload checks) before any full training run.
- **Step 7B-2 Pure-PyTorch Quantile Deep Learning Baselines (`src/models/deep_learning_models.py`, `notebooks/11_Deep_Learning_Baselines.ipynb`):** Implements three independent quantile architectures (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`) trained causally on `Train_Fit` windows extracted per well without cross-well concatenation, with cumulative `softplus` `NonCrossingQuantileProjection` (`Q10..Q90` anchored at `Q50`) and `MaskedPinballLoss` excluding all interpolated/missing targets; validated via CPU + `cuda:0` (RTX 2050) 1-batch smoke tests (`39/39 PASS`) prior to full training.
- **Step 7C Chronos-2 Global LoRA GPU Verification & Training Pipeline (`src/models/chronos_finetune.py`, `notebooks/12_Chronos2_Global_LoRA_Training.ipynb`):** Upgrades `train_chronos_global_lora()` with conservative batching (`batch_size=4` + OOM halving backoff), `r=8`, `alpha=16`, `prediction_length=365`, `seed=42`, `Train_Fit`-only gradient updates across all 5 wells, `Train_Val` early stopping (`patience=5`), and export/verification of `best_lora_checkpoint/`, `final_lora_adapter/`, `training_config.json`, `training_history.csv`, `validation_history.csv`, `execution_log.csv`, `gpu_memory_report.json`, and `validation_checks.csv` under `models/step07/chronos2_global_lora/` (pending live Colab T4 execution).
- **Step 7D Full Deep Learning GPU Training (`src/models/deep_learning_models.py --train-all`, `models/step07/quantile_{lstm,nhits,tft}/`):** Executed full CUDA training on local NVIDIA GeForce RTX 2050 (`cuda:0`, `batch_size=16`, `stride_days=7`, `max_epochs=60`, `early_stopping_patience=8`, `seed=42`, `AdamW(lr=1e-3)` + `ReduceLROnPlateau`) across `2,619` `Train_Fit` and `258` `Train_Val` windows; early stopped cleanly on `Train_Val` (`QuantileLSTM` best ep `8` val=`0.165043`, `QuantileNHiTS` best ep `3` val=`0.190442`, `QuantileTFT` best ep `1` val=`0.177685`) with `0.0` checkpoint reload loss diff and `24/24` validation checks `PASS`.
- **Step 7E Unified Training Checkpoint Audit (`src/evaluation/training_audit.py`, `reports/step07e_unified_training_audit.md`):** Performed non-destructive read-only inspection and full `258`-window `Train_Val` verification (`(258, 365, 9)` monotonic `Q10..Q90`, exact weight reload diff `0.0`, `Best_Val_Loss` reproduction within `2.05e-07`, `5/5` leakage checks + `18/18` DL checks `PASS`) while explicitly flagging `models/step07/chronos2_global_lora/` (`9/9` files) as `PENDING_COLAB_GPU`.

### Step 8: Accuracy Evaluation
- Report `MAE`, `RMSE`, `MASE` (denominator computed strictly on `training` observations prior to the 2-year validation split), and `KGE` (Kling–Gupta Efficiency) per well, lead time, and model.

### Step 9: Prediction-Interval Calibration (Leak-Free Protocol)
- **Strict Separation:** Conformal nonconformity corrections are computed **exclusively on rolling origins inside the last 2 years of the calibration period** (`calibration_end - 2 years` to `calibration_end`, yielding `123` scheduled / `122` active pre-test origins and `494` genuine observed target slots per probabilistic model).
- **Zero Test Leakage:** Test observations are **never** used to compute conformal quantiles, select grouping strategies, or adjust raw intervals prior to independent Test evaluation.
- **Step 9A (`src/calibration/calibration_preparation.py`, `notebooks/09A_Calibration_Data_Preparation.ipynb`):** Performs read-only verification of target parity (`0.00e+00 m`), completeness (`494/494`), quantile ordering, strict chronological boundary separation, and exclusion of the three deterministic Step 5 baselines (`N/A`).
- **Step 9B (`src/calibration/conformal_calibration.py`, `notebooks/09B_Conformal_Calibration.ipynb`):** Applies symmetric Conformalized Quantile Regression (CQR, $E_i^{(\\alpha)} = \\max(\\hat{q}_{\\text{low}, i} - Y_i, Y_i - \\hat{q}_{\\text{high}, i})$) with finite-sample order-statistic threshold $k = \\lceil (n + 1)(1 - \\alpha) \\rceil$ across nominal levels `(80%, 60%, 40%)` (and $+\\infty$ small-$n$ guard when $k > n$). Compares `Global` (`n=494`), `Horizon_Wise` (`n=62..121`), and `Well_Horizon` (`n=12..25`) strictly inside `Conformal_Calibration`; selects **`Horizon_Wise`** as primary due to finite-sample adequacy (`n >= 62`, discretization grain `<= 1.59%`, `margin >= 11`) while avoiding `Well_Horizon` small-$n$ (`n=12`) tail inflation and preserving `Global`/`Well_Horizon` as comparators. Enforces quantile monotonicity via anchored cumulative envelope around fixed median `Q50_Cal == Q50_Raw`.
- **Step 9C (Held-Out Test Evaluation):** Evaluates raw vs. calibrated intervals on the independent `Test` period (`n=1,105`) across `80%`, `60%`, and `40%` nominal levels using `PICP`, mean interval width, Weighted Interval Score (`WIS`), and quantile crossing rate without refitting conformal parameters.

### Step 10: Comparative Analysis & Reporting
- Synthesize horizon decay (short vs. long leads), aquifer-setting effects, block-bootstrap confidence intervals over test origins, and limitations in `reports/results_summary.md`.

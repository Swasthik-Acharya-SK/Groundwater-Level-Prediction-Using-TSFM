# METHODOLOGY COMPLETION PLAN (STEPS 1–10)

Each step will follow the mandatory **A. Explain → B. Inspect → C. Plan → D. Implement → E. Execute → F. Verify → G. Document → H. Presentation** workflow, pausing for your review and confirmation before advancing.

---

### Stage 0: Project Foundation & Config (Prerequisite)
- **Goal:** Create `Groundwater_TSFM_Project/`, `requirements.txt`, `.gitignore`, `README.md`, `config/project_config.py`, and initial `reports/methodology.md` + `reports/experiment_log.md`.
- **Key Decisions Fixed:** Centralize well names, `LEADS = [7, 30, 90, 180, 365]`, `STEP = 30`, `MAX_GAP = 30`, `MIN_CTX = 365`, daily/weekly gap limits, IQR threshold, random seeds, and environment flags (`Colab` vs `VS Code / local`).

### Step 1: Dataset Collection and Understanding (`01_Data_Exploration.ipynb`)
- **Goal:** Clone/fetch `gwmodeling/challenge` into `data/raw/`, build `src/data/data_loader.py` & `src/data/data_validation.py`, verify exact row counts (including resolving the `Sweden_1` `1046` vs `1044` duplicate-date discrepancy), document units/aquifer settings in `data/metadata/`, and produce clean Notebook `01` following Section 14.
- **Environment:** Local Python / VS Code (or Colab).

### Step 2: Data Preprocessing and Quality Control (`02_Data_Preprocessing.ipynb`)
- **Goal:** Implement `src/data/preprocessing.py` (replacing the stub with full Section 5 header & verified logic). Standardize daily grids for both calibration and full records consistently, interpolate short gaps only (`<= 4` daily / `<= 7` weekly — or approved rule), flag spikes with one consistent IQR multiplier (`1.5 * IQR`), preserve `observed`/`interpolated`/`spike` flags, fit `StandardScaler` on calibration original observations only, and save `data/processed/`.
- **Environment:** Local Python / VS Code & Colab.

### Step 3: Aquifer Descriptors and Exploratory Analysis (combined in `01`/`02` or dedicated helper)
- **Goal:** Implement `src/features/aquifer_descriptors.py` to compute and **re-verify** Slide 14's descriptors (seasonal amplitude, linear trend, inter-annual std, ACF at 365d, e-folding lag) + generate publication-quality comparison plots in `results/graphs/` and `presentation/figures/`.
- **Environment:** Local Python / VS Code.

### Step 4: Experimental Design (`03_Experimental_Design.ipynb`)
- **Goal:** Implement unified chronological splits (Training / 2-year Calibration Validation / Test), rolling-origin schedule (`STEP=30`, `MAX_GAP=30`, `MIN_CTX=365`, producing the `222` valid origins), `±3` day observation matching for weekly Sweden wells, and leak-free context builders using `full` history up to `origin` only. Save origin schedule & validation audit to `data/metadata/` and `results/tables/`.
- **Environment:** Local Python / VS Code.

### Step 5: Baseline Forecasting (`04_Baseline_Models.ipynb`)
- **Goal:** Implement `src/models/baselines.py` (Persistence, Seasonal Naive, Day-of-Year Climatology) on the exact `222`-origin schedule and `±3d` weekly rule; compute exact-lead `MAE`, `RMSE`, training-only `MASE`, and `KGE` (`src/evaluation/point_metrics.py`), reconciling results cleanly against Slide 18–19.
- **Environment:** Local Python / VS Code.

### Step 6: Zero-Shot Time Series Foundation Models (`05_TimesFM_Forecasting.ipynb`, `06_Chronos_Forecasting.ipynb`, `07_Moirai_Forecasting.ipynb`)
- **Goal:**
  1. Re-implement & verify **TimesFM 2.5 (200M)** (`src/models/timesfm_model.py`) with both `use_continuous_quantile_head=False` and `True` on the unified `222` origins and exact-lead scoring (verifying Slides 20–24).
  2. Verify environment/API compatibility and implement **Chronos** (`src/models/chronos_model.py`) and **Moirai** (`src/models/moirai_model.py`) zero-shot forecasting on the exact same `222` origins and context rules.
  3. Document exact model versions, context/horizon limits, quantile outputs, and GPU memory usage.
- **Environment:** Google Colab (GPU) for inference; outputs saved to `results/predictions/` for local analysis.

### Step 7: Fine-Tuning and Local Deep Learning Models (`08_Deep_Learning_Models.ipynb`)
- **Goal:** Implement local DL comparisons (**LSTM**, **N-HiTS**, **TFT** with quantile outputs in `src/models/deep_learning_models.py`) and investigate feasible TSFM fine-tuning strategies (per-well / pooled) using the reserved **last 2 years of calibration** for validation and calibration-only scalers. Run small sanity tests before full training.
- **Environment:** Google Colab (GPU).

### Step 8: Unified Accuracy Evaluation (`09_Evaluation_and_Calibration.ipynb`)
- **Goal:** Score all models identically at exact lead times `[7, 30, 90, 180, 365]` using `MAE`, `RMSE`, training-only `MASE`, and `KGE` (`src/evaluation/point_metrics.py`), separated by well and lead time. Save unified tables to `results/metrics/` and `results/tables/`.
- **Environment:** Local Python / VS Code.

### Step 9: Prediction-Interval Calibration (`09_Evaluation_and_Calibration.ipynb`)
- **Goal:** Implement `src/evaluation/interval_metrics.py` (80%, 60%, 40% PICP, mean width, proper multi-interval WIS, quantile crossing rate) and `src/evaluation/conformal_calibration.py` using the approved leak-free chronological calibration split (fixing Cell 91's `calibration_df` bug and Cell 89's column-matching bug).
- **Environment:** Local Python / VS Code.

### Step 10: Comparative Analysis, Visualization & Academic Reporting
- **Goal:** Implement `src/visualization/forecasting_plots.py` and `src/visualization/comparison_plots.py`, perform horizon-wise and aquifer-descriptor correlation analysis + block bootstrap uncertainty estimates over origins, update `reports/results_summary.md`, and export final slide-ready figures to `presentation/figures/`.
- **Environment:** Local Python / VS Code.

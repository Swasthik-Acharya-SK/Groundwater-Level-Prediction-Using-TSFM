# EXPERIMENT LOG — Groundwater Level Prediction Using TSFMs

This log records only **verified** executions, configurations, outputs, and discrepancies. No pending or hypothetical metrics are recorded as completed.

---

## Entry 001 — Phase-1 Artifact Audit (Baseline Reference)
- **Date:** 2026-12-13
- **Materials Audited:** `media_1797169639620_0bf05e6e.pptx` (28 slides), `ground_water_analysis_Phase_1_(2)_(2).ipynb` (94 cells), `preprocessing.py` stub.
- **Status:** Audited and archived in [PROJECT_AUDIT.md](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/reports/PROJECT_AUDIT.md).
- **Key Findings:**
  - Notebook executed in Google Colab CPU (`PyTorch 2.14.1+cpu`, `timesfm==2.0.2`, `NumPy 2.4.6`, `Pandas 2.2.3`) with `235` origins and cumulative `1..H` averaging in Cell 89.
  - Phase-1 slides report companion-script results (`222` origins, exact-lead scoring, `±3d` weekly matching, aquifer descriptors, KGE, continuous quantile head) whose source scripts were not uploaded.
  - Several bugs identified in the older notebook (Cell 43 leaky MASE export, Cell 65/25 gap-limit mismatch, Cell 85 post-calibration context truncation, Cell 91 evaluating `calibration_df` instead of `test_df`).
- **Action Taken:** All Phase-1 metrics are treated as **historical Phase-1 reference only** and will be independently reproduced and verified under the unified clean pipeline.

---

## Entry 002 — Stage 0: Project Foundation & Centralized Config
- **Date:** 2026-12-13
- **Environment:** Local Windows (Python 3.15.1, Git 2.56.1)
- **Files Created:**
  - `README.md`
  - `requirements.txt`
  - `.gitignore`
  - `config/project_config.py`
  - `reports/methodology.md`
  - `reports/experiment_log.md`
- **Confirmed Settings Locked:**
  - `MAX_GAP = 30`, `MIN_CTX = 365`, `STEP = 30`, `LEADS = [7, 30, 90, 180, 365]`, `±3`-day weekly matching.
  - `1.5×IQR` spike flagging (no deletion); `<= 4` daily / `<= 7` weekly short-gap interpolation.
  - Leak-free conformal calibration using the **last 2 years of the calibration period** only.
- **Verification:** Verified via `python -m py_compile config\project_config.py` and `python -m config.project_config` (exited 0). Local Python 3.15.1 dependency check: `numpy 2.5.4`, `pandas 3.1.0`, `jupyter` installed; `scipy`, `sklearn`, `matplotlib`, `statsmodels`, `joblib`, `nbformat`, `ipykernel`, and GPU/TSFM packages (`torch`, `timesfm`, `chronos`, `uni2ts`, `pytorch_forecasting`) not installed locally.

---

## Entry 003 — Step 1: Dataset Collection, Virtual Environment & Data Validation
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `statsmodels 0.15.0`, `joblib 1.6.0`, `jupyter 1.1.1`, `nbformat 5.11.1`, `ipykernel 7.4.0`)
- **Files Created:**
  - `src/data/data_loader.py`
  - `src/data/data_validation.py`
  - `notebooks/01_Data_Exploration.ipynb` (25 cells; all 10 code cells executed with `success=true` in local Python 3.11.9 kernel)
  - Cloned `https://github.com/gwmodeling/challenge` into `data/raw/challenge/` (685 files, read-only)
- **Verified Outputs Generated:**
  - `data/metadata/step01_well_metadata.csv`
  - `results/tables/step01_calibration_summary.csv`, `step01_full_vs_calibration_summary.csv`, `step01_duplicate_audit.csv`, `step01_gap_audit.csv`, `step01_descriptive_stats.csv`
  - `results/graphs/` & `presentation/figures/`: `step01_raw_timeseries_all_wells.png`, `step01_calibration_vs_test_coverage.png`, `step01_head_distributions_by_well.png`
- **Verified Findings:**
  - `Netherlands` uses `Unnamed: 0` date column; `locations.csv` uses `;` delimiter and `,` decimal.
  - Confirmed **379-day gap** in `Netherlands` (`2015-09-10` -> `2016-09-23`) and **23-day gap** in `USA` (`2016-12-26` -> `2017-01-18`).
  - Resolved `Sweden_1/heads_full.csv` duplicate discrepancy (`1,046` rows vs. `1,044` unique dates): `2016-11-01` is an exact duplicate (`[241.51, 241.51]`), while `2017-06-13` has conflicting measurements (`241.58 m` vs. `241.32 m`, spread `0.26 m`).

---

## Entry 004 — Step 2: Data Preprocessing, Duplicate Sensitivity & Quality Control
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `joblib 1.6.0`). Note: `sklearn.__check_build._check_build` `.pyd` was blocked by Windows Application Control in `.venv`, so `CalibrationStandardScaler` provides exact pure-NumPy `ddof=0` standardization plus JSON/pkl persistence.
- **Files Created:**
  - `src/data/preprocessing.py`
  - `notebooks/02_Data_Preprocessing.ipynb` (22 cells; created via Notebook API, awaiting interactive Run All in Jupyter UI)
- **Verified Outputs Generated:**
  - `data/processed/{well}_calibration_processed.csv`, `{well}_full_processed.csv`, `{well}_outliers.csv`, `{well}_scaler.pkl`, `{well}_scaler.json` for all 5 wells
  - `results/tables/step02_preprocessing_summary.csv`, `step02_duplicate_resolution_log.csv`, `step02_sweden1_duplicate_sensitivity.csv`, `step02_outlier_summary.csv`, `step02_scaling_summary.csv`, `step02_validation_checks.csv`
  - `results/graphs/` & `presentation/figures/`: `step02_before_after_preprocessing.png`, `step02_missing_and_interpolation_summary.png`, `step02_spike_flagging_and_sweden1_conflict.png`
- **Verified Findings:**
  - All 5 wells pass zero-duplicate, exact flag-partition (`observed + interpolated + missing == 1`), `100%` observation-retention, boundary-gap preservation (`378` unfilled missing days in Netherlands, `22` in USA), and calibration-only scaler checks.
  - `Sweden_1` `2017-06-13` duplicate sensitivity (`mean=241.45` vs. `first=241.58` vs. `last=241.32`): test mean varies by only `±0.0005 m` (`241.3210` vs. `241.3215` vs. `241.3205`), while `mean` avoids the asymmetric `-0.35 m / +0.25 m` V-dip induced by `last`.

---

## Entry 005 — Step 3: Aquifer Descriptors & Metadata Extraction
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scipy 1.18.1`)
- **Files Created:**
  - `src/features/aquifer_descriptors.py`
  - `notebooks/03_Aquifer_Analysis.ipynb` (18 cells; created via Notebook API, awaiting interactive Run All in Jupyter UI)
- **Verified Outputs Generated:**
  - `data/metadata/step03_aquifer_metadata_complete.csv`
  - `results/tables/step03_aquifer_metadata_categorical.csv`, `step03_aquifer_metadata_numerical.csv`, `step03_metadata_completeness_audit.csv`, `step03_hydrological_descriptors.csv`, `step03_slide14_comparison.csv`
  - `results/graphs/` & `presentation/figures/`: `step03_aquifer_geography_and_metadata.png`, `step03_seasonal_cycles_and_acf_decay.png`, `step03_numerical_descriptors_comparison.png`
- **Verified Findings & Slide 14 Audit:**
  - Extracted documented metadata from `README.md`, `locations.csv`, and `scripts/table_01.tex`; confirmed hydraulic conductivity, transmissivity, and storativity are `Not Reported` across all five wells, and `Sweden_1` is omitted from `table_01.tex`.
  - Calibration-only descriptors match Slide 14 closely (`Inter_Annual_Std` exact on 4/5 wells: `0.042, 0.150, 0.447, 0.081`; `Trend` exact on 4/5 wells; `ACF_365` exact on `Sweden_1=0.362`, `Sweden_2=0.580`, `Germany=0.289`), with small transparent differences on `Netherlands`/`USA` `ACF_365` (`0.118` vs `0.121`, `0.461` vs `0.468`) and `e-fold` lag (`46` vs `51`, `70` vs `71`) due to preserving long gaps as `NaN` in Step 2.

---

## Entry 006 — Step 4: Experimental Design & Rolling-Origin Verification
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`). Step 3 notebook `03_Aquifer_Analysis.ipynb` verified executed (`exec=1..7`, `success=true`).
- **Files Created:**
  - `src/evaluation/experimental_design.py`
  - `notebooks/04_Experimental_Design.ipynb` (17 cells; created via Notebook API, awaiting interactive Run All in Jupyter UI)
- **Verified Outputs Generated:**
  - `results/tables/step04_origin_schedule.csv`, `step04_origin_summary.csv`, `step04_evaluation_windows.csv`, `step04_validation_checks.csv`
  - `results/graphs/` & `presentation/figures/`: `step04_rolling_origin_design.png`, `step04_forecast_horizon_timeline.png`
- **Verified Findings:**
  - Independently recalculated **222 valid test origins** (`Netherlands`: 26; `USA`, `Sweden_1`, `Sweden_2`, `Germany`: 49 each) and **13 excluded early Netherlands origins** (`2016-09-23` through `2017-09-18`, post-gap context `1..361 < 365` days after the 379-day gap).
  - Exact-lead genuine target hits: `26/26` (Netherlands), `47, 47, 48, 49, 49` (USA), `49/49` (`Sweden_1`, `Sweden_2` via unique `±3d` match; `Germany` exact).
  - Conformal calibration origins strictly inside last 2 years of calibration: `23–25` (7d), `21–24` (30d), `20–22` (90d), `16–19` (180d), `12–13` (365d). All 8 leakage/integrity checks passed (`True` across all 5 wells).

---

## Entry 007 — Step 5: Baseline Forecasting (Persistence, Seasonal Naive, DOY Climatology)
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`). Step 4 notebook `04_Experimental_Design.ipynb` verified executed (`exec=1..6`, `success=true`).
- **Files Created:**
  - `src/evaluation/point_metrics.py`
  - `src/models/baselines.py`
  - `notebooks/05_Baseline_Models.ipynb` (17 cells; created via Notebook API, awaiting interactive Run All in Jupyter UI)
- **Verified Outputs Generated:**
  - `results/tables/step05_baseline_predictions.csv` (`3,315` rows = `1,105` matched target slots × `3` models; `5` `USA` missing target slots excluded identically)
  - `results/tables/step05_baseline_metrics.csv`, `step05_baseline_summary.csv`, `step05_baseline_validation_checks.csv`
  - `results/graphs/` & `presentation/figures/`: `step05_model_performance_comparison.png`, `step05_wellwise_forecast_comparison.png`, `step05_forecast_examples.png`, `step05_error_distribution.png`
- **Verified Findings:**
  - Training-only MASE denominators: `Netherlands 0.0915 m`, `USA 0.8651 m`, `Sweden_1 0.2467 m`, `Sweden_2 0.6093 m`, `Germany 0.2645 m`.
  - Overall (`1,105` targets/model): DOY Climatology `MAE 0.3617 / RMSE 0.5548 / Mean_Well_KGE 0.4848`; Seasonal Naive `MAE 0.3986 / RMSE 0.6684 / Mean_Well_KGE 0.4937`; Persistence `MAE 0.4519 / RMSE 0.7522 / Mean_Well_KGE 0.3221`.
  - Persistence is best at `7 d` in `5/5` wells (`RMSE 0.0442–0.2301 m`, `MASE 0.1722–0.3911`, `KGE 0.8484–0.9823`) and at `30 d` in `3/5` wells; DOY Climatology or Seasonal Naive wins from `90 d` onward (except `Sweden_1` at `365 d`, where Persistence `0.2238` and Seasonal Naive `0.2244` nearly coincide).

---

## Entry 008 — Step 6 Pre-Flight: TSFM Compatibility Audit
- **Date:** 2026-12-13
- **Hardware Checked:** Local GPU detected via `nvidia-smi`: `NVIDIA GeForce RTX 2050` (4,096 MiB VRAM, Driver `610.91`, CUDA `13.3`). Colab GPU not accessible from local IDE session.
- **Compatibility Findings (`reports/step06_compatibility_report.md`):**
  - Combined install of `torch`, `timesfm==2.0.2`, `chronos-forecasting`, and `uni2ts` failed (`numpy-1.26.4` source build error / `ResolutionImpossible`).
  - `timesfm[torch]==2.0.2` and `chronos-forecasting==3.0.0` resolve on Python 3.15 `.venv` only with **CPU** `torch-2.15.0` (no `cu128` `cp315` wheel on PyTorch index). `torch-2.11.0+cu128` exists for Python 3.11.9, but Python 3.11 hits Windows Application Control DLL blocks in sandboxed runs.
  - `uni2ts` (`1.1.0–2.0.0`) strictly pins `numpy~=1.26.0` and `einops==0.7.*`, failing on Python 3.15 and conflicting with `chronos-forecasting 3.0.0` (`einops>=0.7`, resolves `0.8.2`) and `numpy 2.x`.
- **Step 6A Plan Completed (`reports/step06_implementation_plan.md`):**
  - Verified isolated `uv pip install --dry-run` resolution across the three empty Python 3.11.9 `.envs/` folders (`timesfm`: 30 pkgs; `chronos`: 49 pkgs; `moirai`: 79 pkgs with `numpy==1.26.4`, `einops==0.7.0`, `torch==2.4.1`, `gluonts==0.14.3`, `uni2ts==2.0.0`).
  - Confirmed target checkpoints (`google/timesfm-2.5-200m-pytorch`, `amazon/chronos-2`, `Salesforce/moirai-1.1-R-base`), shared Step 4/5 evaluation interface, and sequential rollout order (`6B TimesFM -> 6C Chronos-2 -> 6D Moirai -> 6E Comparison`).
- **Status:** Step 6A Compatibility & Implementation Plan complete; ready for Step 6B (TimesFM 2.5) upon approval.

---

## Entry 009 — Step 6B: Shared TSFM Evaluator & TimesFM 2.5 Implementation (Local Contract Verified; Colab GPU Run Pending)
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `nbformat 5.11.1`; `torch` & `timesfm` not installed locally — Colab GPU runtime is primary inference target).
- **Files Created:**
  - `src/evaluation/tsfm_evaluation.py`
  - `src/models/timesfm_model.py`
  - `notebooks/06_TimesFM_ZeroShot.ipynb` (22 cells: 13 markdown, 9 code; 0 fabricated outputs)
- **Verified Checks (Locally Executed):**
  - `py_compile` passed for `src/evaluation/tsfm_evaluation.py` and `src/models/timesfm_model.py`.
  - `python -m src.evaluation.tsfm_evaluation` verified `222` Test origins (`1,105` matched targets), `123` pre-test `Conformal_Calibration` origins (`494` matched targets), `126` excluded/out-of-window slots logged, and exact Step 5 MASE denominators. Also discovered `53` `USA` contexts contain `50..63` internal `NaN` days (`5..30` d gaps not interpolated in Step 2), handled natively within causal bounds by TimesFM's internal preprocessing.
  - `python -m src.models.timesfm_model` verified runtime inspection (`device=torch_not_installed`) with graceful exit when `timesfm` is absent.
  - `nbformat` validation and `ast.parse` verified all 9 code cells in `notebooks/06_TimesFM_ZeroShot.ipynb`.
  - In-memory contract test (`save_outputs=False` with injected shape-contract mock) verified CUDA OOM fallback, `1,105` exact Step-5-aligned Test rows, `494` pre-test Conformal rows, **10/10** validation checks (`PASS`, including `Zero_Failed_Origins`), and all 4 figure rendering pipelines without writing fabricated CSVs/PNGs to `results/`.
  - Completed pre-Colab inspection & compatibility audit (`reports/step06b_timesfm_inspection_report.md`): hardened `from_pretrained` signature for `timesfm==2.0.2`, scoped CUDA peak VRAM tracking to inference, added Drive nested-folder discovery + `importlib.invalidate_caches()` in `06_TimesFM_ZeroShot.ipynb`.
- **Pending Colab GPU Execution:** Real `google/timesfm-2.5-200m-pytorch` inference (`step06_timesfm_predictions.csv`, `metrics.csv`, `summary.csv`, `validation_checks.csv`, `execution_log.csv`, `conformal_predictions.csv`, and 4 PNGs) requires running `notebooks/06_TimesFM_ZeroShot.ipynb` on Google Colab GPU.

---

## Entry 010 — Step 6C: Amazon Chronos-2 Zero-Shot Implementation (Local Contract Verified; Colab GPU Run Pending)
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `chronos-forecasting` and CUDA `torch` not installed locally — Google Colab GPU runtime is primary target, isolated from Moirai's `uni2ts` / `numpy~=1.26.0` env).
- **Files Created:**
  - `reports/step06c_chronos_inspection_report.md`
  - `src/models/chronos_model.py` (`Chronos2Pipeline`, `amazon/chronos-2`, `allow_cpu=False`, recursive CUDA OOM halving, native interior `NaN` preservation, conditional TimesFM comparison)
  - `notebooks/07_Chronos_ZeroShot.ipynb` (20 cells: 11 markdown, 9 code; 0 fabricated outputs)
- **Verified Checks (Locally Executed):**
  - `py_compile` passed for `src/models/chronos_model.py`.
  - `python -m src.models.chronos_model` verified runtime check (`device=torch_not_installed`) cleanly exiting `0`.
  - `nbformat` validation and `ast.parse` verified all 9 code cells in `notebooks/07_Chronos_ZeroShot.ipynb`.
  - Contract test (`save_outputs=False` with mocked `Chronos2Pipeline.predict_quantiles`) verified recursive CUDA OOM batch-halving (`4 -> 2 -> 1`), length-bucketed batching (`51` Netherlands, `74` USA, `73` Sweden_1, `73` Sweden_2, `74` Germany origins), `1,105` Step-5-aligned Test rows, `494` pre-test Conformal rows, **10/10** validation checks (`PASS`), and 4 figure renders in memory.
- **Pending Colab GPU Execution:** Real `amazon/chronos-2` inference (`step06_chronos_predictions.csv`, `metrics.csv`, `summary.csv`, `validation_checks.csv`, `execution_log.csv`, `conformal_predictions.csv`, and 4 PNGs) requires running `notebooks/07_Chronos_ZeroShot.ipynb` on Google Colab GPU.

---

## Entry 011 — Step 6D: Salesforce Moirai 1.1-R Base Implementation (Isolated Design; Local Contract Verified)
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; `uni2ts` & CUDA `torch` not installed locally — dedicated isolated Google Colab GPU runtime with `uni2ts==2.0.0`, `numpy~=1.26.0`, `einops==0.7.*`, `scipy~=1.11.4` required).
- **Files Created:**
  - `reports/step06d_moirai_inspection_report.md` (mandatory pre-implementation audit + isolated API verification)
  - `src/models/moirai_model.py` (`Salesforce/moirai-1.1-R-base`, `MoiraiModule` + `MoiraiForecast`, `GluonTS ListDataset freq='D'`, `patch_size='auto'`, `num_samples=100`, `seed=42`, `allow_cpu=False`, OOM halving `batch -> batch//2 -> 1`, `Q10..Q90` + `Q50` point + `Point_Forecast_Raw = sample mean`)
  - `notebooks/08_Moirai_ZeroShot.ipynb` (26 cells across all 13 required sections; `numpy 1.26.x` Colab session restart guard; 0 fabricated outputs)
- **Verified Checks (Locally Executed):**
  - `py_compile` passed for `src/models/moirai_model.py`.
  - Isolation / missing-dependency guard verified (`load_moirai_module(allow_cpu=False)` raises `ImportError` / `RuntimeError` cleanly without silent CPU fallback).
  - `nbformat` validation and `ast.parse` verified all 12 code cells in `notebooks/08_Moirai_ZeroShot.ipynb` (`0` fake outputs).
  - In-memory contract test (`save_outputs=False` with mocked `MoiraiForecast` + GluonTS `ListDataset`) verified OOM halving (`4 -> 2 -> 1`), context-length bucketing across all 5 wells (`1,105` Step-5-aligned Test rows, `494` pre-test Conformal rows), **10/10** validation checks (`PASS`), and 4 figure renders in memory.
- **Pending Colab GPU Execution:** Real `Salesforce/moirai-1.1-R-base` inference (`step06_moirai_*.csv` and 4 PNGs) requires running `notebooks/08_Moirai_ZeroShot.ipynb` in a **fresh isolated** Google Colab GPU runtime.

---

## Entry 012 — Step 6E: Unified Cross-Model Zero-Shot Comparison Pipeline & Disk Audit
- **Date:** 2026-12-13
- **Environment:** Project `.venv` (Python 3.15.1; Jupyter kernel executed via workspace `.venv\share\jupyter` and scratch runtime dir).
- **Files Created:**
  - `reports/step06e_comparison_audit_report.md`
  - `src/evaluation/zeroshot_comparison.py`
  - `notebooks/09_ZeroShot_Comparison.ipynb` (12 cells; all 5 code cells executed cleanly `exec=1..5`)
- **Genuine On-Disk Outputs Exported:**
  - `results/tables/step06e_missing_files_audit.csv` (`34` artifacts audited: `4/4` Step 5 files `PRESENT`, `30/30` Step 6B–6D CSV/PNG outputs `MISSING_PENDING_COLAB`)
  - `results/tables/step06e_validation_checks.csv` (`Step5_Baselines_Present=PASS`, `No_Duplicate_Model_Targets=PASS`, `No_Missing_Or_NaN_Predictions=PASS`, `Identical_1105_Targets_Across_All_Models=PASS`, `Zero_Leakage_And_Observed_Targets_Only=PASS`; `TIMESFM/CHRONOS/MOIRAI/Complete_All_3_TSFMs_Present = PENDING_COLAB_GPU`)
  - `results/tables/step06e_available_models_comparison.csv` (strictly Step 5 `Baselines_Only_TSFMs_Pending` reference; zero fake TSFM metrics or PNGs created)
- **Contract Verification (`verify_step06e_pipeline.py`):**
  - `py_compile`, `nbformat`, `ast.parse`, analytical `WIS` tests, duplicate-target rejection test, and full 6-model temp-directory contract test (`WIS`/`PICP`/`MAE`/`RMSE`/`MASE`/`KGE` tables + all 5 300-DPI PNGs in isolated temp dir) all **PASSED** (`exit 0`).
- **Status:** Step 6E comparison & audit infrastructure complete and verified locally; awaiting Colab GPU runs of `06`, `07`, and `08` to populate full 6-model tables and figures before proceeding to **Step 7**.

---

## Entry 013 — Step 7A: TSFM Fine-Tuning Feasibility Audit & Experimental Design
- **Date:** 2026-12-14
- **Environment:** Project `.venv` (`Python 3.15.1`) + `.envs/timesfm` (`Python 3.11.9`, `timesfm==2.0.2` inspection). No Step 7 training executed; Steps 0–6E preserved untouched.
- **Reports Created:**
  - `reports/step07a_finetuning_feasibility_report.md`
  - `reports/step07a_finetuning_experimental_design.md`
  - `reports/step07a_finetuning_implementation_plan.md`
- **Verified Audit Findings:**
  - Direct inspection of `timesfm==2.0.2` (`TimesFM_2p5_200M_torch_module.decode()` runs inside `with torch.no_grad():`; no `.fit()` method) confirms official LoRA requires migrating to `google/timesfm-2.5-200m-transformers` (`Transformers >= 4.57`, native `horizon_length=128`).
  - `Chronos2Pipeline.fit(finetune_mode="lora", prediction_length=365)` provides native quantile-preserving PEFT adaptation compatible with Colab T4 (15 GB).
  - `uni2ts==2.0.0` Moirai lacks a Python `.fit()` API, requiring Hydra CLI + `SimpleDatasetBuilder` Arrow datasets inside isolated `numpy~=1.26.0`.
  - Audited `Train` splits (`< Val_Conformal_Start`): `Netherlands` `5,001d` (`4,965` obs, `143` stride-30 windows), `USA` `4,683d` (`4,575` obs, `132` windows), `Sweden_1` `4,744d` (`678` weekly obs + `4,066` interp, `134` windows), `Sweden_2` `4,744d` (`678` weekly obs + `4,066` interp, `134` windows), `Germany` `4,627d` (`4,627` obs, `130` windows). Verified strict 4-way chronology (`Train_Fit < Train_Val < Val_Conformal < Test`) with zero overlaps (`verify_step07a_splits.py` PASS).
- **Status:** Step 7A complete; awaiting user approval on Step 7B architecture (`Chronos-2 Global LoRA` + pure PyTorch quantile `LSTM`/`N-HiTS`/`TFT`) before writing Step 7B modules or launching training.

---

## Entry 014 — Step 7B-1: Shared Fine-Tuning Data Prep & Chronos-2 Global LoRA Smoke Pipeline
- **Date:** 2026-12-14
- **Environment:** Project `.venv` (`Python 3.15.1`). Full Colab GPU smoke test execution pending (`chronos-forecasting` + `peft` + CUDA `torch` require Colab GPU runtime).
- **Files Created:**
  - `src/evaluation/finetuning_splits.py` (4-way partitions, `Train_Fit`-only scalers, Step 3 aquifer metadata preservation, `target_observed_only` interpolation masking, 6 automated leakage checks)
  - `src/models/chronos_finetune.py` (`inspect_chronos_finetune_api()`, `run_chronos_lora_smoke_test()`, OOM halving backoff, `train_chronos_global_lora()` prepared cleanly without triggering full training)
  - `notebooks/10_Chronos2_FineTuning.ipynb` (12 cells covering Colab GPU/PEFT setup, Phase 2 split validation, Phase 3 API & `named_modules()` audit, and Phase 5 4-step LoRA smoke test only)
  - `reports/step07b1_chronos_implementation_report.md`, `reports/step07b1_chronos_smoke_test_report.md`
- **Verified Checks (Locally Executed):**
  - `python -m src.evaluation.finetuning_splits`: **6/6** leakage checks `PASS`; verified `5` independent `Train_Fit` (`14,324` obs) & `5` `Train_Val` (`1,199` obs) sequences (`Interpolated_Points_In_Target = 0`), plus `58` causal `Train_Val` evaluation origins.
  - `py_compile`, `nbformat`, and `ast.parse` passed for both modules and `notebooks/10_Chronos2_FineTuning.ipynb` (`0` fabricated outputs).
  - `verify_step07b1_pipeline.py` in-memory contract suite passed OOM batch halving (`4 -> 2 -> 1`) and **5/5** smoke checks (`Trainable_LoRA_Parameters_Exist`, `Optimizer_Weight_Update_Verified`, `Train_Val_Evaluation_Ran`, `Quantile_Q10_Q90_Finite_And_Ordered`, `Checkpoint_Save_Reload_Equivalent`).
- **Pending:** Execute `notebooks/10_Chronos2_FineTuning.ipynb` on Google Colab GPU for genuine Chronos-2 LoRA API verification & 4-step smoke test before full training or Step 7B-2 (`LSTM`, `N-HiTS`, `TFT`).

---

## Entry 015 — Step 7B-2: Pure-PyTorch Quantile Deep Learning Baselines (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT` Smoke Tests)

- **Status:** Implemented & Smoke-Test Verified (`SMOKE_TEST_ONLY` on `cpu` and `cuda:0` RTX 2050; full training pending approval).
- **Files Created:** `src/models/deep_learning_models.py`, `notebooks/11_Deep_Learning_Baselines.ipynb`, `reports/step07b2_deep_learning_implementation_report.md`, `reports/step07b2_smoke_test_report.md`.
- **Verification Summary:**
  - Compiled `src/models/deep_learning_models.py` cleanly and executed all 40 cells of `notebooks/11_Deep_Learning_Baselines.ipynb` via `timesfm-py311` (`Python 3.11.9`, `torch==2.11.0+cu128`, `NVIDIA GeForce RTX 2050`).
  - `WellWindowDataset`: `613` `Train_Fit` windows, `60` `Train_Val` windows (`context_length=365`, `prediction_length=365`, `stride_days=30`).
  - Validation checks (`results/tables/step07b2_dl_validation_checks.csv`): **39/39 PASS** across `Split_Leakage` (5), `Window_Leakage` (4), `Model_Smoke` (`cuda:0`, 15), and `CPU_Parity_Smoke` (`cpu`, 15).
  - Genuine `cuda:0` peak VRAM & parameter counts (`results/logs/step07b2_dl_smoke_test_log.csv`): `QuantileLSTM` (`255,874` params, `72.96` MB), `QuantileNHiTS` (`942,190` params, `36.70` MB), `QuantileTFT` (`160,137` params, `182.74` MB); reload max diff `0.0` across all 3 models.
- **Pending:** Await user approval before starting full Chronos-2 LoRA and full DL baseline training (`Step 7C`) or downstream evaluation/conformal calibration (`Steps 8–9`).

---

## Entry 016 — Step 7C: Chronos-2 Global LoRA GPU Verification & Fine-Tuning Pipeline

- **Status:** Implemented & Locally Contract-Verified (`py_compile`, `nbformat`, `ast.parse`, Step 7B-1 regression `5/5`, Step 7C `7/7` mock contract test in temp dir); **Live Colab T4 GPU Execution Pending**.
- **Files Created / Updated:** `src/models/chronos_finetune.py` (`train_chronos_global_lora` upgraded for Step 7C deliverables), `notebooks/12_Chronos2_Global_LoRA_Training.ipynb` (23-cell Colab T4 GPU workflow preserving `10_Chronos2_FineTuning.ipynb` untouched), `reports/step07c_chronos_training_report.md`, `reports/step07c_chronos_training_validation.md`.
- **Verification Summary:**
  - Verified clean compilation of `src/models/chronos_finetune.py` and schema/AST validation (`23` cells, `0` fabricated outputs) of `notebooks/12_Chronos2_Global_LoRA_Training.ipynb`.
  - Preserved Step 7B-1 checks (`verify_step07b1_pipeline.py`: `6/6` split leakage, `4 -> 2 -> 1` OOM backoff, `5/5` smoke checks PASS).
  - Verified full Step 7C orchestration in `verify_step07c_pipeline.py` (temp dir): OOM backoff (`4 -> 2`), `7/7` verification checks (`All_Five_Wells_Represented_In_Train_Fit`, `Zero_Conformal_Or_Test_Contamination`, `Trainable_LoRA_Parameters_Exist`, `Optimizer_Weight_Update_Verified`, `Training_And_Validation_Histories_Complete`, `Checkpoint_Reload_Equivalent`, `Quantile_Q10_Q90_Finite_And_Ordered`), and generation of all required files under `chronos2_global_lora/`.
- **Pending:** Execute `notebooks/12_Chronos2_Global_LoRA_Training.ipynb` in a fresh Google Colab T4 GPU runtime and sync `models/step07/chronos2_global_lora/` back before updating reports with genuine GPU metrics.

---

## Entry 017 — Step 7D: Full GPU Training of Quantile LSTM, N-HiTS & TFT

- **Status:** Completed & Verified on Real CUDA Hardware (`NVIDIA GeForce RTX 2050`, `cuda:0`, `4095.5 MB VRAM`, `.envs/timesfm` `Python 3.11.9`, `torch==2.11.0+cu128`).
- **Artifacts Saved:** `models/step07/quantile_lstm/`, `models/step07/quantile_nhits/`, `models/step07/quantile_tft/`, `results/tables/step07d_dl_training_summary.csv`, `results/tables/step07d_dl_validation_checks.csv`, `results/graphs/step07d_dl_training_loss_curves.png` (and `presentation/figures/`), `reports/step07d_deep_learning_training_report.md`, `reports/step07d_deep_learning_validation_report.md`.
- **Training Summary (`batch_size=16`, `OOM_Retries=0`, `Train_Fit=2,619` windows, `Train_Val=258` windows, `seed=42`):**
  - `QuantileLSTM` (`255,874` params): `16` epochs completed, best epoch `8`, best `Train_Val` loss `0.165043`, final `Train_Fit` loss `0.137797`, peak VRAM `126.79 MB` (`44.00 s`), reload diff `0.0`, `8/8 PASS`.
  - `QuantileNHiTS` (`942,190` params): `11` epochs completed, best epoch `3`, best `Train_Val` loss `0.190442`, final `Train_Fit` loss `0.145532`, peak VRAM `33.30 MB` (`28.50 s`), reload diff `0.0`, `8/8 PASS`.
  - `QuantileTFT` (`160,137` params): `9` epochs completed, best epoch `1`, best `Train_Val` loss `0.177685`, final `Train_Fit` loss `0.112450`, peak VRAM `351.71 MB` (`54.93 s`), reload diff `0.0`, `8/8 PASS`.
- **Total Validation:** **24/24 PASS** (`results/tables/step07d_dl_validation_checks.csv`); zero Test forecasts generated.
- **Pending:** Sync Colab T4 Step 6 zero-shot & Step 7C Chronos-2 LoRA outputs, then proceed upon approval to Step 8 (rolling-origin evaluation) and Step 9 (split-conformal calibration).

---

## Entry 018 — Step 7E: Unified Training Checkpoint, Leakage & Reproducibility Audit

- **Status:** Completed (`23/23` DL + leakage checks `PASS`; Chronos-2 `PENDING_COLAB_GPU`).
- **Artifacts Created:** `src/evaluation/training_audit.py`, `results/tables/step07e_checkpoint_audit.csv`, `results/tables/step07e_training_summary.csv`, `results/tables/step07e_validation_checks.csv`, `reports/step07e_unified_training_audit.md`.
- **Audit Results (`python -m src.evaluation.training_audit` on `.envs/timesfm` `cuda:0`):**
  - Verified all `27/27` files across `models/step07/quantile_{lstm,nhits,tft}/` (`best_checkpoint.pt` != `last_checkpoint.pt`, `Reload_Weight_Diff = 0.0`, exact `Train_Fit` scalers match `< 1e-9`).
  - Re-evaluated all `258` held-out `Train_Val` examples `(258, 365, 9)`: exact `Best_Val_Loss` match (`val_loss_diff <= 2.05e-07`) and non-crossing quantiles (`min_q_diff >= 7.344e-03`) across all 3 DL models.
  - Audited leakage: `5/5` chronological partition rules + `2,619` `Train_Fit` / `258` `Train_Val` window bounds + `0` interpolated targets in loss + `0` Step 7 Test predictions on disk.
  - Audited `models/step07/chronos2_global_lora/`: directory absent (`9/9` artifacts missing locally) -> cleanly recorded `PENDING_COLAB_GPU` without creating mock weights.
- **Pending:** Sync Google Colab T4 outputs (`Chronos-2` LoRA + Step 6 Zero-Shot) or confirm proceeding to Step 8 evaluation with available models.

---

## Entry 019 — Step 6C: Amazon Chronos-2 Zero-Shot GPU Execution & Step 6E Refresh

- **Date / Context:** Step 6C real zero-shot GPU execution (`amazon/chronos-2`, `chronos-forecasting==3.0.0`, `torch==2.11.0+cu128`, `transformers==5.27.1`, `accelerate==1.16.0` in `.envs\chronos`).
- **Execution Summary:**
  - Ran `notebooks/07_Chronos_ZeroShot.ipynb` (mirrored to `notebooks/06C_Chronos2_ZeroShot.ipynb`) end-to-end on local `cuda:0` (`NVIDIA GeForce RTX 2050`, `4095.5 MB` total VRAM).
  - Model init `1.54 s`, full inference `9.93 s`, peak GPU memory `512.2 MB`, `0` failed origins across `222` Test origins (`1,105` matched targets) and `122` active Conformal Calibration origins (`494` matched targets; `123` scheduled minus `1` Netherlands gap origin with 0 valid targets).
  - Mirrored all 6 Chronos-2 CSV outputs to both `step06_chronos_*.csv` and `step06_chronos2_*.csv`, plus 4 300-DPI PNG figures in `results/graphs/` and `presentation/figures/`.
- **Verified Zero-Shot Metrics (`amazon/chronos-2`, `n=1,105` Test targets):**
  - Overall: `MAE=0.2804 m`, `RMSE=0.4847 m`, `MASE=0.7182`, pooled `KGE=0.9997`, `Mean_Well_KGE=0.5475`, `WIS=0.2116`, `PICP_80=0.7385`, `PICP_60=0.5466`, `PICP_40=0.3575`, `Mean_Width_80=0.7654 m`.
  - Beats best Step 5 baseline RMSE in `15/25` `(Well, Horizon)` combinations.
  - Validation checks: `9/10 PASS`; `Valid_Quantile_Ordering = FAIL` (`99.94%` monotonicity across `1,599` rows due to 1 raw crossing on `Sweden_2` `2018-03-20` `H=7d`: `Q60=346.3418 > Q70=346.3412`).
- **Step 6E Refresh:**
  - Re-ran `src.evaluation.zeroshot_comparison` across `Persistence`, `Seasonal Naive`, `Day-of-Year Climatology`, `TimesFM 2.5 (200M)`, and `Chronos-2`. `Moirai 1.1-R Base` remains `MISSING_PENDING_COLAB`.
  - `Identical_1105_Targets_Across_All_Models = PASS`, `0` duplicate target rows, `0` non-finite predictions.

---

## Entry 020 — Step 6D: Salesforce Moirai 1.1-R Base Zero-Shot GPU Execution & Full Step 6E Refresh

- **Date / Context:** Step 6D real zero-shot GPU execution (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`, `torch==2.11.0+cu128`, `numpy==1.26.4`, `einops==0.7.0`, `scipy==1.11.4`, `gluonts==0.14.4`, `lightning==2.6.6` in isolated `.envs\moirai`).
- **Execution Summary:**
  - Verified checkpoint `model.safetensors` (`365,449,072` bytes, SHA-256 `a533dc23e2981c558ec030d49260053b9e93d87d3deb8bf22cb158118ba29b0e`) and passed a 1-origin 365-day GPU smoke test (`USA` `2017-01-18`, `6.145 s`, `479.6 MB` peak VRAM).
  - Executed `notebooks/08_Moirai_ZeroShot.ipynb` end-to-end on local `cuda:0` (`NVIDIA GeForce RTX 2050`, `4095.5 MB` total VRAM) with `num_samples=100`, `patch_size="auto"`, `seed=42`, `batch_size=8`.
  - Model init `2.97 s`, full Test + Conformal inference `135.29 s`, peak GPU memory `1319.6 MB`, `0` failed origins across `222` Test origins (`1,105` matched targets) and `122` active / `123` scheduled Conformal Calibration origins (`494` matched targets).
  - Exported all 6 CSV outputs (`results/tables/step06_moirai_{predictions,metrics,summary,validation_checks,execution_log}.csv` + `results/predictions/step06_moirai_conformal_predictions.csv`) and 4 300-DPI PNG figures in `results/graphs/` and `presentation/figures/`.
- **Verified Zero-Shot Metrics (`Salesforce/moirai-1.1-R-base`, `n=1,105` Test targets):**
  - Overall: `MAE=0.3296 m`, `RMSE=0.5639 m`, `MASE=0.8407`, pooled `KGE=0.9996`, `Mean_Well_KGE=0.4856`, `WIS=0.2493`, `PICP_80=0.7421`, `PICP_60=0.5421`, `PICP_40=0.3502`, `Mean_Width_80=0.9250 m`, `Mean_Width_60=0.5739 m`, `Mean_Width_40=0.3466 m`.
  - Beats best Step 5 baseline RMSE in `9/25` `(Well, Horizon)` combinations (`Germany 3/5`, `Netherlands 0/5`, `Sweden_1 2/5`, `Sweden_2 2/5`, `USA 2/5`).
  - Validation checks: **`10/10 PASS`** (`Valid_Quantile_Ordering = PASS`, `100.00%` monotonicity across `1,599` rows).
- **Complete Step 6E Refresh (All 6 Models):**
  - Executed `notebooks/09_ZeroShot_Comparison.ipynb` cleanly (`exit 0`): `Complete_All_3_TSFMs_Present = PASS` (`3/3` genuine TSFMs), `Identical_1105_Targets_Across_All_Models = PASS` (`6` models, `0` mismatched), `No_Duplicate_Model_Targets = PASS`, `No_Missing_Or_NaN_Predictions = PASS`, `Zero_Leakage_And_Observed_Targets_Only = PASS`.
  - Overall MAE/RMSE ranking across `1,105` Test targets: (1) `Chronos-2` (`0.2804 / 0.4847 m`), (2) `TimesFM 2.5 (200M)` (`0.3188 / 0.5444 m`), (3) `Moirai 1.1-R Base` (`0.3296 / 0.5639 m` RMSE vs `Day-of-Year Climatology` `0.3617 / 0.5548 m` — note Moirai beats Climatology on `MAE` and `MASE`, while Climatology edges it on pooled `RMSE`), (5) `Seasonal Naive` (`0.3986 / 0.6684 m`), (6) `Persistence` (`0.4519 / 0.7522 m`).

---

## Entry 021 — Step 7C: Amazon Chronos-2 Global LoRA Fine-Tuning & Full Test/Conformal Evaluation

- **Date / Context:** Step 7C executed end-to-end in isolated `.envs\chronos` (`Python 3.11.9`, `torch==2.11.0+cu128`, `chronos-forecasting==3.0.0`, `peft==0.22.0`, `transformers==5.27.1`, `accelerate==1.16.0`) on `cuda:0` (`NVIDIA GeForce RTX 2050`, `4095.5 MB` VRAM).
- **Model & LoRA Configuration (`amazon/chronos-2`):**
  - `finetune_mode="lora"`, `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `target_modules=["self_attention.q", "self_attention.v", "self_attention.k", "self_attention.o", "output_patch_embedding.output_layer"]`.
  - Trainable parameters: `1,206,912 / 120,684,576` (`1.0001%`).
  - Optimization: `prediction_length=365`, `context_length=1024`, `batch_size=4` (`0` OOM retries), `gradient_accumulation_steps=1`, `learning_rate=1e-5`, `lr_scheduler_type="linear"`, `optimizer="adamw_torch_fused"`, `precision_mode="bf16"` (Ampere native `sm86`, `tf32=True`), `num_steps=400` (`1.0` epoch over sampled global corpus), `eval_steps=25`, `early_stopping_patience=5`, `seed=42`.
- **Dataset & Leakage Controls:**
  - Trained strictly on 5 independent per-well `Train_Fit` contiguous series (`14,324` genuine observed measurements; all interpolated & missing steps masked to `NaN`) with validation/best-checkpoint selection strictly on 5 `Train_Val` series (`7,925` observed measurements `< Val_Conformal_Start`). `0` `Val_Conformal` or `Test` contamination.
- **Training & Reload Audit:**
  - `4`-step pre-training GPU smoke test gate passed `6/6` checks (`max_frozen_delta=0.000e+00`, `reload_max_diff=0.000e+00`).
  - Full `400`-step training finished in `151.62 s` (`peak_allocated_vram_mb=1886.59 MB`, `peak_reserved_vram_mb=2048.0 MB`).
  - Loss improved validation `eval_loss`: `5.3931 -> 5.2545` (best checkpoint at step `400`), `final_train_loss=5.4848` (step `400`), `max_weight_delta=1.772e-03`, `72` frozen tensors untouched (`0.000e+00`), checkpoint reload equivalence `0.000e+00`.
  - Checkpoints saved under `models/chronos2_global_lora/` and `models/step07/chronos2_global_lora/` (`9/9` artifacts `PRESENT`).
- **Fine-Tuned Test & Conformal Inference (`222` Test = `1,105` rows; `122` active Conformal = `494` rows; `0` failed origins; `22.74 s`, `1439.7 MB` peak VRAM):**
  - Reloaded adapter vs base divergence: `97` merged layers changed (`max_param_diff=6.565e-04`, `USA` probe `max_diff=0.7955 m`).
  - Overall (`n=1,105`): `MAE=0.2664 m` (vs `0.2804` Zero-Shot), `RMSE=0.4691 m` (vs `0.4847` Zero-Shot), `MASE=0.6768` (vs `0.7182`), pooled `KGE=0.9997`, `Mean_Well_KGE=0.5947` (vs `0.5475`), `WIS=0.2031` (vs `0.2116`), `PICP_80=0.7231`, `PICP_60=0.5321`, `PICP_40=0.3502`, `Mean_Width_80=0.6747 m`, `Quantile_Crossing_Rate=0.0` (`100.00%` monotonic across all `1,599` rows).
  - Ranks **#1 overall** across all 7 models (`MAE`, `RMSE`, `MASE`, `Mean_Well_KGE`, `WIS`) and beats best Step 5 baseline RMSE in `16/25` `(Well, Horizon)` pairs.
  - Validation suite (`step07c_chronos2_lora_validation_checks.csv`): **`17/17 PASS`**.
- **Limitation Noted:** Raw `80%` pre-conformal coverage slipped slightly (`0.7385 -> 0.7231`) alongside tighter intervals (`0.7654 -> 0.6747 m`), reinforcing the need for Step 9 split conformal calibration.

---

## Entry 022 — Step 8: Unified Evaluation of All 10 Models (Baselines, Zero-Shot TSFMs, Chronos-2 Global LoRA & Local DL Benchmarks)

- **Date / Context:** Executed `src/evaluation/unified_evaluation.py` and `notebooks/10_Unified_Model_Evaluation.ipynb` in local `.envs\chronos` (`Python 3.11.9`, `torch==2.11.0+cu128`, `NVIDIA GeForce RTX 2050` CUDA GPU).
- **Evaluated Models (`10/10` on identical `n=1,105` Test targets; `7/7` probabilistic models on `n=494` Conformal Calibration targets):**
  - *Baselines (`Step 5` CSV, Test only):* `Persistence`, `Seasonal Naive`, `Day-of-Year Climatology` (`Conformal_Calibration`: `N/A_POINT_BASELINE`).
  - *Zero-Shot TSFMs (`Steps 6B–6D` CSVs):* `TimesFM 2.5 (200M)`, `Chronos-2 Zero-Shot` (standardized from CSV `Chronos-2`), `Moirai 1.1-R Base`.
  - *Fine-Tuned TSFM (`Step 7C` CSV):* `Chronos-2 Global LoRA`.
  - *Local DL Checkpoints (`Step 7D` deterministic `torch.no_grad()` inference, zero retraining):* `QuantileLSTM` (`0.383 s`, `139.7 MB` peak VRAM), `QuantileNHiTS` (`0.098 s`, `15.3 MB`), `QuantileTFT` (`0.233 s`, `304.9 MB`).
- **Canonical Target-Parity & Coverage Audit:**
  - `222` Test origins (`1,105` matched genuine observed targets) and `122` active / `123` scheduled Conformal origins (`494` matched targets); `0` failed origins, `0` duplicate keys, `0` extra keys, `0` non-finite values, `Max |Actual_model - Actual_canonical| = 0.000e+00 m`.
  - Primary common-target intersection equals full eligible Test coverage across all 10 models (`1,105/1,105 = 100.0%`, `11,050` Test rows total; `3,458` Conformal rows across the 7 probabilistic models).
  - Preserved all raw quantiles unmodified (including `Chronos-2 Zero-Shot`'s single Test crossing on `Sweden_2`, `0.0905%` rate; `0` crossings in all other 6 probabilistic models) with zero Step 9 conformal adjustments applied.
- **Verified Unified Test Metrics (`n=1,105`, distinguishing `Mean_Well_KGE` from cross-datum `Pooled_KGE`):**
  1. `Chronos-2 Global LoRA`: `MAE=0.2664 m`, `RMSE=0.4691 m`, `MASE=0.6768`, `Mean_Well_KGE=0.5947` (`Pooled=0.9997`), `WIS=0.2031`, `PICP_80=72.31%`, `16/25` baseline wins (**#1 overall** on `MAE`, `RMSE`, `MASE`, `Mean_Well_KGE`, `WIS`).
  2. `Chronos-2 Zero-Shot`: `MAE=0.2804 m`, `RMSE=0.4847 m`, `MASE=0.7182`, `Mean_Well_KGE=0.5475` (`Pooled=0.9997`), `WIS=0.2116`, `PICP_80=73.85%`, `15/25` baseline wins (**#2** on all five metrics).
  3. `TimesFM 2.5 (200M)`: `MAE=0.3188 m` (#3), `RMSE=0.5444 m` (#5), `MASE=0.8196` (#3), `Mean_Well_KGE=0.4253` (#7), `WIS=0.2343` (#3), `PICP_80=76.92%`, `8/25` wins.
  4. `Moirai 1.1-R Base`: `MAE=0.3296 m` (#4), `RMSE=0.5639 m` (#7), `MASE=0.8407` (#4), `Mean_Well_KGE=0.4856` (#4), `WIS=0.2493` (#4), `PICP_80=74.21%`, `9/25` wins.
  5. `QuantileLSTM`: `MAE=0.3342 m` (#5), `RMSE=0.5281 m` (#4), `MASE=0.9421` (#5), `Mean_Well_KGE=0.4220` (#8), `WIS=0.2652` (#5), `PICP_80=59.46%`, `7/25` wins (ranks #1 across all 10 models on daily `Germany`: `0.1377 / 0.2025 m`).
  6. `QuantileNHiTS`: `MAE=0.3433 m` (#6), `RMSE=0.5271 m` (#3), `MASE=0.9545` (#7), `Mean_Well_KGE=0.4496` (#6), `WIS=0.2696` (#6), `PICP_80=61.63%`, `6/25` wins.
  7. `Day-of-Year Climatology`: `MAE=0.3617 m` (#7), `RMSE=0.5548 m` (#6), `MASE=1.0235` (#8), `Mean_Well_KGE=0.4848` (#5).
  8. `QuantileTFT`: `MAE=0.3720 m` (#8), `RMSE=0.5713 m` (#8), `MASE=1.0520` (#9), `Mean_Well_KGE=0.3784` (#9), `WIS=0.2867` (#7), `PICP_80=63.53%`, `8/25` wins (edges #1 `365d` pooled `RMSE=0.5584 m`).
  9. `Seasonal Naive`: `MAE=0.3986 m` (#9), `RMSE=0.6684 m` (#9), `MASE=0.9533` (#6), `Mean_Well_KGE=0.4937` (#3).
  10. `Persistence`: `MAE=0.4519 m` (#10), `RMSE=0.7522 m` (#10), `MASE=1.0741` (#10), `Mean_Well_KGE=0.3221` (#10).
- **Artifacts & Validation:**
  - Exported all `15` Step 8 CSV tables under `results/tables/` (+ `results/predictions/step08_unified_conformal_predictions.csv`) and all `12` 300-DPI PNG figures under `results/graphs/` and `presentation/figures/`.
  - Automated validation suite (`step08_validation_checks.csv`): **`21 PASS / 1 WARN / 0 FAIL`** (WARN cleanly documents preservation of Chronos-2 Zero-Shot's single raw crossing quantile).
  - **Known Limitation:** All 7 uncalibrated probabilistic models under-cover nominal `80%` empirical coverage (`59.46%–76.92%`), motivating **Step 9 Split Conformal Calibration**.

---

## Entry 023 — Steps 9A & 9B: Conformal Calibration Data Preparation and CQR Calibration Fitting (Calibration Split Only)

- **Date / Context:** Executed `src/calibration/calibration_preparation.py` (`notebooks/09A_Calibration_Data_Preparation.ipynb`) and `src/calibration/conformal_calibration.py` (`notebooks/09B_Conformal_Calibration.ipynb`) strictly on the pre-test `Conformal_Calibration` split (`0` Test observations accessed; raw Step 4–8 artifacts preserved intact).
- **Step 9A Verification (`7` Probabilistic Models + `3` N/A Baselines):**
  - Verified `123` scheduled / `122` active pre-test origins (`USA 2016-11-15` yields `0` valid pre-`Calibration_End` targets) and **`494 / 494` (`100.00%`)** genuine observed targets per probabilistic model (`3,458` calibration rows total; `By_Horizon`: `{7d: 121, 30d: 115, 90d: 106, 180d: 90, 365d: 62}`; `By_Well`: `{Germany: 103, Netherlands: 103, Sweden_1: 98, Sweden_2: 98, USA: 92}`).
  - `0` missing/extra/duplicate keys, `0` non-finite entries, `0.00e+00 m` actual parity diff, `0` raw conformal crossings (`100.00%` monotonic), strict chronological separation before `Test`.
  - Validation gate (`step09a_calibration_validation_checks.csv`): **`15 PASS / 1 WARN / 0 FAIL`** (`STEP09A_15` warns on small `(Well, Horizon)` cell sizes `n = 12..25`).
- **Step 9B CQR Calibration Fitting & Grouping Strategy Selection (`Horizon_Wise` Primary):**
  - Symmetric CQR score $E_i^{(\\alpha)} = \\max(\\hat{q}_{\\text{low}, i} - Y_i, Y_i - \\hat{q}_{\\text{high}, i})$ and exact finite-sample rank $k = \\lceil (n + 1)(1 - \\alpha) \\rceil$ evaluated at `80% [Q10, Q90]`, `60% [Q20, Q80]`, `40% [Q30, Q70]`.
  - Calibration-only grouping comparison (`step09b_calibration_strategy_comparison.csv`):
    - `Global` (`1` group/model, `n=494`, grain `0.20%`, `margin=98`): `InCal_PICP_80=80.16%`, `Width_80=0.8013 m`, `LOO_Std=0.0022 m`, `Pre_Cross=0` — rejected as primary because nonconformity spreads grow sharply across horizons (violating horizon exchangeability).
    - `Horizon_Wise` (**Selected Primary**, `5` groups/model, `n=62..121`, grain `<=1.59%`, `margin>=11`): `InCal_PICP_80=81.23%`, `PICP_60=61.19%`, `PICP_40=40.89%`, `Width_80=0.8685 m`, `LOO_Std=0.0106 m`, `Pre_Cross=44 -> Post_Cross=0` via anchored cumulative monotonicity envelope (`Q50_Cal == Q50_Raw`).
    - `Well_Horizon` (`25` groups/model, `n=12..25`, grain `<=7.69%`, `margin=1`): `InCal_PICP_80=86.23%`, `Width_80=1.1960 m` (small-sample tail overshoot), `LOO_Std=0.0377 m`, `Pre_Cross=247 -> Post_Cross=0` — retained strictly as Step 9C sensitivity comparator.
  - Validation gate (`step09b_calibration_validation_checks.csv`): **`10 PASS / 1 WARN / 0 FAIL`** (`Test_Files_Accessed = 0`; no Test coverage improvement claimed prior to Step 9C).
  - Deliverables exported: `step09a_*` (4 CSVs, 1 PNG), `step09b_*` (`5` CSVs, `3` 300-DPI PNGs in `results/graphs/` & `presentation/figures/`).

---

## Entry 024 — Step 9C: Independent Calibrated Test Evaluation (Frozen Horizon-Wise CQR, n = 1,105)

- **Date / Context:** Executed `src/calibration/calibrated_test_evaluation.py` and `notebooks/09C_Calibrated_Test_Evaluation.ipynb` using frozen Step 9B `Horizon_Wise` adjustments on untouched Step 8 Test predictions (`7` probabilistic models x `1,105` = `7,735` rows; `3` baselines kept `N/A`; `Refitting_Performed = False`, unchanged SHA-256 hashes).
- **Point-Metric Invariance & Monotonicity:** Confirmed exact `0.00e+00` delta across `Q50`, `MAE`, `RMSE`, `MASE`, and `Mean_Well_KGE`; preserved raw crossing count (`1` in `Chronos-2 Zero-Shot`) while anchored monotone enforcement yielded `0 / 7,735` post-calibration crossings (`Pre_Mono_Crossings_7 = 83`).
- **Out-of-Sample Raw vs. Calibrated Test Coverage & WIS (`n = 1,105`):**
  - `Chronos-2 Global LoRA`: `PICP_80: 72.31% -> 81.36%`, `PICP_60_Cal: 64.89%`, `PICP_40_Cal: 46.70%`, `Width_80: 0.6747 -> 0.8699 m`, `WIS: 0.2031 -> 0.2028 m` (**best WIS & sharpest calibrated 80% interval**).
  - `Chronos-2 Zero-Shot`: `PICP_80: 73.85% -> 81.45%`, `Width_80: 0.7654 -> 0.9246 m`, `WIS: 0.2116 -> 0.2117 m` (`NEAR_NOMINAL`).
  - `TimesFM 2.5 (200M)`: `PICP_80: 76.92% -> 80.63%`, `Width_80: 0.9513 -> 1.0236 m`, `WIS: 0.2343 -> 0.2341 m` (`NEAR_NOMINAL`).
  - `Moirai 1.1-R Base`: `PICP_80: 74.21% -> 81.09%`, `Width_80: 0.9250 -> 1.0754 m`, `WIS: 0.2493 -> 0.2487 m` (`NEAR_NOMINAL`).
  - `QuantileLSTM`: `PICP_80: 59.46% -> 76.47%`, `Width_80: 0.6902 -> 1.1416 m`, `WIS: 0.2652 -> 0.2607 m` (`NEAR_NOMINAL` overall, but `95.05%` overcovering at `365d` / `50.20%` undercovering on `Sweden_1`).
  - `QuantileNHiTS`: `PICP_80: 61.63% -> 70.59%`, `Width_80: 0.7812 -> 0.9530 m`, `WIS: 0.2696 -> 0.2632 m` (**`UNDERCOVERING` overall**, `-9.41 pp`).
  - `QuantileTFT`: `PICP_80: 63.53% -> 76.29%`, `Width_80: 0.8648 -> 1.0722 m`, `WIS: 0.2867 -> 0.2830 m` (`NEAR_NOMINAL` overall, `52.65%` undercovering on `Sweden_1`).
- **Validation Gate (`step09c_calibration_validation_checks.csv`):** **`9 PASS / 1 WARN / 0 FAIL`** (`STEP09C_09` explicitly flags `QuantileNHiTS` undercoverage and `10` undercovering / `6` overcovering `(Model, Well)` cells).
- **Artifacts Exported:** `step09c_*` (`6` CSVs in `results/tables/`, `3` 300-DPI PNGs in `results/graphs/` & `presentation/figures/`).

---

## Entry 025 — Step 9D: Comprehensive Calibration Analysis & Research Interpretation (Read-Only)

- **Date / Context:** Executed `src/calibration/calibration_analysis.py` and `notebooks/09D_Calibration_Analysis_and_Research_Interpretation.ipynb` strictly read-only across all `11` Steps 8–9C CSV artifacts (`SHA-256` identical before & after across `11/11` files; `0` retraining or recalibration performed).
- **Origin-Block Bootstrap Uncertainty (`B = 2,000`, stratified `L = 3`-origin circular moving blocks per well):**
  - `Cluster_Design_Effect` spans `1.29` (`TimesFM 2.5`) to `2.22` (`QuantileTFT`), shrinking effective independent sample count from `1,105` down to `498–857` due to multi-horizon origin overlap.
  - **All 4 Foundation Models cover `80.0%` inside their 95% block CIs:** `Chronos-2 Global LoRA` `81.36% [78.58%, 84.27%]`, `Chronos-2 Zero-Shot` `81.45% [78.47%, 84.42%]`, `Moirai 1.1-R Base` `81.09% [78.21%, 84.10%]`, `TimesFM 2.5 (200M)` `80.63% [77.96%, 83.20%]`.
  - **All 3 Local DL Models fall below `80.0%` on 95% block CIs:** `QuantileLSTM` `76.47% [73.24%, 79.66%]`, `QuantileTFT` `76.29% [72.61%, 79.89%]`, `QuantileNHiTS` `70.59% [67.03%, 74.11%]`.
  - **`Chronos-2 Global LoRA` (`WIS_Cal = 0.2028 m`)** significantly outperforms all 6 other probabilistic models in paired block-bootstrap `WIS` comparisons (`two-sided p < 0.001` vs. each comparator, under stated stationary-block assumptions).
- **Validation Gate (`step09d_validation_checks.csv`):** **`7 PASS / 1 WARN / 0 FAIL`** (`STEP09D_06` preserves residual `QuantileNHiTS`, `Sweden_1` DL, and small `n=12` caveats).
- **Artifacts Exported:** `step09d_*` (`8` CSVs in `results/tables/`, `8` 300-DPI PNGs in `results/graphs/` & `presentation/figures/`).

---

## Entry 026 — Step 10: Final Research Consolidation, 25-Section Report, 19-Slide Presentation & Reproducibility Audit

- **Date / Context:** Executed `src/evaluation/final_consolidation.py`, `src/evaluation/build_final_presentation.py`, and executed `notebooks/10_Final_Research_Consolidation.ipynb` cleanly on `2026-12-15` strictly read-only over Steps 0–9D artifacts.
- **Phase 10A Repository Audit:** Inventoried `1,108`+ files (`src/`, `data/`, `models/`, `notebooks/`, `results/`, `reports/`, `presentation/`). Confirmed `0` notebook execution errors across all workspace notebooks (`3` legacy/superseded unexecuted drafts `04_Experimental_Design.ipynb`, `10_Chronos2_FineTuning.ipynb`, `12_Chronos2_Global_LoRA_Training.ipynb` explicitly documented without deletion).
- **Phase 10B Consolidated Summary:** Exported `reports/Final_Results_Summary.csv` (`110` rows: `10` Overall + `50` Horizon_Wise + `50` Well_Wise; deterministic baselines kept `N/A` on probabilistic fields). Confirmed `Chronos-2 Global LoRA` #1 overall (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`, calibrated `WIS = 0.2028 m`, `PICP_80 = 81.36%`).
- **Phase 10C–10E Deliverables & Audit Verdict:** Authored 25-section `reports/Final_Research_Report.md`, `reports/Final_Project_Audit.md`, and 19-slide 16:9 `presentation/Groundwater_TSFM_Final_Presentation.pptx` (`17` genuine 300-DPI PNGs, ZIP/XML validated). Step 10 automated audit passed **`11 PASS / 1 WARN / 0 FAIL`**.

---

## Entry 027 — Step 11: Final Research Analysis and Visualization (`results/graphs/step11/` & `results/tables/step11/`)

- **Date / Context:** Executed `src/evaluation/final_research_visualization.py` and `notebooks/11_Final_Research_Analysis_and_Visualization.ipynb` strictly read-only over Steps 0–10 outputs on `2026-12-15` (`7/7` code cells executed, `9` embedded 300-DPI PNGs, `0` errors).
- **Exports:** `9` authoritative tables under `results/tables/step11/`, `9` 300-DPI figures under `results/graphs/step11/`, `reports/Step11_Research_Interpretation.md`, `reports/step11_validation_checks.csv`, and `reports/step11_execution_log.csv`.
- **Validation Verdict:** **`8 PASS / 1 WARN / 0 FAIL`** (`7/7` immutable upstream SHA-256 hashes unchanged; `1` `WARN` preserving `QuantileNHiTS` negative `70.59%` finding).

---

## Entry 028 — Step 12: Final Research Report, Concise Paper, Citation Audit & Submission Gate

- **Date / Context:** Executed `src/evaluation/submission_audit.py` and `notebooks/12_Final_Report_Research_Paper_and_Submission_Audit.ipynb` read-only across Steps 0–11 deliverables on `2026-12-15`.
- **Documentation & Citation Verification:** Refined `reports/Final_Research_Report.md` to `30` structured sections (`10` genuine embedded figures), authored compact peer-review manuscript `reports/Final_Research_Paper.md`, and audited citations in `reports/Final_References.csv` (`2` verified repo records; `5` external primary paper DOIs transparently flagged `MANUAL_BIB_VERIFICATION_REQUIRED` with zero fabrication).
- **Submission Audit Verdict:** **`11 PASS / 2 WARN / 0 FAIL`** recorded in `reports/Final_Submission_Checklist.csv`, `reports/step12_validation_checks.csv`, and `reports/Step12_Final_Audit.md` (`2` `WARNs`: external DOI verification & offline institutional template/faculty guide approval).










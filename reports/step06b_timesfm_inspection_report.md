# STEP 6B INSPECTION REPORT — TimesFM 2.5 Colab GPU Preparation & Verification

**Date:** 2026-12-13  
**Scope:** Detailed inspection of `src/models/timesfm_model.py`, `src/evaluation/tsfm_evaluation.py`, and `notebooks/06_TimesFM_ZeroShot.ipynb` prior to manual Google Colab GPU execution. Steps 0–5 datasets, configuration, and baseline results were preserved untouched.

---

## 1. Audited Components & Compliance Checklist

| Requirement | Verified Component / Line | Audit Status & Notes |
| :--- | :--- | :--- |
| **Five Wells Covered** | `DATA_CONFIG.wells` -> `Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany` | **Verified:** All 5 wells loaded cleanly (`222` Test origins, `123` Conformal origins). |
| **Test Origins & Targets** | `load_tsfm_origin_tasks()` (`tsfm_evaluation.py`) | **Verified:** `222` valid Test origins producing `1,105` exact matched observed targets (`5` `USA` missing target slots excluded identically to Step 5). |
| **Conformal Calibration Isolation** | `source_df = cal_df`, `target_obs_df = obs_cal`, `target_dt <= cal_end` | **Verified:** `123` valid `Conformal_Calibration` origins (`494` matched targets) strictly use `*_calibration_processed.csv`; zero test rows enter context or target matching. |
| **Causal Context & Gap Guard** | `get_contiguous_context(..., max_context_days=2048, max_gap_days=30, min_context_days=365)` | **Verified:** `max(Context_End - Origin_Date) == 0` days; `min_non_null == 391` days (`>= 365`). `53` `USA` contexts contain `50–63` internal `NaN`s (`5..30` d uninterpolated gaps), handled natively inside causal bounds by TimesFM's built-in interior interpolation. |
| **Exact Forecast Horizons** | `EXPERIMENT_CONFIG.lead_times_days == (7, 30, 90, 180, 365)`, slice `idx = horizon - 1` | **Verified:** Predictions extracted strictly at exact leads `[7, 30, 90, 180, 365]` d (`idx` `[6, 29, 89, 179, 364]`), not averaged cumulatively over `1..H`. |
| **Daily vs. Weekly Target Matching** | `tol_days = get_target_match_tolerance(well)` | **Verified:** `±0` d exact match for daily wells; `±3` d genuine `observed == True` matching for `Sweden_1` & `Sweden_2`. |
| **Quantiles & Point Forecasts** | `qf[:, 1:10] -> Q10..Q90`; `use_q50_as_point=True -> Prediction = Q50` | **Verified:** Preserves `Q10..Q90` (with `fix_quantile_crossing=True`), assigns `Prediction = Q50`, and preserves `Point_Forecast_Raw` for auditability. |
| **Identical Step 5 Scoring Targets** | `Identical_Test_Targets_As_Step5` validation check | **Verified:** Exact 1,105-row `(Well, Origin_Date, Horizon, Target_Date, Actual)` match against `results/tables/step05_baseline_predictions.csv`. |
| **GPU Monitoring, Timing & OOM Fallback** | `detect_timesfm_runtime()`, `torch.cuda.reset_peak_memory_stats()`, `_predict_batch_with_fallback()` | **Verified:** Logs GPU model, total & peak VRAM (`MB`), inference seconds, actual weight parameter device (`cuda:0` vs `cpu`), and splits batches down to `1` on CUDA OOM. |
| **No Fabricated Results** | Notebook outputs cleared; real Step 6 CSV/PNG generation deferred to Colab run | **Verified:** Zero synthetic predictions or metrics saved to `results/`. |

---

## 2. Issues Identified During Audit & Fixes Applied

1. **`TimesFM_2p5_200M_torch.from_pretrained()` Signature Compatibility (`src/models/timesfm_model.py`):**
   - *Issue Found:* Calling `from_pretrained(checkpoint_id, torch_compile=False)` unconditionally differs from the proven Phase-1 Colab call (`from_pretrained("google/timesfm-2.5-200m-pytorch")` without extra kwargs) and risks a `TypeError` across PyPI `timesfm==2.0.2` builds where `__init__` does not accept `torch_compile`.
   - *Fix Applied:* Default path (`torch_compile=False`) now invokes `from_pretrained(checkpoint_id)` identically to Phase 1, and `torch_compile=True` checks `inspect.signature(timesfm.TimesFM_2p5_200M_torch.__init__)` before passing the argument.

2. **Peak VRAM Reset Boundary (`src/models/timesfm_model.py`):**
   - *Issue Found:* `torch.cuda.reset_peak_memory_stats()` ran only inside `load_timesfm_model()`, before the notebook's single-origin smoke test (`Section 3.2`), causing `VRAM_Peak_Allocated_MB` in `run_timesfm_zero_shot()` to include smoke-test state rather than cleanly scoping the 5-well rolling inference pass.
   - *Fix Applied:* Added `torch.cuda.reset_peak_memory_stats()` at `[3/5]` right before the rolling-origin inference timer starts.

3. **Explicit Failed-Origin Check & Log Persistence (`src/evaluation/tsfm_evaluation.py`):**
   - *Issue Found:* `No_NaN_Or_Inf_Predictions` reported `zero_failed_origins` in its detail string without enforcing `len(failed_origins_df) == 0` as its own PASS/FAIL row, and non-empty `failed_origins_df` was not written to `results/logs/`.
   - *Fix Applied:* Added explicit `Zero_Failed_Origins` validation check (making **10** automated checks total) and persisted non-empty failures to `results/logs/step06_{model_tag}_failed_origins.csv`.

4. **Colab Drive Discovery & Post-Install Cache Refresh (`notebooks/06_TimesFM_ZeroShot.ipynb`):**
   - *Issue Found:* Drive lookup omitted `MyDrive/Colab Notebooks/Groundwater_TSFM_Project` and nested subfolder fallback, `os.chdir()` was not invoked after finding `project_root`, `importlib.invalidate_caches()` was missing after Colab `pip install`, and `IPython.display.display` relied on implicit IPython global injection.
   - *Fix Applied:* Added `Colab Notebooks` + bounded `MyDrive` depth-2 glob fallback, `os.chdir(str(project_root))`, `importlib.invalidate_caches()`, explicit `from IPython.display import display`, and aligned validation check text (`10 programmatic checks`).

---

## 3. Colab Export Directory Map (Written Upon Colab Execution)

- `results/tables/step06_timesfm_predictions.csv` (`Test` predictions, `Q10..Q90`, `Q50`, error columns)
- `results/predictions/step06_timesfm_conformal_predictions.csv` (pre-test `Conformal_Calibration` predictions for Step 9)
- `results/tables/step06_timesfm_metrics.csv` (`(Well, Model, Horizon)` `MAE`, `RMSE`, `MASE`, `KGE`, uncalibrated `PICP` & width)
- `results/tables/step06_timesfm_summary.csv` (`Overall`, `By_Horizon`, `By_Well`, and `Vs_Best_Baseline_Well_Horizon`)
- `results/tables/step06_timesfm_validation_checks.csv` (10 automated integrity checks)
- `results/tables/step06_timesfm_execution_log.csv` (device, GPU name, VRAM, package versions, runtime, config JSON)
- `results/graphs/` & `presentation/figures/`:
  - `step06_timesfm_vs_baselines.png`
  - `step06_timesfm_wellwise_comparison.png`
  - `step06_timesfm_quantile_forecasts.png`
  - `step06_timesfm_interval_diagnostics.png`

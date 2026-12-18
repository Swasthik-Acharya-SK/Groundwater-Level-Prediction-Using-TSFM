# STEP 6D INSPECTION REPORT — Salesforce Moirai 1.1-R Base Audit & Implementation Plan

**Date:** 2026-12-13  
**Scope:** Mandatory pre-implementation audit of project state, preserved Steps 0–5 & 6B–6C implementations, dependency isolation rules (`uni2ts==2.0.0`), and `MoiraiForecast` / `MoiraiModule` API compatibility prior to creating any Step 6D Python or notebook files.

---

## 1. Pre-Implementation Workspace & Step 6C Audit

Verified directly on disk before modifying any project files:
- **Steps 0–5 Intact:** `config/project_config.py`, `data/processed/*`, `src/evaluation/experimental_design.py`, `src/evaluation/point_metrics.py`, `src/models/baselines.py`, `results/tables/step04_origin_schedule.csv`, and `results/tables/step05_baseline_*.csv` remain completely unmodified.
- **Step 6 Shared Evaluator & Models 1–2 Intact:** `src/evaluation/tsfm_evaluation.py`, `src/models/timesfm_model.py`, `notebooks/06_TimesFM_ZeroShot.ipynb`, `src/models/chronos_model.py`, `notebooks/07_Chronos_ZeroShot.ipynb`, `reports/step06b_timesfm_inspection_report.md`, and `reports/step06c_chronos_inspection_report.md` are intact and unmodified.
- **Colab GPU Execution Outputs Status:** No `results/tables/step06_{timesfm,chronos}_*` CSVs or `results/graphs/step06_*` PNGs exist locally yet because Colab GPU execution for Steps 6B and 6C is still pending. Step 6D implementation will therefore stay strictly independent and will not fabricate cross-model comparisons.
- **Local `.envs/moirai` Status:** Checked `.\.envs\moirai\Scripts\python.exe -m pip list` -> bare virtual environment (`No module named pip`), while Step 6A `uv pip install --dry-run` already confirmed the full 79-package isolated resolution (`uni2ts==2.0.0`, `numpy==1.26.4`, `einops==0.7.0`, `gluonts==0.14.3`, `torch==2.4.1`, `lightning==2.6.6`, `scipy==1.11.4`).

---

## 2. Dependency Isolation Findings (`uni2ts==2.0.0`)

1. **Hard Conflict with Chronos-2 & NumPy 2.x:**
   - `uni2ts==2.0.0` enforces **`numpy~=1.26.0`**, **`einops==0.7.*`**, and **`scipy~=1.11.3`** (`1.11.4`).
   - `chronos-forecasting==3.0.0` requires `einops>=0.7,<1` (`0.8.2`), `torch>=2.7`, and runs on `numpy 2.x`.
   - **Requirement:** `08_Moirai_ZeroShot.ipynb` MUST execute in a **fresh, isolated Google Colab GPU runtime** with:
     `pip install -q "uni2ts==2.0.0" "numpy~=1.26.0" "einops==0.7.*" "scipy~=1.11.4"`
2. **Colab Runtime Restart Guard:**
   - Because Google Colab sessions preload `numpy 2.x` into RAM before notebook cells install packages, downgrading `numpy` to `1.26.x` on disk triggers a C-ABI mismatch unless the session restarts.
   - Section 2 of `08_Moirai_ZeroShot.ipynb` will detect `np.__version__` vs installed `numpy` metadata and require `Runtime -> Restart session` whenever in-memory `np.__version__` is not `1.26.x` before importing `uni2ts` / `gluonts`.

---

## 3. Verified `uni2ts==2.0.0` (`Salesforce/moirai-1.1-R-base`) API Contract

Verified against official `uni2ts/model/moirai/forecast.py` and GluonTS interfaces:
1. **Model Loading & Wrapper:**
   - `from uni2ts.model.moirai import MoiraiForecast, MoiraiModule`
   - `module = MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base")`
   - `forecast_model = MoiraiForecast(module=module, prediction_length=365, context_length=ctx_len, patch_size="auto", num_samples=100, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)`
2. **GPU Placement & Predictor Creation (`no silent CPU fallback`):**
   - `module` is pushed to CUDA (`module.to("cuda")` when `torch.cuda.is_available()`; raises `RuntimeError` if CUDA unavailable and `allow_cpu=False`).
   - Inspects `inspect.signature(forecast_model.create_predictor)` and passes `device=device_str` if supported, otherwise moves `forecast_model.to(device_str)` before calling `create_predictor(batch_size=batch_size)`.
3. **Daily Frequency, Context Bucketing & `NaN` Handling:**
   - Series are converted into GluonTS `ListDataset([{"target": seq_float32, "start": context_start, "item_id": ...}], freq="D")`.
   - Bucketed by exact `context_length_days` per well (`391..1,142` d in `Netherlands`; `2,048` d in `USA`, `Sweden_1`, `Sweden_2`, `Germany`) so shorter histories do not receive excessive artificial left-padding.
   - GluonTS `AddObservedValuesIndicator` inside `MoiraiForecast`'s predictor pipeline constructs binary `observed_target` masks around internal `NaN` holes (`USA`'s `50–63` internal `NaN` steps from uninterpolated `5..30` d Step 2 gaps), allowing Moirai's transformer blocks to ignore unobserved entries natively.
   - `08_Moirai_ZeroShot.ipynb` includes a single-origin 365-day smoke test (`USA` with `NaN` holes) and also checks `Netherlands` before full 5-well inference.
4. **Probabilistic Samples -> `Q10..Q90` & `Q50` Point Extraction:**
   - Setting reproducible RNG seeds (`random_seed = 42` for `np`, `torch`, `torch.cuda`) prior to inference ensures deterministic `num_samples = 100` draws.
   - From `forecast.samples` (`shape = (100, 365)`):
     - `quantiles = np.quantile(samples, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], axis=0).T` -> shape `(365, 9)` (mathematically guaranteed monotonic `Q10 <= Q20 <= ... <= Q90`).
     - `point_raw = samples.mean(axis=0)` -> preserved in `Point_Forecast_Raw`.
     - Standardized `Prediction = Q50` (`use_q50_as_point=True`) via `extract_exact_lead_rows()` in `src/evaluation/tsfm_evaluation.py`.
5. **CUDA OOM Batch Recovery:**
   - On `RuntimeError("out of memory")`, clears `torch.cuda.empty_cache()` and recursively halves `batch_size` (`batch_size -> batch_size // 2 -> ... -> 1`) without silently switching to CPU.

---

## 4. Implementation Plan (Files & Shared Interfaces)

1. **`src/models/moirai_model.py`:**
   - Uses mandatory Section 5 docstring header.
   - Implements `detect_moirai_runtime()`, `load_moirai_module()`, `forecast_tasks_moirai()` (reusing `load_tsfm_origin_tasks()`, `extract_exact_lead_rows()`), and `run_moirai_zero_shot()` (reusing `evaluate_and_save_tsfm_outputs()` and `generate_tsfm_visualizations()`).
   - Evaluates both **222 Test origins** (`1,105` matched targets) and **123 Conformal_Calibration origins** (`494` pre-test calibration targets).
2. **`notebooks/08_Moirai_ZeroShot.ipynb`:**
   - Organized strictly into the 13 requested sections (1. Environment & GPU verification, 2. Isolated Moirai install + restart guard, 3. Drive mount & project discovery, 4. Config & dataset loading, 5. Experimental task verification, 6. Moirai checkpoint init, 7. One-origin 365d smoke test, 8. Full 5-well test inference, 9. Conformal calibration inference, 10. Metrics & baseline comparison, 11. Validation checks, 12. Graph generation & export, 13. Final execution summary).
   - Explicitly supports running Test inference (Section 8) and Conformal Calibration inference (Section 9) clearly while saving complete verified outputs (`step06_moirai_*.csv`, `step06_moirai_*.png`).
3. **Verification & Documentation:**
   - Verify syntax (`py_compile`), notebook structure & AST (`nbformat`), isolated package rules, OOM batch reduction, and full in-memory contract test (`save_outputs=False`) across all 10 validation checks without modifying Steps 0–5 or Steps 6B–6C.
   - Update `reports/methodology.md`, `reports/experiment_log.md`, and `reports/PROJECT_STATUS.md`.

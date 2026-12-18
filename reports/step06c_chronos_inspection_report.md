# STEP 6C INSPECTION REPORT — Amazon Chronos-2 Pre-Implementation & API Audit

**Date:** 2026-12-13  
**Scope:** Inspection of preserved Steps 0–5, Step 6A compatibility matrix (`reports/step06_compatibility_report.md`), Step 6B shared interface (`src/evaluation/tsfm_evaluation.py` & `src/models/timesfm_model.py`), and verified `Chronos2Pipeline` (`amazon/chronos-2`, `chronos-forecasting`) API behavior prior to implementing Step 6C.

---

## 1. Preserved Foundation & Step 6B State Verified
- **Steps 0–5 & Config Intact:** `config/project_config.py`, `data/processed/*`, `results/tables/step04_origin_schedule.csv`, and `results/tables/step05_baseline_*.csv` remain unmodified.
- **Step 6B Files Intact:** `src/evaluation/tsfm_evaluation.py`, `src/models/timesfm_model.py`, `notebooks/06_TimesFM_ZeroShot.ipynb`, and `reports/step06b_timesfm_inspection_report.md` remain unmodified.
- **Real TimesFM GPU Outputs:** Not yet synced from Colab on disk (`results/tables/step06_timesfm_*.csv` absent locally), so Step 6C comparison helpers will automatically detect and report whether TimesFM CSVs are present on disk/Drive without fabricating cross-model rows.

---

## 2. Dependency & Compatibility Verification (`step06_compatibility_report.md` + `step06_implementation_plan.md`)
- **Package & Version:** `chronos-forecasting>=2.0` (verified PyPI `3.0.0` alongside `transformers>=5.0`, `accelerate>=1.3`, `einops>=0.7,<1`, `torch>=2.7`, `numpy 2.x`).
- **Environment Isolation:** Compatible with standard Google Colab `numpy 2.x` runtimes (same Python/NumPy ecosystem as TimesFM, **strictly separated** from Moirai's isolated `uni2ts` / `numpy~=1.26.0` / `einops==0.7.*` runtime).
- **Local `.venv` (`Python 3.15.1`):** `chronos-forecasting` and CUDA `torch` are not installed locally (`cu128` lacks `cp315` PyTorch wheels). Google Colab GPU (`T4` / `L4` / `A100`) is the primary inference runtime.

---

## 3. Verified `Chronos2Pipeline` (`amazon/chronos-2`) API Contract
1. **Model Loading:**
   - `from chronos import Chronos2Pipeline`
   - `pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")`
   - Refuses silent CPU fallback by default (`allow_cpu=False`); inspects actual weight placement (`cuda` vs `cpu`) and logs initialization duration (`init_seconds`).
2. **Native Horizon, Context & Missing-Value Handling:**
   - Natively supports `prediction_length = 365` (limit `1,024`) in a single non-autoregressive pass without chunking, and context lengths up to `8,192` (`2,048` daily steps used, matching Step 6B).
   - Natively masks interior `NaN` values (`50–63` internal `NaN`s in `53` `USA` contexts from uninterpolated `5..30` d Step 2 gaps) during patching/normalization without zero-filling. All contexts contain `>= 391` contiguous non-null days, preventing the all-`NaN` scaling edge case.
3. **Batch Input Shape & `predict_quantiles()` Output Layout:**
   - Equal-length contexts (`USA`, `Sweden_1`, `Sweden_2`, `Germany`, `2,048` d) are stacked into 3D tensors/arrays `(B, 1, T)` and batched with CUDA OOM halving backoff down to `batch_size=1`. Variable-length `Netherlands` contexts (`391..1,142` d) are grouped by matching length (yielding `(1, 1, T)` batches cleanly).
   - `quantiles, median_forecast = pipeline.predict_quantiles(inputs=batch_3d, prediction_length=365, quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])`
   - Returns `quantiles`: `List[torch.Tensor]` each of shape `(1, 365, 9)` (`Q10..Q90`), and `median_forecast`: `List[torch.Tensor]` each of shape `(1, 365)` (`0.5` median quantile).
   - Raw `Q10..Q90` quantiles are preserved **unmodified** (no post-hoc sorting) so native quantile crossing is measured honestly before Step 9 conformal calibration.

---

## 4. Shared Experimental Design & Output Compliance
- Reuses `load_tsfm_origin_tasks()`, `extract_exact_lead_rows()`, `evaluate_and_save_tsfm_outputs()`, and `generate_tsfm_visualizations()` from `src/evaluation/tsfm_evaluation.py` identically (`222` Test origins / `1,105` matched targets; `123` pre-test Conformal origins / `494` matched targets; exact `[7, 30, 90, 180, 365]` d leads; `±3` d Swedish matching).
- Scheduled outputs upon genuine Colab GPU inference:
  - `results/tables/step06_chronos_predictions.csv`
  - `results/predictions/step06_chronos_conformal_predictions.csv`
  - `results/tables/step06_chronos_metrics.csv`, `step06_chronos_summary.csv`, `step06_chronos_validation_checks.csv`, `step06_chronos_execution_log.csv`
  - `results/logs/step06_chronos_failed_origins.csv` (only if failures occur)
  - 4 publication-quality 300-DPI PNGs in `results/graphs/` and `presentation/figures/`.

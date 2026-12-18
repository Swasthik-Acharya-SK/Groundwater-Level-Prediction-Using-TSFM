# STEP 6E AUDIT REPORT — Cross-Model Zero-Shot Readiness & Missing-File Report

**Date:** 2026-12-13  
**Scope:** Pre-implementation audit of Step 5 baselines and Steps 6B–6D exported CSV predictions, metrics, execution logs, validation checks, and graphs prior to implementing Step 6E (`src/evaluation/zeroshot_comparison.py` and `notebooks/09_ZeroShot_Comparison.ipynb`).

---

## 1. Audited Artifact Inventory (Real Disk State)

### A. Present & Verified Reference Files (Steps 4 & 5)
| Artifact Path | Model / Scope | Status | Verified Details |
| :--- | :--- | :--- | :--- |
| `results/tables/step04_origin_schedule.csv` | Rolling-Origin Protocol | **PRESENT** | `222` `VALID` Test origins (`1,105` target slots, `5` `USA` missing) + `123` `Conformal_Calibration` origins (`494` slots). |
| `results/tables/step05_baseline_predictions.csv` | Persistence, Seasonal Naive, DOY Climatology | **PRESENT** | `3,315` rows (`1,105` per model), `0` duplicate keys, `100%` `Target_Is_Observed == True`. |
| `results/tables/step05_baseline_metrics.csv` | Step 5 Per-Well × Horizon | **PRESENT** | `75` rows (`5` wells × `3` models × `5` leads). |
| `results/tables/step05_baseline_summary.csv` | Step 5 Multi-Scope Summary | **PRESENT** | Overall, Horizon, Well, and Best Baseline reference tables intact. |
| `results/tables/step05_baseline_validation_checks.csv` | Step 5 Integrity Log | **PRESENT** | All 5 wells validated. |

### B. Missing / Pending Colab GPU Outputs (Steps 6B, 6C, 6D)
| Model Stage | Missing Required CSVs & Directories | Missing Graph Outputs (`results/graphs/` & `presentation/figures/`) | Audit Classification |
| :--- | :--- | :--- | :--- |
| **Step 6B — TimesFM 2.5 (`timesfm`)** | `step06_timesfm_predictions.csv`, `step06_timesfm_conformal_predictions.csv` (`results/predictions/` absent), `step06_timesfm_metrics.csv`, `step06_timesfm_summary.csv`, `step06_timesfm_validation_checks.csv`, `step06_timesfm_execution_log.csv` | `step06_timesfm_{vs_baselines,wellwise_comparison,quantile_forecasts,interval_diagnostics}.png` | **MISSING — Pending Colab GPU Execution** (`notebooks/06_TimesFM_ZeroShot.ipynb`) |
| **Step 6C — Chronos-2 (`chronos`)** | `step06_chronos_predictions.csv`, `step06_chronos_conformal_predictions.csv`, `step06_chronos_metrics.csv`, `step06_chronos_summary.csv`, `step06_chronos_validation_checks.csv`, `step06_chronos_execution_log.csv` | `step06_chronos_{vs_baselines,wellwise_comparison,quantile_forecasts,interval_diagnostics}.png` | **MISSING — Pending Colab GPU Execution** (`notebooks/07_Chronos_ZeroShot.ipynb`) |
| **Step 6D — Moirai 1.1-R Base (`moirai`)** | `step06_moirai_predictions.csv`, `step06_moirai_conformal_predictions.csv`, `step06_moirai_metrics.csv`, `step06_moirai_summary.csv`, `step06_moirai_validation_checks.csv`, `step06_moirai_execution_log.csv` | `step06_moirai_{vs_baselines,wellwise_comparison,quantile_forecasts,interval_diagnostics}.png` | **MISSING — Pending Isolated Colab GPU Execution** (`notebooks/08_Moirai_ZeroShot.ipynb`) |

---

## 2. Target Alignment & Compatibility Findings
- **Reference Baseline Key Identity:** `step05_baseline_predictions.csv` establishes exact schema `['Well', 'Model', 'Origin_Date', 'Horizon', 'Target_Date', 'Matched_Actual_Date', 'Match_Offset_Days', 'Actual', 'Prediction', ...]` with **zero duplicates** and identical **1,105** targets (`222` origins) across all 3 baseline models.
- **Step 6 Schema Compatibility:** By inspection of `src/evaluation/tsfm_evaluation.py`, all three TSFM modules (`timesfm_model.py`, `chronos_model.py`, `moirai_model.py`) export identical key columns plus `Q10..Q90`, `IW_80/60/40_Raw`, `Covered_80/60/40_Raw`, `Quantiles_Monotonic`, `Context_Start/End`, and `Device`.
- **Missing-Data Honesty Policy for Step 6E:**
  - Because `0/3` Colab TSFM prediction files exist locally right now, **Step 6E MUST NOT synthesize fake TSFM metrics or plot nonexistent TSFM series.**
  - `src/evaluation/zeroshot_comparison.py` and `notebooks/09_ZeroShot_Comparison.ipynb` will:
    1. Export the real missing-file audit (`results/tables/step06e_missing_files_audit.csv`), cross-model availability & validation check table (`results/tables/step06e_validation_checks.csv`), and genuine available-model benchmark (`results/tables/step06e_available_models_comparison.csv`).
    2. Compute full **MAE, RMSE, MASE, KGE, WIS (`80/60/40%` quantiles), PICP, Mean Width, and Crossing Rate** plus generate the **5 publication-quality 300-DPI cross-model comparison graphs** automatically **once Colab GPU TSFM outputs are present** (and skip writing fake TSFM PNGs while `0/3` TSFMs are present).
    3. Verify all cross-model aggregation, WIS/PICP math, target alignment checks, and 300-DPI figure generators locally using an in-memory contract test (`save_outputs=False`).

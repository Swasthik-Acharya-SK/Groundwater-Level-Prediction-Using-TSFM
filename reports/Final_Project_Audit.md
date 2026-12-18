# FINAL PROJECT REPRODUCIBILITY & REPOSITORY AUDIT

**Project:** Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year  
**Academic Context:** BCS586 Mini Project — Dept. of CSE, SMVITM, Bantakal  
**Audit Date:** 2026-12-15 (`2026-12-14T19:10:17Z` final verified run)  
**Verification Module:** [`src/evaluation/final_consolidation.py`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/src/evaluation/final_consolidation.py)  
**Overall Audit Verdict:** **`11 PASS / 1 WARN / 0 FAIL`** (`1,117` project artifacts inventoried across `543.27 MB`, `25/25` notebooks with zero runtime errors, zero Test data leakage)

---

## 1. Repository Inventory Summary (Phase 10A)

Generated read-only into [`reports/Final_Artifact_Inventory.csv`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/reports/Final_Artifact_Inventory.csv) (excluding `.venv` and `.envs` virtual environment directories):

| Category | File Count | Total Size (Bytes) | Key Scope Verified |
| :--- | :---: | :---: | :--- |
| **Root_Project** | `3` | `6,046` | `README.md`, `requirements.txt`, `.gitignore` |
| **Config** | `1` | `10,423` | `config/project_config.py` centralized settings |
| **Source_Code** | `25` | — | Modular `data/`, `features/`, `models/`, `evaluation/`, `calibration/` scripts (incl. Step 10) |
| **Notebooks** | `25` | — | Complete Steps 1–10 research notebooks (`22` executed + `3` legacy/superseded drafts, `0` errors) |
| **Data** | `712` | `338,585,635` | `gwmodeling/challenge` raw benchmark + Step 2 processed daily grids & scalers |
| **Models** | `77` | `64,848,632` | Saved checkpoints for `QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`, and `Chronos-2 Global LoRA` |
| **Results_Tables** | `105` | — | CSV metrics, predictions, audit logs, and parameter tables across Steps 1–10 |
| **Results_Predictions** | `6` | `3,229,454` | Step 6 & Step 7B-1 prediction exports |
| **Results_Graphs** | `66` | `37,111,274` | 300-DPI exploratory, diagnostic, evaluation, and calibration visualizations |
| **Results_Logs** | `2` | `4,846` | Step 7 training & log metadata |
| **Reports** | `29` | — | Methodology specs, inspection/validation reports, experiment log, status, final reports |
| **Presentation** | `66` | — | Mirrored presentation PNGs (`65` figures) + final 19-slide `.pptx` (`6,890.7 KB`) |
| **Total (Final Workspace)** | **`1,117`** | **`543.27 MB`** | `100%` of raw datasets and Steps 0–9D artifacts preserved unmodified |

---

## 2. Notebook Execution & Supersession Audit

All `25` `.ipynb` files in `notebooks/` contain **zero error outputs**. For full academic transparency without deleting historical files:
- **`22/25` Executed Cleanly (`0` errors):** Including canonical execution notebooks `01_Data_Exploration.ipynb`, `02_Data_Preprocessing.ipynb`, `03_Aquifer_Analysis.ipynb`, `05_Baseline_Models.ipynb`, `06_TimesFM_ZeroShot.ipynb`, `07_Chronos_ZeroShot.ipynb` (plus mirror `06C_Chronos2_ZeroShot.ipynb`), `08_Moirai_ZeroShot.ipynb`, `09_ZeroShot_Comparison.ipynb`, consolidated `07_Step7_FineTuning_Training_And_Audit.ipynb`, individual `07A`–`07E` notebooks, `11_Deep_Learning_Baselines.ipynb`, `10_Unified_Model_Evaluation.ipynb`, `09A`–`09D` conformal notebooks, and `10_Final_Research_Consolidation.ipynb`.
- **`3/25` Legacy / Superseded Drafts Preserved (Unexecuted, `0` errors):**
  1. `notebooks/04_Experimental_Design.ipynb` (`4/6` code cells executed; `2` unexecuted): Step 4 schedule (`222` valid Test origins, `123` Calibration origins) was generated and verified cleanly by `src/evaluation/experimental_design.py` and consumed identically across Steps 5–9D.
  2. `notebooks/10_Chronos2_FineTuning.ipynb` (`0/5` code cells executed): Initial draft notebook superseded cleanly by executed `07B_Shared_Splits_And_SmokeTests.ipynb`, `07C_Chronos2_Global_LoRA.ipynb`, and `07_Step7_FineTuning_Training_And_Audit.ipynb`.
  3. `notebooks/12_Chronos2_Global_LoRA_Training.ipynb` (`0/7` code cells executed): Colab-sync draft superseded by genuine local RTX 2050 execution in `07C_Chronos2_Global_LoRA.ipynb` and `07_Step7_FineTuning_Training_And_Audit.ipynb`.

---

## 3. Duplication, Parity & Warning Notes

1. **Chronos-2 Zero-Shot Mirror Exports (`Results_Tables` / `Notebooks`):** Both `step06_chronos_*.csv` and `step06_chronos2_*.csv` (`06C_Chronos2_ZeroShot.ipynb` and `07_Chronos_ZeroShot.ipynb`) coexist cleanly with identical canonical Step 6C predictions. Step 8 (`unified_evaluation.py`) verified single-copy model ingestion (`1,105` unique Test rows per model).
2. **Figure Mirror Coverage (`WARN` — Non-Critical):** `65/66` PNGs in `results/graphs/` are mirrored in `presentation/figures/`. The single unmirrored graph is `step07b2_dl_smoke_comparison.png` (intermediate smoke test diagnostic, intentionally omitted from final figures).
3. **Documentation Sync Note:** `reports/PROJECT_STATUS.md` previously contained stale Step 0/Phase-1 bottom bullets beneath updated Steps 1–9D tables; those status tables are now cleanly harmonized with Step 10 completion.

---

## 4. Automated Verification Results (`step10_final_validation_checks.csv`)

| Check Name | Status | Actual | Expected | Verification Evidence |
| :--- | :---: | :--- | :--- | :--- |
| `Critical_Artifacts_Present` | **PASS** | `30/30` | `30/30` | All config, Step 3–9D CSVs, docs present |
| `Five_Well_Datasets_Intact` | **PASS** | `raw=True, processed=True` | `raw=True, processed=True` | Netherlands, USA, Sweden_1, Sweden_2, Germany |
| `All_Four_Trained_Checkpoints_Present` | **PASS** | `4/4` | `4/4` | LSTM, N-HiTS, TFT, Chronos-2 Global LoRA |
| `Step4_Rolling_Origin_Count` | **PASS** | `Test=222, Cal_Sched=123` | `Test=222, Cal_Sched=123` | Verified against `step04_origin_schedule.csv` |
| `Step8_Ten_Model_Test_Target_Parity` | **PASS** | `rows=11050, models=10` | `rows=11050, models=10` | Exact 1,105 observed slots per model |
| `Step9C_Calibrated_Test_Row_Parity` | **PASS** | `rows=7735, models=7` | `rows=7735, models=7` | 7 probabilistic models x 1,105 slots |
| `Calibrated_Quantile_Monotonicity_And_Point_Invariance` | **PASS** | `crossings=0, max_pt_diff=0.00e+00` | `crossings=0, max_pt_diff<=1e-12` | Monotonic quantiles; zero point-prediction drift |
| `Notebook_Zero_Error_Audit` | **PASS** | `25/25 error-free` | `25/25 error-free` | 22 executed + 3 legacy unexecuted drafts |
| `Final_Results_Summary_Shape` | **PASS** | `110` rows (`10` + `50` + `50`) | `10` Overall + `50` H + `50` W | Consolidated via read-only CSV join |
| `Deterministic_Baselines_NA_Preserved` | **PASS** | `na_clean=True` | `na_clean=True` | Baselines kept `N/A` on probabilistic columns |
| `Research_Figure_Mirror_Coverage` | **WARN** | `66` graphs / `65` figures | Mirrored set | `step07b2_dl_smoke_comparison.png` smoke-only |
| `Upstream_Step9D_Integrity` | **PASS** | `Step9D fails=0` | `Step9D fails=0` | Upstream SHA-256 digests unchanged |

---

## 5. Cryptographic Integrity Anchors (SHA-256)

Verified immutable digests recorded in [`results/tables/step10_execution_log.csv`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/tables/step10_execution_log.csv):
- `results/tables/step08_overall_metrics.csv`: `1e11f06a8d8873bd10244772edbc714c7d05e52edb53aca5b1f43c65e21b65a6`
- `results/tables/step09c_raw_vs_calibrated_metrics.csv`: `d8775a46d2ecf4838eb48c79dbeb7f5be4160dfc97802ab10c09ae92507cef68`
- `results/tables/step09d_overall_research_comparison.csv`: `b03fc33e4047898bd2c60a040ce4c4cbb8bc8a3e6615cc0ceb7cca0e1bf725d6`

---

## 6. Clean Environment & Reproduction Map

To reproduce any stage end-to-end without overwriting checkpoints:
1. **Steps 1–5 (CPU, `.venv` / `.envs/chronos`):** `src/data/preprocessing.py` -> `src/features/aquifer_descriptors.py` -> `src/evaluation/experimental_design.py` -> `src/models/baselines.py`.
2. **Steps 6B–6D (Isolated GPU Environments):**
   - **TimesFM 2.5 & Local PyTorch DL (`.envs/timesfm`):** `src/models/timesfm_model.py`, `src/models/deep_learning_models.py`
   - **Chronos-2 & Global LoRA (`.envs/chronos`):** `src/models/chronos_model.py`, `src/models/chronos_finetune.py`
   - **Moirai 1.1-R Base (`.envs/moirai`, `numpy~=1.26.0`, `uni2ts==2.0.0`):** `src/models/moirai_model.py`
3. **Steps 6E, 7E, 8, 9A–9D, 10 (Unified Evaluation, CQR & Consolidation in `.envs/chronos`):**
   - `src/evaluation/unified_evaluation.py` -> `src/calibration/calibration_preparation.py` -> `src/calibration/conformal_calibration.py` -> `src/calibration/calibrated_test_evaluation.py` -> `src/calibration/calibration_analysis.py` -> `src/evaluation/final_consolidation.py`.

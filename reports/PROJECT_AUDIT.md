# PROJECT AUDIT — Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)

**Project Title:** Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year  
**Academic Context:** BCS586 Mini Project | Dept. of CSE, SMVITM, Bantakal (Group No. 41; Guide: Dr. Surajit Deb Barma)  
**Audit Date:** 2026-12-13  

---

## 1. Audited Materials Inventory

| Material Category | Status in Audit | Source Inspected |
| :--- | :--- | :--- |
| **Phase-1 Presentation** | Inspected (28 slides) | `media_1797169639620_0bf05e6e.pptx` |
| **Existing Jupyter Notebook** | Inspected (94 cells: 0–93) | `ground_water_analysis_Phase_1_(2)_(2).ipynb` (`media_1797169647924_7925194f.ipynb`) |
| **Existing Python Source Code** | Inspected (stub only); companion scripts missing | `preprocessing.py` skeleton (pasted in chat); companion Phase-1 scripts referenced in Cell 0 & Slides 14–24 were **not uploaded** |
| **Datasets & Metadata** | Inspected via notebook outputs & README dumps; local raw CSVs not yet cloned | `https://github.com/gwmodeling/challenge` outputs in Notebook Cells 5–19 & Cell 15 README text |
| **Existing Graphs & Results** | Inspected via embedded notebook figures/tables & PPTX slides; standalone CSV/PNG artifacts not uploaded | Notebook Cells 13, 27, 31, 41–49, 75–91 & Slides 10–24 |
| **Research Papers & References** | Not uploaded | Only reference numbers `[1–5]` cited on Slide 3; full bibliography/PDFs not present |
| **VS Code Reference Screenshot** | Not uploaded | Referenced in Master Instructions Section 14; structural rules provided in text |

---

## 2. Task-by-Task Audit Classification

Classification categories: **Completed and verified** | **Implemented but not verified** | **Partially completed** | **Pending** | **Requires correction**

### Stage 0 — Repository & Environment Setup
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Modular project structure (`Groundwater_TSFM_Project/`) | **Pending** | Currently everything runs in a single Colab notebook with hardcoded `/content/...` paths. |
| `config/project_config.py` & environment detection | **Pending** | Parameters (`wells`, `HORIZONS`, `STEP`, `MAX_GAP`, `MIN_CTX`) are duplicated across cells. |
| `preprocessing.py` starter module | **Requires correction** | User-provided snippet has `pass` stubs only and uses a shortened header missing Section 5 fields (`WHY THIS FILE IS REQUIRED`, `HOW TO RUN`, `IMPORTANT NOTES`). |

### Step 1 — Dataset Collection and Understanding
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Clone `gwmodeling/challenge` & inspect 5 wells (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`) | **Partially completed** | Executed in Colab (Cells 3–19); raw files not yet stored in a local `data/raw/` directory. |
| Identify date columns, head column, units, site READMEs | **Completed and verified** (in Colab) | Verified in Cells 9, 11, 15: `Netherlands` uses `Unnamed: 0`, others use `Date`; target is `head` (meters). |
| Deduplicate & verify `heads.csv` vs `heads_full.csv` counts | **Requires correction** | Cell 9/17 reports `1046` rows in `Sweden_1/heads_full.csv`, whereas Cell 37 (`drop_duplicates("date")`) reports `1044` rows (2 duplicate dates). Slide 10 reports `263` vs `261` test obs in Cell 19 vs Cell 63. Needs deterministic check on raw files. |

### Step 2 — Data Preprocessing and Quality Control
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Daily calendar grid & short-gap linear interpolation (calibration) | **Implemented but not verified** locally | Cell 25 builds `{well}_processed.csv` (`<= 7` days for Sweden, `<= 4` days for daily wells) with `observed`/`interpolated` flags. Only executed in Colab; not yet modularized or locally verified. |
| Test-period daily grid (`test_series`) | **Requires correction** | Cell 65 uses `limit=6` (Sweden) and `limit=5` (daily wells) with `interpolate(method="time")` — inconsistent with Cell 25's `<= 7` / `<= 4` day rule. Also builds `test_series` only from `full[date > cutoff]` instead of full history, causing short context at early origins in Cell 85. |
| Spike flagging via IQR (without removal) | **Requires correction** | Cell 21 uses `3 * IQR`, while Cell 33 and Slide 12 use `1.5 * IQR`. Must standardize on one documented threshold. |
| Calibration-only `StandardScaler` | **Implemented but not verified** locally | Cell 35 fits strictly on calibration `observed == True` rows (`{well}_scaler.pkl`). Needs local verification and integration into DL/fine-tuning pipeline. |

### Step 3 — Aquifer Descriptors and Exploratory Analysis
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Raw & preprocessed 5-well visualizations | **Partially completed** | Generated in Cells 13, 27, 31 (Colab only); not saved in `results/graphs/` or `presentation/figures/` locally. |
| Aquifer descriptors (Seasonal amplitude, Trend, Inter-annual std, ACF at 365 d, e-fold lag) | **Implemented but not verified** (missing code) | Numeric table appears on **Slide 14**, but **no code exists** in the uploaded notebook to reproduce these descriptors. Must be re-implemented and verified. |

### Step 4 — Experimental Design
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Chronological Train / Val (last 2 yrs of calibration) / Test splits | **Partially completed** | Implemented in Cell 39 for baselines; validation set is reserved but not yet used for tuning/calibration. |
| Rolling-origin schedule (`STEP = 30`, `LEADS = [7, 30, 90, 180, 365]`) | **Requires correction** | Notebook Cell 71 produces **235 origins** (includes 39 Netherlands origins, ignoring the 379-day gap & `MIN_CTX=365`, `MAX_GAP=30`). **Slides 15 & 23** report **222 origins** (26 for Netherlands after dropping 13 early origins across the 379-day gap). Code in Cell 71 must be updated to match the corrected 222-origin rule. |
| Weekly well alignment & scoring rule | **Requires correction** | Notebook Cell 39 scores baselines only on exact calendar date matches (`Sweden_1/2` drop to sparse matches), while Slides 15 & 23 place weekly wells on a daily grid and score against the nearest observation within `±3 days`. |

### Step 5 — Baseline Forecasting
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Persistence, Seasonal Naive, Day-of-Year Climatology | **Requires correction** | Implemented in Cell 39–49, **but** metrics conflict with Slide 18/19/20/21 because Cell 39 did not use the 222-origin daily-grid + `±3d` weekly rule, and Cell 43 exported `baseline_metrics.csv` *before* Cell 45 fixed the MASE denominator leakage! |
| Training-only MASE denominator | **Partially completed** | Fixed in Cell 45 in memory, but `baseline_metrics.csv` was already written in Cell 43 with the leaky calibration-inclusive denominator. |

### Step 6 — Time Series Foundation Models (Zero-Shot)
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| **TimesFM 2.5 (200M)** (`use_continuous_quantile_head=False`) | **Requires correction** | Executed in Cell 73 (`157,920` rows across `235` origins), **but** Cell 89 evaluates errors averaged over **all days `1..H`** rather than at the **exact lead time `H`**, and uses `235` origins instead of `222`. |
| **TimesFM 2.5 (200M)** (`use_continuous_quantile_head=True`) & exact-lead scoring | **Implemented but not verified** (missing code) | Results shown on **Slides 20–24**, but the script that ran this configuration is **not in the uploaded files**. Must be cleanly implemented and re-verified. |
| **Chronos** zero-shot forecasting | **Pending** | Listed on Slide 7 & Slide 25; no code or experiments exist yet. |
| **Moirai** zero-shot forecasting | **Pending** | Listed on Slide 7 & Slide 25; no code or experiments exist yet. |

### Step 7 — Fine-Tuning and Deep Learning Models
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Fine-tuned TSFMs (per-well / pooled) | **Pending** | Listed for Phase 2 on Slide 9 & Slide 25. |
| Local DL baselines: **LSTM**, **N-HiTS**, **TFT** (with quantile loss) | **Pending** | Listed for Phase 2 on Slide 9 & Slide 25. |

### Step 8 — Accuracy Evaluation
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Point metrics: MAE, RMSE, MASE | **Requires correction** | Cell 89 computes MAE/RMSE/MAPE (not MASE or KGE) on cumulative `1..H` days instead of exact lead day `H`. |
| Kling–Gupta Efficiency (**KGE**) | **Implemented but not verified** (missing code) | Listed on Slide 17 & Slide 23, absent from the uploaded notebook. |

### Step 9 — Prediction-Interval Calibration
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Native quantile evaluation (80%, 60%, 40% PICP, width, WIS) | **Requires correction** | Cell 91 evaluates 80% IS/PICP only, and **mistakenly runs on `calibration_df`** (60% calibration slice) instead of `test_df`. 60% and 40% intervals and multi-quantile WIS are missing. |
| Quantile crossing & collapse diagnostics | **Partially completed** | Monotonicity checked on 1 origin in Cell 75; collapse discovered (`25.60%` overall in Cell 91; `0–14%` at 180–365d on Slide 22). |
| Chronological split-conformal calibration | **Requires correction** | Cell 87 splits **test-period** origins 60/40 (reducing test evaluation to 40% of origins — only ~10–20 origins per well). Need user decision on whether conformal calibration should use the **2-year validation window** (no test-origin loss) or chronological test-origin split. Also Cell 89 failed to match `Calibrated_Lower_80`/`Calibrated_Upper_80`. |

### Step 10 — Comparative Analysis and Reporting
| Task | Classification | Evidence & Notes |
| :--- | :--- | :--- |
| Cross-model, horizon, and aquifer comparative analysis + block bootstrap | **Pending** | Marked "In progress" / "Next phase" on Slides 9 & 25. |
| Final packaging / reproducibility scripts | **Requires correction** | Cell 93 fails with `NameError` (`ORIGINS`, `LEADS`, etc. undefined in the notebook) and imports `google.colab.files` unconditionally. |
| Master Notebook Design Compliance (Section 14) | **Requires correction** | Current notebook lacks `# Final Summary`, **Observation / Interpretation / Research significance** cells after outputs, and standardized **Purpose / Research relevance / Implementation / Expected output** blocks before all major code cells. |

---

## 3. Critical Inconsistencies Identified

1. **Notebook vs. Slides Pipeline Divergence:** The uploaded notebook (`235` origins, cumulative `1..H` scoring for TimesFM, discrete quantile head only, no KGE, no aquifer descriptors) reflects an **earlier** snapshot than Slides 14, 18, 20–24 (`222` origins, exact-lead scoring, `±3d` weekly matching, KGE, continuous quantile head, aquifer descriptors).
2. **Baseline vs. TimesFM Scoring Mismatch Inside the Notebook:** Cell 39 scores baselines at exact target day `H`, whereas Cell 89 scores TimesFM averaged over days `1..H`. They cannot be validly compared in the same table/plot without aligning to exact lead `H`.
3. **Leaky `baseline_metrics.csv` Export Order:** Cell 43 saves `baseline_metrics.csv` using the calibration-inclusive MASE denominator; Cell 45 corrects MASE in memory afterward without re-saving the CSV.
4. **Daily-Grid Interpolation Threshold Mismatch:** Calibration preprocessing (Cell 25) interpolates gaps `<= 4` days (`<= 7` weekly); `test_series` (Cell 65) uses `limit=5` (`limit=6` weekly) with `method="time"`.
5. **Context Truncation Bug in Cell 85:** `per_origin_quantiles` builds context from `test_series[well]["daily"]` (post-calibration only) instead of `full` history, starving early origins of historical context.
6. **Wrong DataFrame Evaluated in Cell 91:** Interval evaluation runs on `calibration_df` instead of `test_df` (and Cell 89 searches for `Lower_80`/`Upper_80` instead of `Calibrated_Lower_80`/`Calibrated_Upper_80`).
7. **Spike Threshold Conflict:** Cell 21 uses `3 * IQR`; Cell 33 and Slide 12 use `1.5 * IQR`.
8. **Undefined Variables in Cell 93:** Packaging cell references `ORIGINS`, `LEADS`, `MAX_GAP`, `MIN_CTX`, `STEP`, `tsfm_eval_df`, etc., which are not defined in the notebook.

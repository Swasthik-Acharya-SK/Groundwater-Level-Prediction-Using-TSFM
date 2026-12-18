# EXISTING WORK SUMMARY

This document summarizes the exact contents, verified numbers, and code artifacts observed in the materials provided prior to rebuilding the project cleanly.

---

## 1. Uploaded Presentation (`media_1797169639620_0bf05e6e.pptx` — 28 Slides)

- **Slides 1–6 (Front Matter & Framing):** SMVITM BCS586 Mini Project (Group No. 41); defines research gap (no systematic evaluation of zero-shot and fine-tuned TSFMs vs. local DL & naive baselines across 7d–365d leads and prediction-interval calibration across aquifer types) and 3 main objectives.
- **Slides 7–9 (Framework & Progress):**
  - Compares 4 model families: Naive Baselines (`Persistence`, `Seasonal Naive`, `Climatology`), Zero-Shot TSFMs (`Chronos`, `TimesFM`, `Moirai`), Fine-Tuned TSFMs (`per-well / pooled`), and Local DL (`LSTM`, `N-HiTS`, `TFT`).
  - Reports Step 1–5 done, Step 6 TimesFM done (Chronos/Moirai pending), Step 7–8 next phase, Step 9 done for baselines + TimesFM, Step 10 in progress.
- **Slides 10–14 (Data, Preprocessing & Aquifer Descriptors):**
  - 5 wells from `gwmodeling/challenge`:
    - `Netherlands`: Unconfined peat over fine sand (Drenthe), Daily, `5,696` cal obs (2000–2015), `1,527` test obs (2016-09 to 2020-11), **379-day gap** before first test obs.
    - `USA`: Confined fractured bedrock (Connecticut), Daily, `5,268` cal obs (2002–2016), `1,774` test obs (2017-01 to 2021-12).
    - `Sweden_1`: Unconfined fractured granite, Weekly, `783` cal obs (2001–2015), `261` test obs (2016-01 to 2020-12).
    - `Sweden_2`: Unconfined glacial till over granite, Weekly, `783` cal obs (2001–2015), `261` test obs (2016-01 to 2020-12).
    - `Germany`: Confined Malm karst, partly artesian (Bavaria), Daily, `5,359` cal obs (2002–2016), `1,826` test obs (2017-01 to 2021-12).
  - **Slide 14 (Aquifer Descriptors Table):** Reports seasonal amplitude (0.153–2.157 m), trend (-0.054 to +0.024 m/yr), inter-annual std (0.042–0.447 m), ACF at 365 d (0.121–0.580), and e-fold lag (51–81 d). *(Source code not uploaded.)*
- **Slides 15–24 (Corrected Experimental Setup & Results):**
  - **222 rolling origins** every 30 days (`Netherlands` 26 after dropping 13 early origins across the 379-day gap; others 49 each).
  - Exact-day scoring (`7, 30, 90, 180, 365` d) with `±3` day matching for weekly Sweden wells; `MAX_GAP = 30`, `MIN_CTX = 365`, `STEP = 30`.
  - Metrics listed: `MASE`, `RMSE`, `KGE`, `WIS`, `PICP` (80%, 60%, 40%), interval width.
  - **Key reported findings:** TimesFM 2.5 zero-shot beats baselines at 7d in 4/5 wells and 30d in 3/5 wells; from 90d onward, Climatology or Seasonal Naive wins everywhere. Default discrete quantile head collapses to `0–14%` 80% coverage at 180–365d; `use_continuous_quantile_head=True` restores `54–90%` coverage.
- **Slides 25–28 (Next Phase & Outcomes):** Lists Chronos, Moirai, TSFM fine-tuning, LSTM/N-HiTS/TFT, conformal recalibration, block bootstrap, and final report/paper.

---

## 2. Uploaded Notebook (`ground_water_analysis_Phase_1_(2)_(2).ipynb` — 94 Cells)

- **Cells 0–19 (Ingestion & Exploration):** Clones `gwmodeling/challenge`, inspects `heads.csv` and `heads_full.csv`, prints all READMEs, plots `groundwater_timeseries.png`, saves `test_data_summary.csv`.
- **Cells 20–35 (Quality Control & Preprocessing):**
  - Audits gaps & duplicates (`0` duplicates in calibration `heads.csv`).
  - Builds daily grid `{well}_processed.csv` (`<= 7` days for Sweden, `<= 4` days for daily wells) with `observed` and `interpolated` flags.
  - Plots `{well}_preprocessing.png` and `{well}_trend.png`.
  - Flags `1.5 * IQR` first-difference spikes (`{well}_outliers.csv`, `outlier_summary.csv`) without removal (note Cell 21 earlier used `3 * IQR`).
  - Fits `StandardScaler` strictly on calibration `observed == True` (`{well}_scaled.csv`, `{well}_scaler.pkl`, `scaling_summary.csv`).
- **Cells 36–49 (Naive Baselines):**
  - Evaluates Persistence, Seasonal Naive, and DOY Climatology (`±7` day cyclic window) on calibration/test split (`last 2 years` reserved as validation).
  - Exports `baseline_predictions.csv`, `baseline_metrics.csv`, `{well}_baseline_rmse.png`, `baseline_model_comparison.csv`. *(Note: `baseline_metrics.csv` was exported before the Cell 45 training-only MASE fix, and uses exact-date matching without daily-grid `±3d` weekly alignment.)*
- **Cells 50–81 (TimesFM 2.5 Setup & Rolling Forecast Generation):**
  - Installs `timesfm[torch]==2.0.2`, loads `google/timesfm-2.5-200m-pytorch` on CPU (`PyTorch 2.14.1+cpu, CUDA available: False`), compiles with `max_context=2048, max_horizon=512, use_continuous_quantile_head=False`.
  - Discovers 379-day Netherlands post-calibration gap via single-origin check.
  - Builds `235` rolling origins (`39` Netherlands + `49*4`), generates `157,920` point-forecast rows (`rolling_forecasts_df`), validates row counts & date arithmetic.
- **Cells 82–93 (Quantiles, Conformal Calibration & Final Evaluation):**
  - Generates `85,775` rows of `Q10..Q90` (`per_origin_quantile_predictions.csv`), using `test_series[well]["daily"]` (post-calibration context only).
  - Applies 60/40 chronological origin split conformal calibration (`calibrated_prediction_intervals.csv`, `interval_calibration_corrections.csv`, `interval_calibration_results.csv`).
  - Cell 89 evaluates point forecasts averaged across days `1..H` (`100,860` matched samples; overall MAE `0.3674`, RMSE `0.6083`) and fails to find `Calibrated_Lower_80`/`Calibrated_Upper_80`.
  - Cell 91 computes 80% coverage (`25.60%` overall) and Interval Score on `calibration_df` (raw `Q10`–`Q90`) rather than `test_df`.
  - Cell 93 attempts to zip outputs via Colab-only calls and undefined variables (`ORIGINS`, `LEADS`, etc.).

---

## 3. Uploaded Python Code Stub (`preprocessing.py`)

- Contains a shortened module docstring and three unimplemented (`pass`) function signatures: `load_groundwater_data(file_path)`, `check_missing_values(data)`, and `preprocess_groundwater_data(data)`.

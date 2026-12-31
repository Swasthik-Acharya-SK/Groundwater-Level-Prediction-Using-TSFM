# Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)

**Full Title:** *Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year*  
**Academic Context:** BCS586 Mini Project — Department of Computer Science and Engineering, Shri Madhwa Vadiraja Institute of Technology and Management (SMVITM), Bantakal  
**Project Group:** Group No. 41 (Shravan Shetty, Shreyas Bhat, Swasthik Acharya, Vishnu Prasad) | **Guide:** Dr. Surajit Deb Barma  
**Live Website:** [Groundwater TSFM Research Dashboard (Streamlit Community Cloud)](https://groundwater-level-prediction-using-tsfm-fmxtl8bercmlriumrdban4.streamlit.app/)  

---

## 1. Project Overview

This project benchmarks zero-shot and fine-tuned **Time Series Foundation Models (TSFMs)** (`TimesFM`, `Chronos`, `Moirai`) against **naive statistical baselines** (`Persistence`, `Seasonal Naive`, `Day-of-Year Climatology`) and **locally trained deep learning models** (`LSTM`, `N-HiTS`, `Temporal Fusion Transformer`) for daily groundwater head forecasting across **five lead times**: `7`, `30`, `90`, `180`, and `365` days.

In addition to point-forecast accuracy (`MAE`, `RMSE`, training-only `MASE`, `KGE`), the study evaluates **prediction-interval calibration** (`PICP` at 80%, 60%, and 40% nominal levels, mean interval width, Weighted Interval Score `WIS`, quantile crossing, and leak-free chronological conformal calibration).

---

## 2. Benchmark Datasets

All groundwater records come from the public [Groundwater Time Series Modelling Challenge (`gwmodeling/challenge`)](https://github.com/gwmodeling/challenge) repository across five hydrogeologically distinct wells:

1. **Netherlands** — Unconfined peat over fine sand (Drenthe), Daily *(contains a 379-day gap between calibration end and test start)*
2. **USA** — Confined fractured bedrock (Connecticut), Daily
3. **Sweden_1** — Unconfined fractured granite, Weekly *(placed on a daily grid for modeling; scored via ±3-day matching)*
4. **Sweden_2** — Unconfined glacial till over granite, Weekly *(placed on a daily grid for modeling; scored via ±3-day matching)*
5. **Germany** — Confined Malm karst, partly artesian (Bavaria), Daily

---

## 3. Confirmed Methodology Rules

- **Experimental Design:** Rolling-origin evaluation with `STEP = 30` days, `MAX_GAP = 30` days, `MIN_CTX = 365` days, exact-lead-day scoring at `[7, 30, 90, 180, 365]` days, and `±3`-day nearest-observation matching for weekly Sweden wells (target reference: `222` origins, independently recalculated and verified per well).
- **Preprocessing & Quality Control:** Short-gap linear interpolation only (`<= 4` days for daily wells, `<= 7` days for weekly wells), preserving `observed` and `interpolated` flags; `1.5 × IQR` first-difference spike flagging without deleting valid observations; `StandardScaler` fit strictly on original calibration observations.
- **Conformal Calibration:** Chronologically separated using the **last 2 years of the calibration period** so test observations are never used to fit conformal corrections.

---

## 4. Execution Environments

| Environment | Primary Role | Notes |
| :--- | :--- | :--- |
| **Google Antigravity IDE / VS Code (Local Python)** | Project structure, preprocessing, validation, baseline models, metric evaluation, conformal calibration, visualization, reports | Lightweight CPU dependencies only; no local GPU assumed. |
| **Google Colab (GPU)** | Zero-shot TSFM inference (`TimesFM`, `Chronos`, `Moirai`), TSFM fine-tuning, and local DL training (`LSTM`, `N-HiTS`, `TFT`) | Install GPU/TSFM dependencies inside Colab and export predictions to `results/predictions/`. |

---

## 5. Project Structure & Documentation

- `config/project_config.py` — Single source of truth for paths, well definitions, lead times, preprocessing limits, and experimental parameters.
- `reports/PROJECT_AUDIT.md` — Audit of Phase-1 presentation, notebook, and identified inconsistencies.
- `reports/methodology.md` — Confirmed end-to-end experimental methodology (Steps 1–10).
- `reports/experiment_log.md` — Chronological log of verified executions and environment versions.
- `reports/Final_Research_Report.md` — Complete 25-section Step 10 academic research report.
- `reports/Final_Project_Audit.md` — Step 10 repository & reproducibility audit (`11 PASS / 1 WARN / 0 FAIL`).
- `reports/Final_Results_Summary.csv` — Canonical read-only Overall (`n=10`), Horizon-Wise (`n=50`), and Well-Wise (`n=50`) benchmark synthesis.
- `reports/Final_Artifact_Inventory.csv` — Complete workspace artifact inventory (`1,108+` project files).
- `presentation/Groundwater_TSFM_Final_Presentation.pptx` — 19-slide 16:9 final project defense presentation embedding 17 genuine 300-DPI research figures.
- `notebooks/10_Final_Research_Consolidation.ipynb` — Final executed academic consolidation & sign-off notebook.
- `website/app.py` — 6-page interactive Streamlit research demonstration website ([Live Deployment](https://groundwater-level-prediction-using-tsfm-fmxtl8bercmlriumrdban4.streamlit.app/)) covering Home Overview, Country & Well Map, Forecast Dashboard, 10-Model Comparison, Evaluation Dashboard, and Custom Groundwater Prediction (`Chronos-2` CSV upload).

---

## 6. Key Verified Research Findings (1,105 Matched Test Targets)

- **Best Overall Point & Probabilistic Model:** **Chronos-2 Global LoRA** (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`, calibrated `WIS = 0.2028 m`, calibrated `PICP_80 = 81.36%`), winning `16/25` well-horizon baseline comparisons and beating strict zero-shot `Chronos-2` (`MAE = 0.2804 m`, paired WIS block bootstrap `p = 0.0000`).
- **Pretrained TSFMs vs. Local Deep Learning & Baselines:** All four TSFMs (`Chronos-2 LoRA`, `Chronos-2 ZS`, `TimesFM 2.5`, `Moirai 1.1-R`) outperform `QuantileLSTM` (`MAE = 0.3342 m`), `QuantileNHiTS` (`0.3433 m`), `QuantileTFT` (`0.3720 m`), `Day-of-Year Climatology` (`0.3617 m`), `Seasonal Naive` (`0.3986 m`), and `Persistence` (`0.4519 m`).
- **Horizon-Wise CQR Calibration:** Fitting finite-sample CQR strictly on `494` pre-test `Conformal_Calibration` slots keeps point metrics unchanged (`0.00e+00 m` diff), lowers `WIS` in `6/7` probabilistic models, and aligns all four TSFMs (`80.63%–81.45%`) inside `L=3` origin-block `95%` confidence intervals, while highlighting conditional undercoverage on `QuantileNHiTS` (`70.59%`) and weekly `Sweden_1` local DL (`48.98%–52.65%`).

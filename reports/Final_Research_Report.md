# FINAL RESEARCH REPORT

---

## 1. Title Page

**Project Title:**  
**Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year**

| Academic Metadata | Project Details |
| :--- | :--- |
| **Course / Subject** | Mini Project (`BCS586`) |
| **Institution** | Shri Madhwa Vadiraja Institute of Technology and Management (SMVITM), Bantakal |
| **Department** | Department of Computer Science and Engineering |
| **Project Group** | Group No. `41` |
| **Team Members** | Shravan Shetty (`4MW24CS141`), Shreyas Bhat (`4MW24CS154`), Swasthik Acharya (`4MW24CS172`), Vishnu Prasad (`4MW24CS182`) |
| **Faculty Guide** | Dr. Surajit Deb Barma, Assistant Professor, Dept. of CSE, SMVITM |
| **Benchmark Dataset** | [Groundwater Time Series Modelling Challenge (`gwmodeling/challenge`)](https://github.com/gwmodeling/challenge) |
| **Completion Date** | December 15, 2026 |
| **Verification Source** | [`Final_Results_Summary.csv`](Final_Results_Summary.csv), [`results/tables/step11/`](../results/tables/step11/), [`reports/Step12_Final_Audit.md`](Step12_Final_Audit.md) |

---

## 2. Abstract

Accurate multi-horizon groundwater head forecasting from one week (`7` days) to one year (`365` days) supports sustainable well-field management and drought mitigation. While local neural networks require site-specific training and often degrade under sparse monitoring, off-the-shelf Time Series Foundation Models (TSFMs) enable zero-shot forecasting but require rigorous evaluation of both point accuracy and prediction-interval calibration across hydrological lead times. This research systematically benchmarks **10 forecasting models**—three statistical baselines (`Persistence`, `Seasonal Naive`, `Day-of-Year Climatology`), three zero-shot TSFMs (`TimesFM 2.5 (200M)`, `Chronos-2 Zero-Shot`, `Moirai 1.1-R Base`), one parameter-efficient fine-tuned TSFM (`Chronos-2 Global LoRA`), and three locally trained PyTorch quantile networks (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`)—across five hydrogeologically distinct wells (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`) under a strict, leakage-free `222`-origin rolling protocol (`1,105` genuine observed Test targets and `494` pre-test `Conformal_Calibration` targets). Overall, **`Chronos-2 Global LoRA`** ranks first across every aggregate point and probabilistic metric (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`, `16/25` well-horizon baseline wins, calibrated `WIS = 0.2028 m`), improving significantly over strict zero-shot `Chronos-2 Zero-Shot` (`MAE = 0.2804 m`, paired block-bootstrap `WIS` difference `+0.0088 m`, $p = 0.0000$) while updating only `1.00%` (`1.21M`) LoRA parameters. Raw uncalibrated `80%` prediction intervals undercovered universally (`59.46%` to `76.92%`). Applying strictly pre-test **`Horizon_Wise` Conformalized Quantile Regression (CQR)** kept point predictions strictly invariant (`max diff = 0.00e+00 m`), eliminated quantile crossings (`0 / 7,735`), reduced `WIS` across `6/7` probabilistic models, and brought all four foundation models (`80.63%–81.45%`) inside `L = 3` origin-block bootstrap `95%` confidence intervals (`[77.96%, 84.42%]`), while **`QuantileNHiTS`** remained significantly undercovering (`70.59%`, CI `[67.03%, 74.11%]`) and `10/35` individual well evaluations exposed residual conditional miscalibration on weekly `Sweden_1` local DL (`48.98%–52.65%`) and non-stationary `Netherlands`.

---

## 3. Keywords

Groundwater Level Forecasting; Time Series Foundation Models; Chronos-2; TimesFM 2.5; Moirai 1.1-R; Low-Rank Adaptation (LoRA); Conformalized Quantile Regression; Rolling-Origin Evaluation; Origin-Block Bootstrap; Uncertainty Calibration.

---

## 4. Introduction

Groundwater sustains municipal drinking water, agriculture, and ecological baseflow, yet subsurface storage responds with complex lag structures spanning shallow unconsolidated sands, deep fractured crystalline bedrock, glacial till, and karstic aquifers. Forecasting hydraulic head variations at operational horizons ranging from **one week (`7` days)** to **one year (`365` days)** requires models capable of handling both short-term persistence and multi-season recharge cycles, as well as irregular observation cadences (`Daily` vs. `Weekly`) and multi-month sensor outages (`Netherlands` `379`-day gap). Recent advances in pretrained **Time Series Foundation Models (TSFMs)** offer zero-shot forecasting without site-specific training, motivating a controlled scientific evaluation comparing zero-shot TSFMs, parameter-efficient LoRA fine-tuning, locally trained deep learning architectures, and classical hydrological baselines on identical ground-truth groundwater observations.

---

## 5. Background

Classical hydrological forecasting relies on site-calibrated statistical benchmarks (such as lag persistence, seasonal naive baselines, and climatological day-of-year averages) or local supervised neural networks trained independently or globally across curated training windows. Locally trained sequence models (`LSTM`, `N-HiTS`, `TFT`) learn mapping weights directly from limited groundwater series, making them sensitive to sparse weekly sampling or drought distribution shifts. By contrast, foundation models pretrained on massive multi-domain corpora—such as `google/timesfm-2.5-200m-pytorch` (decoder-only patched attention with continuous quantile heads), `amazon/chronos-2` (direct multi-step quantile forecasting supporting LoRA), and `Salesforce/moirai-1.1-R-base` (masked encoder mixture distribution sampling)—process long causal contexts (`<= 2,048` steps) to predict arbitrary horizons (`365` days) in a single pass with predictive quantiles (`Q10–Q90`).

---

## 6. Motivation

Reliable groundwater decision-making requires calibrated uncertainty bounds alongside point predictions: an interval that collapses at long lead times understates drought or flooding risk, while an excessively wide interval provides poor operational guidance. Preliminary Phase 1 exploration in [`media_1797169639620_0bf05e6e.pptx`](https://github.com/gwmodeling/challenge) and [`ground_water_analysis_Phase_1_(2)_(2).ipynb`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/reports/EXISTING_WORK_SUMMARY.md) demonstrated that `TimesFM 2.5` with its default discrete quantile head suffered catastrophic interval collapse at `180–365` days (`0%–14%` coverage) and exposed subtle methodological leaks (cumulative `1..H` error averaging, calibration-inclusive `MASE` denominators, and `235`-origin evaluation across a `379`-day gap). This motivated rebuilding an end-to-end, zero-leakage, `12`-step comparative evaluation spanning all three TSFM families, LoRA adaptation, three quantile deep-learning architectures, three classical baselines, and formal Conformalized Quantile Regression.

---

## 7. Problem Statement

Given historical daily-grid univariate groundwater hydraulic head records across monitoring wells spanning contrasting hydrogeological settings (`Unconfined` peat/granite/till and `Confined` bedrock/karst) and sampling intervals (`Daily` and `Weekly`):
1. How accurately do zero-shot and LoRA fine-tuned Time Series Foundation Models predict exact future hydraulic heads at lead times of `7`, `30`, `90`, `180`, and `365` days compared against classical naive baselines and locally trained PyTorch quantile networks (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`)?
2. How well calibrated are their native `Q10–Q90` prediction intervals (`80%`, `60%`, `40%`), and can strictly pre-test `Horizon_Wise` Conformalized Quantile Regression (`CQR`) establish statistically valid empirical coverage on unseen independent Test observations without degrading point accuracy?

---

## 8. Research Objectives

1. **Zero-Leakage Experimental Framework:** Implement and verify a causal rolling-origin benchmark respecting gaps `> MAX_GAP = 30` days (`379`-day `Netherlands` gap), minimum contiguous context `MIN_CTX = 365` days, uninterpolated genuine observed targets (`observed == True`), exact-lead evaluation at `[7, 30, 90, 180, 365]` days, and $\pm 3$-day matching for weekly Swedish wells.
2. **Baseline vs. Zero-Shot TSFM Benchmarking:** Evaluate `Persistence`, `Seasonal Naive`, and `Day-of-Year Climatology` against `TimesFM 2.5 (200M)`, `Chronos-2 Zero-Shot`, and `Moirai 1.1-R Base` using `MAE`, `RMSE`, training-only `MASE`, `Mean_Well_KGE`, and proper probabilistic metrics (`WIS`, `PICP`, `Width`).
3. **Global LoRA Fine-Tuning & Local Deep Learning Comparison:** Perform parameter-efficient Global LoRA fine-tuning of `amazon/chronos-2` strictly on `Train_Fit` / `Train_Val` partitions and benchmark against pure-PyTorch `QuantileLSTM`, `QuantileNHiTS`, and `QuantileTFT`.
4. **Pre-Test Conformal Calibration & Block Uncertainty Quantification:** Fit and select an exchangeability-justified conformal grouping strategy strictly on `Conformal_Calibration` (`494` pre-test slots), apply frozen adjustments to untouched Test predictions, and quantify uncertainty via stratified `L = 3` origin-block bootstrapping (`B = 2,000`).

---

## 9. Research Questions

1. **RQ1 (Point Accuracy):** Do pretrained zero-shot and LoRA fine-tuned TSFMs consistently outperform naive hydrological baselines and locally trained deep-learning quantile models across `7–365`-day horizons?
2. **RQ2 (Horizon Regime Shifts):** How does relative model ranking evolve from short autoregressive leads (`7–30` d) to anti-phase seasonal transition leads (`90–180` d) and full annual cycles (`365` d)?
3. **RQ3 (Well & Cadence Sensitivity):** How do aquifer variance, multi-year drought shifts, and weekly vs. daily observation cadences affect foundation model vs. local deep-learning performance?
4. **RQ4 (Interval Calibration & Statistical Guarantees):** Does pre-test `Horizon_Wise` CQR restore nominal `80%`, `60%`, and `40%` empirical coverage across all seven probabilistic models under dependent rolling-origin sampling, and where do marginal vs. conditional guarantees break down?

---

## 10. Literature Review

*(Grounded strictly in authenticated source records inspected in [`reports/Final_References.csv`](Final_References.csv), [`data/raw/challenge/README.md`](../data/raw/challenge/README.md), [`reports/EXISTING_WORK_SUMMARY.md`](EXISTING_WORK_SUMMARY.md), and module documentation. Primary external journal papers not uploaded in the repository are flagged for manual bibliographic confirmation in Section 30.)*

1. **Groundwater Time Series Benchmark (`gwmodeling/challenge`):** Collenteur, Haaf, Liesch, Wunsch, and Bakker (`EGU 2022` / `HESS 28, 5193, 2024`) established the five-well international modeling challenge spanning diverse sedimentary, fractured, glacial, and karstic European/North American aquifers, highlighting the diversity between lumped conceptual, grey-box, and data-driven black-box hydrological models.
2. **Time Series Foundation Models:** Phase 1 project framing (`media_1797169639620_0bf05e6e.pptx`, Slide 4, citations `[1–3]`) introduced zero-shot transformers including Google's patched decoder-only `TimesFM 2.5` (`google/timesfm-2.5-200m-pytorch`), Amazon's `Chronos-2` (`amazon/chronos-2`), and Salesforce's `Moirai 1.1-R Base` (`Salesforce/moirai-1.1-R-base`) to replace per-well retraining with universal cross-domain forecasting representations.
3. **Local Neural Groundwater Forecasting (`[4, 5]` in Phase 1):** Traditional machine-learning approaches (`LSTM`, `CNN`, `N-HiTS`, `TFT`) learn local temporal dependencies directly from historical groundwater sequences and meteorological drivers (`E-OBS`, `NOAA/USGS`) per monitoring well.
4. **Conformalized Quantile Regression (`CQR`):** Romano, Patterson, and Candès (2019), implemented in [`src/calibration/conformal_calibration.py`](../src/calibration/conformal_calibration.py), provide finite-sample marginal coverage guarantees without distributional assumptions by extracting order statistics over held-out calibration nonconformity scores (`E_i = max(q_low - y_i, y_i - q_high)`).

---

## 11. Research Gap

As established in [`reports/PROJECT_AUDIT.md`](PROJECT_AUDIT.md) and Phase 1 Slide 9:
1. Prior groundwater benchmarking lacked side-by-side comparison across **all three modern TSFM families** (`TimesFM 2.5`, `Chronos-2`, `Moirai 1.1-R`), **parameter-efficient LoRA TSFM fine-tuning**, **quantile-trained local DL architectures** (`LSTM`, `N-HiTS`, `TFT`), and **causal naive baselines** on identical uninterpolated Test targets.
2. Prior studies did not jointly evaluate **point accuracy and finite-sample conformal interval calibration** (`PICP`, `WIS`, `Width`) across horizons `7–365` days under strict pre-test data isolation and overlapping rolling-origin dependence (`Cluster Design Effect`).

---

## 12. Proposed Methodology

The implemented `12`-step modular workflow (`config/project_config.py`, `src/`) enforces strict chronological isolation at every boundary:
1. **Steps 1–3:** Clone unmodified `gwmodeling/challenge`, resolve `Sweden_1` duplicate records transparently, construct daily-grid series with short-gap-only linear interpolation (`<= 4d` daily / `<= 7d` weekly), preserve `observed/interpolated/missing` flags, detect `1.5 x IQR` spikes non-destructively, and extract calibration-only hydrogeological descriptors.
2. **Steps 4–5:** Partition each well chronologically into `Train`, pre-test `Conformal_Calibration` (`final 2 years` of `heads.csv`), and `Test` (`heads_full.csv` post-calibration), construct the `222`-origin Test (`STEP = 30`, `MAX_GAP = 30`, `MIN_CTX = 365`) and `123`-origin Calibration schedules, and score causal naive baselines.
3. **Steps 6–7:** Run strictly zero-shot GPU inference for `TimesFM 2.5`, `Chronos-2`, and `Moirai 1.1-R Base` in isolated dependency environments (`.envs/timesfm`, `.envs/chronos`, `.envs/moirai`), subdivide `Train` into `Train_Fit` + `Train_Val` (`1` year) to train `Chronos-2 Global LoRA` (`r=8, alpha=16`) and pure-PyTorch `QuantileLSTM`/`QuantileNHiTS`/`QuantileTFT` with `observed == True` masked quantile loss.
4. **Steps 8–12:** Perform unified `10`-model evaluation (`Step 8`), freeze `Horizon_Wise` CQR calibration on `494` pre-test slots (`Steps 9A–9B`), score held-out `Test` calibration (`Step 9C`), run `B=2,000, L=3` origin-block bootstrap uncertainty (`Step 9D`), and consolidate audit, figures, report, paper, and defense presentation (`Steps 10–12`).

---

## 13. Dataset Description

All five wells come verbatim from [`data/raw/challenge/`](../data/raw/challenge/README.md) and [`results/tables/step11/step11b_groundwater_data_summary.csv`](../results/tables/step11/step11b_groundwater_data_summary.csv):

| Well | Region & Geology (`Step 3`) | Raw Cadence | Daily-Grid Rows | Genuine `Observed` | Short-Gap `Interpolated` | Unbridged `Missing` | Head Mean ± Std (m) | Seasonal Amp (m) | `Train_End` -> `Val_Conformal` -> `Test` | Boundary Gap (d) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Netherlands** | Drenthe; Unconfined peat (`~1.5 m`) / sand | Daily | `7,637` | `7,223` | `3` | `411` | `11.202 ± 0.143` | `0.188` | `2013-09-09` \| `2013-09-10..2015-09-10` \| `2016-09-23..2020-11-27` | **378** (`379`-d diff) |
| **USA** | Connecticut; Confined crystalline bedrock | Daily | `7,246` | `7,042` | `34` | `170` | `152.210 ± 0.990` | `2.272` | `2014-12-25` \| `2014-12-26..2016-12-26` \| `2017-01-18..2021-12-31` | `22` |
| **Sweden_1** | N. Sweden; Unconfined fractured granite | Weekly | `7,302` | `1,044` | `6,258` | `0` | `241.073 ± 0.316` | `0.744` | `2013-12-28` \| `2013-12-29..2015-12-29` \| `2016-01-05..2020-12-29` | `0` |
| **Sweden_2** | Abisko; Unconfined glacial till / granite | Weekly | `7,302` | `1,044` | `6,258` | `0` | `347.423 ± 0.890` | `1.729` | `2013-12-28` \| `2013-12-29..2015-12-29` \| `2016-01-05..2020-12-29` | `0` |
| **Germany** | Bavaria; Confined Malm karst (artesian) | Daily | `7,185` | `7,185` | `0` | `0` | `374.670 ± 0.307` | `0.590` | `2014-12-30` \| `2014-12-31..2016-12-31` \| `2017-01-01..2021-12-31` | `0` |

![Five-Well Hydrographs](../results/graphs/step11/step11b_five_well_groundwater_trends.png)
*Figure 13.1: Daily-grid groundwater head series across all five benchmark wells distinguishing genuine observed values, short-gap linear interpolations, unbridged gaps (`378` d in `Netherlands`), `Val_Conformal`, and `Test` partitions ([`step11b_five_well_groundwater_trends.png`](../results/graphs/step11/step11b_five_well_groundwater_trends.png)).*

![Data Composition and Anomaly Spread](../results/graphs/step11/step11b_data_composition_and_distributions.png)
*Figure 13.2: Observed vs. interpolated vs. missing share and zero-centered Calibration vs. Test head anomaly spread ([`step11b_data_composition_and_distributions.png`](../results/graphs/step11/step11b_data_composition_and_distributions.png)).*

---

## 14. Data Preprocessing

Implemented in [`src/data/preprocessing.py`](../src/data/preprocessing.py):
1. **Schema & Duplicate Resolution (`Sweden_1/heads_full.csv`):** Date column names harmonized (`Unnamed: 0` in `Netherlands` vs. `Date`). Two `Sweden_1` duplicates resolved canonically: `2016-11-01` exact duplicate (`241.51 m`, retained once, `duplicate_exact = True`) and `2017-06-13` conflicting duplicate (`241.58 m` & `241.32 m`, set to arithmetic mean `241.45 m`, both originals preserved, `duplicate_conflict = True`, sensitivity across `mean`/`first`/`last` verified).
2. **Short-Gap Interpolation Only:** Daily grid reindexing filled missing runs strictly if $\le 4$ days (daily wells) or $\le 7$ days (weekly wells); `Netherlands`'s `378`-day unbridged calendar gap (`411` total `NaN` days) and `USA`'s `22`-day gap (`170` total `NaN` days) were never interpolated.
3. **Non-Destructive Spike Flagging & Scaling:** `1.5 × IQR` consecutive first-difference thresholds computed strictly from calibration observations flagged `90–632` spikes per well (`potential_spike = True`) without removal. `CalibrationStandardScaler` (`ddof=0`) fit exclusively on calibration observed rows (and refined strictly to `Train_Fit` in Step 7B-1).

---

## 15. Experimental Design

Implemented in [`src/evaluation/experimental_design.py`](../src/evaluation/experimental_design.py):
- **Rolling Parameters:** `STEP = 30` days, `MAX_GAP = 30` days, `MIN_CTX = 365` contiguous daily-grid days ending cleanly at origin $o$ (`Date <= origin`). Candidate Test origins totaled `235` (`39` Netherlands + `49 × 4`); **13 early `Netherlands` origins** (`2016-09-23` through `2017-09-18`) were systematically excluded because post-379-day-gap contiguous context is only `1..361 < 365` days, yielding **`222` valid Test origins** (`26` Netherlands + `49 × 4`).
- **Pre-Test Conformal Schedule:** Final `2` years of `heads.csv` (`Val_Conformal`) generated **`123` scheduled origins (`122` active)** yielding **`494` matched observed calibration slots** (`121` at `7d`, `115` at `30d`, `106` at `90d`, `90` at `180d`, `62` at `365d`).
- **Exact-Lead Genuine Target Matching:** Models are evaluated strictly at target date `origin + H` (`H in {7, 30, 90, 180, 365}`) against genuine uninterpolated `observed == True` targets only (`±3`-day nearest match for weekly `Sweden_1`/`Sweden_2`; exact match for daily wells), yielding **`1,105` matched Test evaluations** (`245` each on Germany/Sweden_1/Sweden_2, `240` on USA due to `2` interior uninterpolated days, `130` on Netherlands).

---

## 16. Baseline Models

Implemented in [`src/models/baselines.py`](../src/models/baselines.py) using genuine causal observations:
1. **Persistence:** $\hat{y}(o + H) = y(o)$ (most recent genuine observation $\le o$). Captures immediate autocorrelation (`7d MAE = 0.1016 m`), fails catastrophically at half-cycle lag (`180d MAE = 0.8314 m`, `Mean_Well_KGE = -0.3611`).
2. **Seasonal Naive:** $\hat{y}(o + H) = y(t_{\text{prev}})$ using latest genuine observation $\le (o + H - 365)$. Overall `MAE = 0.3986 m`, `Mean_Well_KGE = 0.4937`; reduces identically to `Persistence` at `H = 365` on daily wells.
3. **Day-of-Year (`DOY`) Climatology:** $\hat{y}(o + H) = \bar{y}_{\text{DOY}\pm 7}$ fitted strictly on pre-conformal `Training` genuine observations. Strongest baseline overall (`MAE = 0.3617 m`, `RMSE = 0.5548 m`), ranking `#2` across `90–180` d, yet blind to non-stationary shifts (`Netherlands MASE = 1.8595`).

---

## 17. Foundation Models

All zero-shot TSFMs used identical Step 4 causal contexts (`<= 2,048` daily-grid days, preserving interior `5..30`-d `NaN` gaps) via [`src/evaluation/tsfm_evaluation.py`](../src/evaluation/tsfm_evaluation.py), scoring point median `Q50` and quantiles `Q10–Q90`:
1. **Google TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, `timesfm==2.0.2`):** Executed on CUDA in `.envs/timesfm` with `use_continuous_quantile_head=True`, `normalize_inputs=True`, `force_flip_invariance=True`, `infer_is_positive=True`, `fix_quantile_crossing=True`, `max_horizon=512`. Enabling the `30M` continuous quantile head eliminated Phase 1 discrete interval collapse (`76.92%` raw `80%` coverage).
2. **Amazon Chronos-2 (`amazon/chronos-2`, `chronos-forecasting==3.0.0`):** Executed on CUDA in `.envs/chronos` via `Chronos2Pipeline.predict_quantiles()` (`prediction_length=365`), ranking `#1` among zero-shot models (`MAE = 0.2804 m`, `RMSE = 0.4847 m`, `Mean_Well_KGE = 0.5475`, `15/25` baseline wins).
3. **Salesforce Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`):** Executed in isolated `.envs/moirai` (`numpy~=1.26.0`, `einops==0.7.*`) with `patch_size="auto"` and `num_samples=100` (`seed=42`), achieving `MAE = 0.3296 m`, `Mean_Well_KGE = 0.4856`, and competitive `30d RMSE = 0.3213 m`.

---

## 18. Fine-Tuning Methodology

Guided by Step 7A feasibility analysis ([`reports/step07a_finetuning_feasibility_report.md`](step07a_finetuning_feasibility_report.md)), `Train` (`< Val_Conformal_Start`) was further split chronologically into `Train_Fit` (weights & `Train_Fit`-only scalers) and `Train_Val` (`1` year for early stopping), keeping `Val_Conformal` and `Test` strictly untouched (`Interpolated_Points_In_Target = 0`):
- **Global LoRA TSFM (`src/models/chronos_finetune.py`):** Adapted `amazon/chronos-2` (`peft==0.22.0`, `bf16`, `batch_size=4`, `0` OOM, `400` steps, `lr=1e-5`, `r=8`, `alpha=16`, `dropout=0.05` across Q/K/V/O attention & `output_patch_embedding`) over `1,206,912` trainable weights (`1.0001%` of `120.68M` total) across all five wells in `155.8 s` (`1,886.6 MB` peak VRAM on RTX 2050, `best_val_loss = 5.2545`, `0.0` reload diff, `17/17 PASS`). `TimesFM 2.5 (2.0.2)` lacked `.fit()` support and `Moirai 1.1-R (2.0.0)` lacked practical in-notebook LoRA support; both remained strictly zero-shot baselines.
- **Pure-PyTorch Local DL Benchmarks (`src/models/deep_learning_models.py`):** Trained `QuantileLSTM` (`255,874` params, Best Ep `8` = `0.1650`), `QuantileNHiTS` (`942,190` params, Best Ep `3` = `0.1904`), and `QuantileTFT` (`160,137` params, Best Ep `1` = `0.1777`) on `2,619` `Train_Fit` / `258` `Train_Val` sliding windows (`context=365`, `pred=365`, `stride=7`) using `MaskedPinballLoss` (zero weight on non-observed rows) and `NonCrossingQuantileProjection` (`0.0` reload diff, `<= 351.7 MB` VRAM, `127.4 s` combined).

---

## 19. Evaluation Metrics

Point metrics ([`src/evaluation/point_metrics.py`](../src/evaluation/point_metrics.py)) and probabilistic metrics ([`src/calibration/calibrated_test_evaluation.py`](../src/calibration/calibrated_test_evaluation.py)) follow strict hydrological rigor:
- **MAE & RMSE (m):** Computed on exact-lead errors $e_i = \hat{y}_i - y_i$ in meters.
- **Training-Only MASE:** Scaled using strictly in-sample seasonal naive differences inside pre-validation `Training` observations (`MASE < 1.0` beats training seasonal naive).
- **Mean Well-Wise KGE (`Mean_Well_KGE`):** Average per-well Kling–Gupta Efficiency across the five aquifers, eliminating artificial `Pooled_KGE` (`~0.999`) correlation inflation from `11 m–375 m` datum differences.
- **Probabilistic Metrics:** Prediction Interval Coverage Probability (`PICP` at nominal `80%`, `60%`, `40%`), Mean Interval Width (`m`), Weighted Interval Score (`WIS` across median + `40%/60%/80%` central intervals; strictly proper, lower better), and `Quantile_Crossing_Rate`. Deterministic baselines are reported strictly `N/A` on all interval metrics.

---

## 20. Conformal Calibration

Implemented strictly on the `494` pre-test `Conformal_Calibration` targets ([`src/calibration/conformal_calibration.py`](../src/calibration/conformal_calibration.py)):
1. **Symmetric CQR Nonconformity Score (`Romano et al., 2019`):** $E_i^{(\alpha)} = \max(q_{\text{low}, i} - y_i,\; y_i - q_{\text{high}, i})$ evaluated at $\alpha \in \{0.20, 0.40, 0.60\}$ across paired `(Q10,Q90)`, `(Q20,Q80)`, `(Q30,Q70)`.
2. **Finite-Sample Conformal Quantile:** For group size $n$, $k = \lceil (n + 1)(1 - \alpha) \rceil$ selects adjustment $q_{\text{adj}} = E_{(k)}$.
3. **Pre-Test Strategy Selection:**
   - `Global` (`n=494`): rejected because error scales vary significantly across horizons (`KW p < 0.05` on `4/7` models).
   - `Well_Horizon` (`25` groups, `n=12–25`): rejected due to `7.69%` quantization steps at `n=12` (`H=365d`), margin `= 1`, high LOO $q_{\text{adj}}$ variance (`0.0377 m`), and `247` pre-monotonicity crossings.
   - **`Horizon_Wise` (Selected Primary, `5` groups, `n=62–121`):** Preserves horizon uncertainty scaling with strong finite-sample margin ($\ge 11$), low grain ($\le 1.59\%$), and stable LOO std (`0.0106 m`).
4. **Anchored Monotone Envelope:** Fixing `Q50_Cal = Q50_Raw` preserves point forecasts strictly invariant (`0.00e+00 m` diff), while outward cumulative `min`/`max` adjustments enforce `0` crossings across `7,735` calibrated Test predictions.

![Horizon-Wise CQR Strategy Adequacy](../results/graphs/step09b_strategy_comparison_and_adequacy.png)
*Figure 20.1: Pre-test Step 9B comparison justifying `Horizon_Wise` over `Global` non-exchangeability and `Well_Horizon` `n=12` tail instability ([`step09b_strategy_comparison_and_adequacy.png`](../results/graphs/step09b_strategy_comparison_and_adequacy.png)).*

---

## 21. Experimental Results

All `10` models evaluated on identical Test targets (`n = 1,105`, [`results/tables/step11/step11c_overall_10model_ranking.csv`](../results/tables/step11/step11c_overall_10model_ranking.csv) & [`step11g_h_probabilistic_calibration_summary.csv`](../results/tables/step11/step11g_h_probabilistic_calibration_summary.csv)):

| MAE Rank | Model | Family | MAE (m) | RMSE (m) | MASE | Mean Well KGE | Baseline Wins (/25) | WIS Raw -> Cal (m) | PICP 80% Raw -> Cal | Width 80% Raw -> Cal (m) | Status (`80%` Block CI95) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **Chronos-2 Global LoRA** | Fine-Tuned TSFM | **0.2664** | **0.4691** | **0.6768** | **0.5947** | **16** | `0.2031 -> 0.2028` | `72.31% -> 81.36%` | `0.675 -> 0.870` | `NEAR_NOMINAL` (**True**) |
| **2** | **Chronos-2 Zero-Shot** | Zero-Shot TSFM | `0.2804` | `0.4847` | `0.7182` | `0.5475` | `15` | `0.2116 -> 0.2117` | `73.85% -> 81.45%` | `0.765 -> 0.925` | `NEAR_NOMINAL` (**True**) |
| **3** | **TimesFM 2.5 (200M)** | Zero-Shot TSFM | `0.3188` | `0.5444` | `0.8196` | `0.4253` | `8` | `0.2343 -> 0.2341` | `76.92% -> 80.63%` | `0.951 -> 1.024` | `NEAR_NOMINAL` (**True**) |
| **4** | **Moirai 1.1-R Base** | Zero-Shot TSFM | `0.3296` | `0.5639` | `0.8407` | `0.4856` | `9` | `0.2493 -> 0.2487` | `74.21% -> 81.09%` | `0.925 -> 1.075` | `NEAR_NOMINAL` (**True**) |
| **5** | **QuantileLSTM** | Local DL | `0.3342` | `0.5281` | `0.9421` | `0.4220` | `7` | `0.2652 -> 0.2607` | `59.46% -> 76.47%` | `0.690 -> 1.142` | `NEAR_NOMINAL` (`False`) |
| **6** | **QuantileNHiTS** | Local DL | `0.3433` | `0.5271` | `0.9545` | `0.4496` | `6` | `0.2696 -> 0.2632` | `61.63% -> 70.59%` | `0.781 -> 0.953` | **`UNDERCOVERING` (`False`)** |
| **7** | **Day-of-Year Climatology** | Baseline | `0.3617` | `0.5548` | `1.0235` | `0.4848` | `—` | `N/A` | `N/A` | `N/A` | `N/A` |
| **8** | **QuantileTFT** | Local DL | `0.3720` | `0.5713` | `1.0520` | `0.3784` | `8` | `0.2867 -> 0.2830` | `63.53% -> 76.29%` | `0.865 -> 1.072` | `NEAR_NOMINAL` (`False`) |
| **9** | **Seasonal Naive** | Baseline | `0.3986` | `0.6684` | `0.9533` | `0.4937` | `—` | `N/A` | `N/A` | `N/A` | `N/A` |
| **10** | **Persistence** | Baseline | `0.4519` | `0.7522` | `1.0741` | `0.3221` | `—` | `N/A` | `N/A` | `N/A` | `N/A` |

![Overall 10-Model Point Accuracy](../results/graphs/step11/step11c_overall_10model_accuracy.png)
*Figure 21.1: Overall `10`-model accuracy comparison on `MAE`, `RMSE`, `MASE`, and `Mean_Well_KGE` (`n = 1,105`) ([`step11c_overall_10model_accuracy.png`](../results/graphs/step11/step11c_overall_10model_accuracy.png)).*

![Calibration Coverage Across 80%, 60% & 40%](../results/graphs/step11/step11g_calibration_coverage_all_levels.png)
*Figure 21.2: Raw vs. calibrated `PICP` across `80%`, `60%`, and `40%` nominal levels showing TSFM recovery vs. persistent `QuantileNHiTS` shortfall ([`step11g_calibration_coverage_all_levels.png`](../results/graphs/step11/step11g_calibration_coverage_all_levels.png)).*

![WIS and Interval Width](../results/graphs/step11/step11h_wis_and_interval_width.png)
*Figure 21.3: Weighted Interval Score improvement (`6/7` models) and `80%` interval sharpness trade-off ([`step11h_wis_and_interval_width.png`](../results/graphs/step11/step11h_wis_and_interval_width.png)).*

![Representative Test Intervals](../results/graphs/step11/step11f_raw_vs_calibrated_intervals_examples.png)
*Figure 21.4: Independent Test interval examples (`USA`, `Sweden_1`, `Netherlands`) illustrating frozen `Horizon_Wise` widening, `Q50` invariance, and authentic non-stationary failure modes ([`step11f_raw_vs_calibrated_intervals_examples.png`](../results/graphs/step11/step11f_raw_vs_calibrated_intervals_examples.png)).*

---

## 22. Horizon-Wise Analysis

From [`results/tables/step11/step11d_horizon_wise_comparison.csv`](../results/tables/step11/step11d_horizon_wise_comparison.csv):
- **7 Days (`n = 220`):** `Chronos-2 Global LoRA` (`0.0707 m`), `TimesFM 2.5` (`0.0722 m`), and `Chronos-2 Zero-Shot` (`0.0723 m`) achieve nearly threefold lower `MAE` than local DL (`0.1952–0.3697 m`) and beat `Persistence` (`0.1016 m`).
- **30 Days (`n = 220`):** `Chronos-2 Global LoRA` leads `MAE` (`0.1884 m`), `Moirai 1.1-R` leads `RMSE` (`0.3213 m`), and all TSFMs outperform local DL (`0.2758–0.3678 m`).
- **90 & 180 Days (`n = 221, 222`):** `Persistence` fails at seasonal opposition (`0.6495 m` / `0.8314 m`), `Day-of-Year Climatology` becomes second best overall (`0.3574 m` / `0.3641 m`), and **`Chronos-2 Global LoRA`** is the **only** learned model staying ahead of Climatology (`0.3409 m` / `0.3636 m`).
- **365 Days (`n = 222`):** Annual cycle re-emerges (`Chronos-2 LoRA = 0.3660 m`, `QuantileTFT = 0.3681 m`, `DOY Climatology = 0.3743 m`), while severe pre-test annual residuals widen calibrated `365d` intervals (`QuantileLSTM` `95.05%` `PICP_80` at `2.208 m` width; `Chronos-2 LoRA` `86.94%`).

![Horizon-Wise MAE and RMSE Degradation](../results/graphs/step11/step11d_horizon_mae_rmse_degradation.png)
*Figure 22.1: Exact-lead `MAE` and `RMSE` progression from `7` to `365` days across all `10` models ([`step11d_horizon_mae_rmse_degradation.png`](../results/graphs/step11/step11d_horizon_mae_rmse_degradation.png)).*

---

## 23. Well-Wise Analysis

From [`results/tables/step11/step11e_best_model_per_well.csv`](../results/tables/step11/step11e_best_model_per_well.csv):

| Well (Cadence, `n`) | Best `MAE` Model (`m`) | Best `RMSE` Model (`m`) | Best `KGE` Model | Key Hydrogeological Observation |
| :--- | :--- | :--- | :--- | :--- |
| **Netherlands** (`Daily`, `130`) | `Chronos-2 Global LoRA` (`0.1284`) | `Chronos-2 Global LoRA` (`0.1980`) | `Chronos-2 Global LoRA` (`0.5402`) | Post-gap Test shift pushes `MASE > 1.40` across every model |
| **USA** (`Daily`, `240`) | `QuantileLSTM` (`0.4250`) | `DOY Climatology` (`0.6009`) | `Chronos-2 Global LoRA` (`0.7226`) | Stationary high seasonal amplitude (`2.27 m`) supports local DL/Climatology |
| **Sweden_1** (`Weekly`, `245`) | `Chronos-2 Global LoRA` (`0.1347`) | `Chronos-2 Global LoRA` (`0.1869`) | `DOY Climatology` (`0.7109`) | Local DL degrades sharply (`MAE 0.310–0.381 m`, `PICP_80 49.0–52.7%`) |
| **Sweden_2** (`Weekly`, `245`) | `Chronos-2 Global LoRA` (`0.3740`) | `Chronos-2 Global LoRA` (`0.6042`) | `Chronos-2 Global LoRA` (`0.7740`) | Large amplitude + weekly sampling strongly favors `Chronos-2` |
| **Germany** (`Daily`, `245`) | `QuantileLSTM` (`0.1377`) | `QuantileLSTM` (`0.2025`) | `QuantileLSTM` (`0.5362`) | Calm Malm karst well rewards site-fitted daily DL; pooled CQR overcovers (`80–96%`) |

![Well-Wise MAE and KGE Matrix](../results/graphs/step11/step11e_well_wise_accuracy_and_kge.png)
*Figure 23.1: Aquifer-wise `MAE` and `KGE` heatmap showing daily vs. weekly model family interactions ([`step11e_well_wise_accuracy_and_kge.png`](../results/graphs/step11/step11e_well_wise_accuracy_and_kge.png)).*

---

## 24. Statistical Uncertainty Analysis

Implemented in Step 9D ([`step11i_block_bootstrap_uncertainty.csv`](../results/tables/step11/step11i_block_bootstrap_uncertainty.csv)): because `30`-day rolling origins issue `365`-day overlapping forecasts, standard i.i.d. binomial variance understates coverage uncertainty. Stratified circular origin-block bootstrapping (`B = 2,000`, block length `L = 3`) yielded:
- **Design Effect Inflation:** `Cluster_Design_Effect` spans `1.29` (`TimesFM 2.5`, $N_{\text{eff}} = 856.7$) to `2.22` (`QuantileTFT`, $N_{\text{eff}} = 497.9$), with `Chronos-2 Global LoRA` at `1.58` ($N_{\text{eff}} = 697.5$).
- **Nominal `80%` Verification:** All four TSFMs enclose `80.0%` inside their `95%` block CIs (`Chronos-2 LoRA [78.58%, 84.27%]`, `Chronos-2 ZS [78.47%, 84.42%]`, `Moirai 1.1-R [78.21%, 84.10%]`, `TimesFM 2.5 [77.96%, 83.20%]`), whereas all three local DL models lie strictly below `80%` (`QuantileNHiTS [67.03%, 74.11%]`, `QuantileLSTM [73.24%, 79.66%]`, `QuantileTFT [72.61%, 79.89%]`).
- **Paired Block WIS Test:** `Chronos-2 Global LoRA` (`0.2028 m`) beats every other probabilistic comparator strictly (`p = 0.0000`, e.g., vs. `Chronos-2 Zero-Shot` $+0.0088\text{ m}$, `95% CI [+0.0050, +0.0123] m`).

![Origin-Block Bootstrap Uncertainty](../results/graphs/step11/step11i_block_bootstrap_uncertainty.png)
*Figure 24.1: `L=3, B=2,000` origin-block bootstrap `95%` CIs for `PICP_80`, paired `WIS` vs. LoRA, and effective Test sample sizes ([`step11i_block_bootstrap_uncertainty.png`](../results/graphs/step11/step11i_block_bootstrap_uncertainty.png)).*

---

## 25. Discussion

Three central scientific mechanisms synthesize our findings:
1. **Patched Multi-Scale Priors vs. Small-Sample Sequence Overfitting:** Local deep networks trained on `~2,619` univariate windows began overfitting `Train_Val` very early (`Epoch 1` TFT, `Epoch 3` N-HiTS, `Epoch 8` LSTM), degrading on weekly `Sweden_1` (`MAE > 0.30 m`). Pretrained foundation models transfer temporal motifs effectively zero-shot, while `1%` LoRA adaptation adapts `Chronos-2` gently to groundwater recessions without overfitting.
2. **Continuous vs. Discrete Interval Formulations:** Fixing `TimesFM 2.5`'s continuous quantile head (`76.92%` raw) resolved Phase 1 collapse, proving raw undercoverage across all TSFMs (`72.3%–76.9%`) stems from slight overconfidence rather than structural collapse—making additive pre-test CQR highly effective (`80.6%–81.5%`, improved `WIS`).
3. **Marginal vs. Conditional Conformal Validity:** `Horizon_Wise` CQR achieves marginal finite-sample validity across the five-well pool but applies uniform horizon shifts across both `Germany` (`0.31 m` std -> overcovers) and `USA`/`Sweden_2` (`0.99 m` / `0.89 m` std), leaving `10/35` individual well cells undercovering.

---

## 26. Research Contributions

1. Constructed an open, `12`-step leakage-free hydrological TSFM benchmark protecting the `379`-day `Netherlands` gap, resolving `Sweden_1` duplicates cleanly, enforcing training-only `MASE`, and verifying `±3`-day weekly matching (`222` origins / `1,105` genuine targets).
2. Established empirically across all `10` configurations that `1%` Global LoRA fine-tuning of `amazon/chronos-2` yields statistically significant improvements over zero-shot TSFMs (`p = 0.0000` WIS), cuts `MAE` by `20.3%` vs. local PyTorch DL, and beats classical baselines in `16/25` well-horizon pairs.
3. Validated strictly pre-test `Horizon_Wise` CQR with anchored monotone quantiles (`0.00e+00 m` point shift, `0` crossings) and quantified rolling-origin dependence (`1.29x–2.22x` Design Effect) via origin-block bootstrapping.

---

## 27. Limitations

1. **Marginal vs. Conditional Per-Well Coverage:** `10/35` `(Model, Well)` cells undercover post-calibration, notably local DL on weekly `Sweden_1` (`48.98%–52.65%`) and `QuantileNHiTS` overall (`70.59%`).
2. **Small `Well × Horizon` Calibration Samples:** Two pre-test years provide `n = 12–13` calibration targets per well at `H = 365d`, precluding noisy per-well-horizon CQR stratification.
3. **Univariate Conditioning:** Models omit exogenous meteorological drivers (`E-OBS` / `NOAA` precipitation and ET) to enforce fair zero-shot parity across univariate TSFM APIs.
4. **Co-Occurring Cadence & Geology:** Weekly cadence (`Sweden_1`, `Sweden_2`) co-occurs geographically with Nordic fractured/glacial aquifers, preventing causal separation of frequency effects.
5. **Non-Stationary Regime Shifts:** Multi-year drawdown shifts in `Netherlands` (`MASE > 1.4`) and severe `Val_Conformal` `365d` residuals cause local miscalibration and annual overcoverage (`95.05%` `QuantileLSTM` at `365d`).

---

## 28. Future Scope

1. **Spread-Normalized & Hierarchical CQR:** Scale conformal scores by raw predictive width ($\hat{q}_{90}-\hat{q}_{10}$) or pool residuals via empirical-Bayes shrinkage across `Well × Horizon` strata.
2. **Online Adaptive Conformal Inference (`ACI`):** Update $q_{\text{adj}}$ sequentially across incoming groundwater observations to adapt to multi-year droughts (`Netherlands`).
3. **Multivariate Exogenous Forecasting:** Integrate documented precipitation, temperature, and evapotranspiration (`E-OBS v25.0e`, `NOAA/USGS`) into Chronos-2 covariate channels and TFT encoders.
4. **Regional Hydrological Deployment:** Evaluate cross-basin transferability on Indian crystalline/alluvial monitoring networks relevant to SMVITM water management.

---

## 29. Conclusion

Across `1,105` verified Test groundwater observations spanning daily and weekly wells from `7` to `365` days ahead, **Time Series Foundation Models—led decisively by `Chronos-2 Global LoRA` (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`, `WIS_Cal = 0.2028 m`)—outperform statistical baselines and locally trained PyTorch deep learning models.** Uncalibrated prediction intervals systematically under-cover (`59.46%–76.92%` at `80%`), whereas pairing TSFMs with pre-test **`Horizon_Wise` Conformalized Quantile Regression** aligns all four foundation models cleanly inside nominal `80%` origin-block `95%` confidence intervals (`80.63%–81.45%`) with zero point-accuracy degradation, while honestly highlighting the conditional limitations of marginal split conformalization on biased local neural models (`QuantileNHiTS`) and non-stationary aquifers.

---

## 30. References

*(All bibliographic metadata verified against [`reports/Final_References.csv`](Final_References.csv). Primary paper DOIs/pages not present in uploaded files are explicitly flagged `MANUAL_BIB_VERIFICATION_REQUIRED` rather than invented.)*

1. **Collenteur, R. A., Haaf, E., Liesch, T., Wunsch, A., & Bakker, M. (2024).** *The Groundwater Modeling Challenge*. *Hydrology and Earth System Sciences (HESS)*, 28, 5193 (`https://hess.copernicus.org/articles/28/5193/2024/`); EGU 2022 (`https://doi.org/10.5194/egusphere-egu22-12580`); repository `https://github.com/gwmodeling/challenge`. **[VERIFIED]**
2. **Romano, Y., Patterson, E., & Candès, E. J. (2019).** *Conformalized Quantile Regression* (`CQR`, symmetric nonconformity formulation implemented in `src/calibration/conformal_calibration.py`). **[CITED_IN_REPO — MANUAL_BIB_VERIFICATION_REQUIRED for exact NeurIPS pages/URL]**
3. **Google Research.** *TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, `timesfm[torch]==2.0.2`)* (`https://huggingface.co/google/timesfm-2.5-200m-pytorch`). **[CHECKPOINT_VERIFIED — Primary paper Phase 1 `[1]` MANUAL_BIB_VERIFICATION_REQUIRED]**
4. **Amazon Science.** *Chronos-2 (`amazon/chronos-2`, `chronos-forecasting==3.0.0`)* (`https://huggingface.co/amazon/chronos-2`). **[CHECKPOINT_VERIFIED — Primary paper Phase 1 `[2]` MANUAL_BIB_VERIFICATION_REQUIRED]**
5. **Salesforce AI Research.** *Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`)* (`https://huggingface.co/Salesforce/moirai-1.1-R-base`). **[CHECKPOINT_VERIFIED — Primary paper Phase 1 `[3]` MANUAL_BIB_VERIFICATION_REQUIRED]**
6. **Hydrological Meteorological Providers (`gwmodeling/challenge` well READMEs):** `E-OBS v25.0e` / `ECAD` (`https://www.ecad.eu`), `DINOloket` (`https://www.dinoloket.nl/`), `SGU` (`https://www.sgu.se`), `NOAA` & `USGS` (`data/raw/challenge/data/*/README.md`). **[VERIFIED]**
7. **Evaluation & Neural Benchmark Baselines (`[4, 5]` in Phase 1):** Pure-PyTorch `QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`, Hugging Face `peft==0.22.0` (`LoRA`), `KGE`, `MASE`, `WIS`, and monotone quantile rearrangement implemented in `src/`. **[IMPLEMENTATION_VERIFIED — External methodology papers `[4, 5]` MANUAL_BIB_VERIFICATION_REQUIRED]**

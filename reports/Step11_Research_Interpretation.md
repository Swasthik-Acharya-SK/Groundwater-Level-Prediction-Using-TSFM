# STEP 11 — FINAL RESEARCH INTERPRETATION & VISUALIZATION SYNTHESIS

**Project Title:** Groundwater Level Prediction Using Time Series Foundation Models: Accuracy and Prediction-Interval Calibration for Daily Forecasts at Lead Times from One Week to One Year  
**Academic Context:** BCS586 Mini Project — Department of Computer Science and Engineering, SMVITM, Bantakal  
**Module & Notebook:** [`src/evaluation/final_research_visualization.py`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/src/evaluation/final_research_visualization.py) | [`notebooks/11_Final_Research_Analysis_and_Visualization.ipynb`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/notebooks/11_Final_Research_Analysis_and_Visualization.ipynb)  
**Verified Execution Basis:** Strictly read-only synthesis over validated Steps 0–10 outputs (`Final_Artifact_Inventory.csv`, `Final_Results_Summary.csv`, Step 2 processed daily grids, Step 4 evaluation windows, Step 8 unified metrics, Step 9C calibrated Test predictions, and Step 9D block bootstrap uncertainties).

---

## 1. Upstream Artifact Discovery Summary (Phase 11A)

[`step11a_upstream_artifact_discovery.csv`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/tables/step11/step11a_upstream_artifact_discovery.csv) confirms all `23` authoritative upstream project files across Steps 1–10 exist cleanly (`Exists = True`) with verified SHA-256 digests unchanged before and after Step 11 execution (`7/7` immutable upstream anchors preserved).

---

## 2. Structured Interpretation of All Nine Step 11 Research Figures (Phases 11B–11I)

### Figure 11B.1 — [`step11b_five_well_groundwater_trends.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11b_five_well_groundwater_trends.png)
- **Purpose:** Visualize multi-decade daily-grid hydraulic head series (m) for all five benchmark wells (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`), distinguishing genuine observed points from short-gap interpolated points and unbridged missing gaps across `Train`, `Val_Conformal`, and `Test`.
- **Research relevance:** Proves visually that interpolation (`<= 4` d daily / `<= 7` d weekly) never bridged `Netherlands`'s `379`-day calibration-to-test gap (`378` unbridged missing calendar days) or `USA`'s `22`-day boundary gap, and verifies clean chronological partition isolation.
- **Implementation:** Plotted genuine `observed == True` measurements, `interpolated == True` markers, and shaded partition bands directly from `data/processed/*_full_processed.csv` and `step04_evaluation_windows.csv`.
- **Expected output:** Five vertically aligned hydrographs showing realistic multi-year groundwater variability, distinct amplitudes, and explicit missing/calibration/test zones.
- **Observations:** Elevation spans `~11 m` (`Netherlands`) to `~375 m` (`Germany`). Weekly wells (`Sweden_1`, `Sweden_2`) show `1,044` genuine observations expanded onto `7,302` daily-grid rows (`6,258` weekly-interpolated steps), whereas `Germany` has `7,185/7,185` genuine daily points.
- **Research interpretation:** Cross-well level heterogeneity proves pooled cross-well correlation (`Pooled_KGE ~ 0.999`) is a scale artifact, requiring `Mean_Well_KGE` (`step11b_groundwater_data_summary.csv`).

### Figure 11B.2 — [`step11b_data_composition_and_distributions.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11b_data_composition_and_distributions.png)
- **Purpose:** Quantify per-well observed vs. interpolated vs. missing data shares alongside Calibration vs. Test anomaly spread (centered at each well's calibration mean).
- **Research relevance:** Explains why `MASE` and conformal calibration behave differently across wells experiencing non-stationary hydrological shifts between calibration and Test.
- **Implementation:** Computed shares strictly from `observed`, `interpolated`, and `missing` boolean flags and built comparative boxplots strictly from genuine observations split by `Val_Conformal_End`.
- **Expected output:** Left stacked percentage bars and right zero-centered anomaly spread boxplots.
- **Observations:** `Netherlands` has `5.38%` (`411` days) unbridged missing days and visibly lower Test drawdown anomalies relative to its quiet calibration variance (`Cal_Obs_Std = 0.110 m` vs `Full Obs_Std = 0.143 m`); `Sweden_1` shows an upward median shift during Test, whereas `USA` and `Germany` maintain stable seasonal envelopes.
- **Research interpretation:** Non-stationarity between calibration and Test directly accounts for elevated `Netherlands` `MASE (> 1.4)` and asymmetric `Sweden_1` uncertainty demands.

### Figure 11C.1 — [`step11c_overall_10model_accuracy.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11c_overall_10model_accuracy.png)
- **Purpose:** Provide a unified `2x2` overall comparison across all `10` configurations (`n = 1,105` Test targets) on `MAE (m)`, `RMSE (m)`, training-only `MASE`, and `Mean_Well_KGE`.
- **Research relevance:** Establishes whether foundation models—zero-shot or LoRA fine-tuned—outperform local deep learning and hydrological baselines on identical ground-truth targets.
- **Implementation:** Sorted horizontal bar plots from `step11c_overall_10model_ranking.csv` color-coded by model family.
- **Expected output:** Consistent model ordering across error metrics and clear visual identification of models beating `MASE = 1.0`.
- **Observations:** **Chronos-2 Global LoRA** achieves rank `#1` across every metric (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`). All four TSFMs rank `#1–#4` on `MAE` and `MASE`, beating `QuantileLSTM` (`0.3342 m`), `QuantileNHiTS` (`0.3433 m`), `Day-of-Year Climatology` (`0.3617 m`), `QuantileTFT` (`0.3720 m`), `Seasonal Naive` (`0.3986 m`), and `Persistence` (`0.4519 m`).
- **Research interpretation:** Pretrained multi-scale representations generalize across disparate aquifers with far higher sample efficiency than local neural training over `~2,619` univariate windows.

### Figure 11D.1 — [`step11d_horizon_mae_rmse_degradation.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11d_horizon_mae_rmse_degradation.png)
- **Purpose:** Trace how point forecasting accuracy (`MAE` and `RMSE`) evolves across exact lead times `[7, 30, 90, 180, 365]` days for all `10` models.
- **Research relevance:** Evaluates whether foundation models preserve medium- and seasonal-range skill when simple persistence fails at anti-phase lags (`90–180` days).
- **Implementation:** Multi-series line curves built from `step11d_horizon_wise_comparison.csv`.
- **Expected output:** Error growth curves revealing regime crossovers between short-memory, seasonal-climatology, and TSFM predictors.
- **Observations:** At `7d`, TSFMs achieve `0.0707–0.0843 m` `MAE` vs `0.1016 m` (`Persistence`) and `0.1952–0.3697 m` (local DL). At `90d` and `180d`, `Persistence` deteriorates to `0.6495 m` / `0.8314 m`, while `Day-of-Year Climatology` rises to second best (`0.3574 m` / `0.3641 m`). Only **Chronos-2 Global LoRA** beats `DOY Climatology` at every single horizon (`0.3409 m` at `90d`, `0.3636 m` at `180d`, `0.3660 m` at `365d`).
- **Research interpretation:** Groundwater forecasting divides into an autocorrelation regime (`7–30d`, dominated by TSFMs), a seasonal-phase transition (`90–180d`, where weak learners fail behind Climatology), and an annual cycle return (`365d`).

### Figure 11E.1 — [`step11e_well_wise_accuracy_and_kge.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11e_well_wise_accuracy_and_kge.png)
- **Purpose:** Compare well-level `MAE (m)` and `KGE` across all `50` `Model x Well` pairs (`Germany`, `Netherlands`, `Sweden_1`, `Sweden_2`, `USA`).
- **Research relevance:** Prevents aggregate averages from hiding site-specific reversals between daily and weekly or high-amplitude vs. low-variance aquifers.
- **Implementation:** Annotated matrix heatmaps derived from `step11e_well_wise_comparison.csv` and `step11e_best_model_per_well.csv`.
- **Expected output:** Immediate identification of best `MAE` and `KGE` winners per aquifer.
- **Observations:**
  - `Netherlands`: **Chronos-2 Global LoRA** sweeps `MAE` (`0.1284 m`), `RMSE` (`0.1980 m`), and `KGE` (`0.5402`).
  - `Sweden_1`: **Chronos-2 Global LoRA** leads `MAE` (`0.1347 m`) and `RMSE` (`0.1869 m`); `DOY Climatology` tops `KGE` (`0.7109`); local DL collapses (`MAE = 0.3096–0.3814 m`).
  - `Sweden_2`: **Chronos-2 Global LoRA** sweeps `MAE` (`0.3740 m`), `RMSE` (`0.6042 m`), and `KGE` (`0.7740`).
  - `Germany`: **QuantileLSTM** wins `MAE` (`0.1377 m`), `RMSE` (`0.2025 m`), and `KGE` (`0.5362`).
  - `USA`: **QuantileLSTM** leads `MAE` (`0.4250 m`), `DOY Climatology` leads `RMSE` (`0.6009 m`), and **Chronos-2 Global LoRA** tops `KGE` (`0.7226`).
- **Research interpretation:** Local neural networks match or beat TSFMs on stationary daily aquifers (`Germany`, `USA` `MAE`), whereas Foundation Models—especially `Chronos-2`—dominate weekly series (`Sweden_1`, `Sweden_2`) and drought-shifted `Netherlands`. Because weekly sampling co-occurs with Nordic/granitic wells, cadence sensitivity is observed as an empirical association rather than a controlled causal intervention.

### Figure 11F.1 — [`step11f_raw_vs_calibrated_intervals_examples.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11f_raw_vs_calibrated_intervals_examples.png)
- **Purpose:** Illustrate raw uncalibrated `80%` bands (`Q10_Raw–Q90_Raw`) vs. frozen `Horizon_Wise` CQR bands (`Q10_Cal–Q90_Cal`), invariant point forecasts (`Q50`), and actual genuine Test observations across representative origins (`step11f_representative_interval_samples.csv`).
- **Research relevance:** Demonstrates visually how CQR modifies interval spread across horizons without touching point medians (`Q50_Cal == Q50_Raw`), while highlighting both successful recovery and negative failure cases.
- **Implementation:** Plotted strictly independent `Test` rows (`origin > Val_Conformal_End`) from `step09c_calibrated_test_predictions.csv`.
- **Expected output:** Four multi-horizon Test fan panels covering `USA`, `Sweden_1`, and `Netherlands`.
- **Observations:** On `Sweden_1` (`2017-04-25`), `Chronos-2 Global LoRA` widens appropriately at `180d` and `365d`, raising origin hits from `2/5` to `3/5`; `QuantileNHiTS` on the exact same origin underpredicts head systematically (`1/5 -> 1/5`). On `Netherlands` (`2018-05-16`), `TimesFM 2.5` demonstrates a real negative drought-shift miss (`0/5 -> 0/5`) and illustrates slightly narrower calibrated `365d` bounds when pre-test `q_adj_80` is mildly negative (`-0.034 m`).
- **Research interpretation:** CQR calibrates uncertainty reliably when residual distributions across Test match calibration scales, whereas persistent bias (`QuantileNHiTS` on `Sweden_1`) or severe non-stationarity (`Netherlands` drought) defeats symmetric additive widening.

### Figure 11G.1 — [`step11g_calibration_coverage_all_levels.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11g_calibration_coverage_all_levels.png)
- **Purpose:** Compare raw vs. calibrated empirical coverage (`PICP`) across all `7` probabilistic models simultaneously at `80%`, `60%`, and `40%` nominal targets.
- **Research relevance:** Tests calibration consistency across central (`40%`, `60%`) and tail (`80%`) quantile pairs rather than relying on a single interval width.
- **Implementation:** Three-panel grouped bar comparison generated from `step11g_h_probabilistic_calibration_summary.csv` (3 deterministic baselines kept `N/A`).
- **Expected output:** Clear recovery toward dashed nominal lines for TSFMs alongside persistent shortfall on `QuantileNHiTS`.
- **Observations:** Raw intervals undercovered universally at `80%` (`59.46%` to `76.92%`). Post-CQR, all four TSFMs reach near-nominal alignment across all levels (`80.63%–81.45%` at `80%`, `63.08%–64.89%` at `60%`, `42.08%–46.70%` at `40%`). `QuantileLSTM` (`76.47%`) and `QuantileTFT` (`76.29%`) improve substantially (`+17.01 pp` / `+12.76 pp`), whereas **`QuantileNHiTS` remains `UNDERCOVERING` (`70.59%` at `80%`, `49.32%` at `60%`, `32.40%` at `40%`)**.
- **Research interpretation:** Models continue to undercover after marginal `Horizon_Wise` calibration when (1) `Train_Val` vs `Test` non-stationarity causes larger Test errors than calibration errors (e.g., `QuantileNHiTS` point bias on `Sweden_1` and `Netherlands`), and (2) fixed additive horizon adjustments pool across wells of differing variance without normalizing by local forecast spread.

### Figure 11H.1 — [`step11h_wis_and_interval_width.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11h_wis_and_interval_width.png)
- **Purpose:** Evaluate the sharpness–calibration trade-off via Weighted Interval Score (`WIS`) and `80%` Mean Interval Width (`m`) before and after CQR.
- **Research relevance:** Verifies that coverage gains are not achieved trivially through bloated intervals at the cost of proper scoring accuracy.
- **Implementation:** Side-by-side raw vs. calibrated grouped bars for all `7` probabilistic models.
- **Expected output:** Simultaneous `WIS` reduction or parity alongside controlled width expansion.
- **Observations:** `WIS` improves in `6/7` probabilistic models (`Chronos-2 LoRA` best overall `0.2031 -> 0.2028 m`; `Chronos-2 Zero-Shot` nearly flat `0.2116 -> 0.2117 m`). **Chronos-2 Global LoRA** achieves the narrowest calibrated `80%` interval (`0.8699 m`) among properly calibrated models (`81.36%` coverage), whereas `QuantileLSTM` requires the widest band (`1.1416 m`, `76.47%`) and `QuantileNHiTS` fails despite widening (`0.7812 -> 0.9530 m`).
- **Research interpretation:** Tight, well-centered predictive densities allow **Chronos-2 Global LoRA** to achieve nominal coverage with minimal width penalty (`+0.195 m`) and superior proper scoring skill.

### Figure 11I.1 — [`step11i_block_bootstrap_uncertainty.png`](file:///C:/Users/Swasthik%20Acharya/.gemini/antigravity/scratch/Groundwater_TSFM_Project/results/graphs/step11/step11i_block_bootstrap_uncertainty.png)
- **Purpose:** Visualize Step 9D stratified origin-block bootstrap results (`B = 2,000`, `L = 3` origins per block) without rerunning bootstrap sampling.
- **Research relevance:** Accounts honestly for autocorrelation among overlapping `30`-day rolling origins issuing `365`-day forecasts.
- **Implementation:** Plotted `step11i_block_bootstrap_uncertainty.csv` directly (`step09d_coverage_uncertainty_analysis.csv`).
- **Expected output:** Three panels showing `PICP_80` block CIs vs. `80%`, paired `WIS` superiority of LoRA, and effective sample size shrinkage.
- **Observations:** Cluster Design Effect (`1.29x` to `2.22x`) shrinks effective `N` from `1,105` down to `497.9–856.7`. All four TSFMs include `80.0%` cleanly inside their `95%` block CIs (`[77.96%, 84.42%]`), all three local DL models lie strictly below `80.0%` (`[67.03%, 79.89%]`), and paired block bootstrap confirms `Chronos-2 Global LoRA` outperforms every comparator on `WIS_Cal` ($p = 0.0000$, zero excluded from every `95%` difference CI).
- **Research interpretation:** Rolling-origin dependency substantially widens confidence intervals relative to naive binomial assumptions, reinforcing why only the four foundation models satisfy statistically robust `80%` calibration coverage.

---

## 3. Comprehensive Final Synthesis (Phase 11J)

- **Main Research Findings:** Pretrained TSFMs substantially outperform both statistical baselines and locally trained pure-PyTorch quantile models (`QuantileLSTM`, `QuantileNHiTS`, `QuantileTFT`) on daily-grid groundwater forecasting across `7–365` days.
- **Best-Performing Model:** **Chronos-2 Global LoRA** (`1.00%` trainable parameters on `amazon/chronos-2`) leads overall on `MAE` (`0.2664 m`), `RMSE` (`0.4691 m`), `MASE` (`0.6768`), `Mean_Well_KGE` (`0.5947`), baseline wins (`16/25`), calibrated `WIS` (`0.2028 m`), and sharpness (`0.8699 m` width at `81.36%` `PICP_80`).
- **Calibration Findings:** Raw uncalibrated TSFM and DL intervals both undercovered at `80%` (`59.46%–76.92%`). Applying strictly pre-test `Horizon_Wise` CQR yielded `0.00e+00 m` point-forecast shift, `0` quantile crossings, lower `WIS` in `6/7` models, and `80%` nominal coverage inside `95%` origin-block CIs for all `4` TSFMs (`80.63%–81.45%`), while `QuantileNHiTS` remained significantly `UNDERCOVERING` (`70.59%`).
- **Well-Specific Observations:** Local neural architectures (`QuantileLSTM`) remain competitive on low-variance or stationary daily wells (`Germany` `MAE = 0.1377 m`, `USA` `MAE = 0.4250 m`), whereas **Chronos-2** excels on weekly fractured/till Swedish wells (`Sweden_1`, `Sweden_2`) and regime-shifted `Netherlands`.
- **Important Limitations:** Marginal split CQR does not guarantee conditional per-well coverage (`10/35` well cells undercover post-calibration, notably local DL `48.98%–52.65%` on `Sweden_1`); small `n = 12–13` `Well x Horizon` cells at `365d` restrict localized group calibration; and forecasts use univariate head histories without exogenous `E-OBS` or `NOAA` precipitation/ET inputs.
- **Research Contributions:** Delivered a leakage-safe 11-stage experimental pipeline, empirical demonstration of `1%` Global LoRA superiority over zero-shot and local DL benchmarks, and origin-block bootstrap quantification exposing `1.29x–2.22x` effective sample-size inflation.
- **Future Research Directions:** Scale-normalized / hierarchical empirical-Bayes CQR for per-aquifer conditional reliability, online adaptive conformal thresholds (`ACI`) for drought shifts, and exogenous meteorological covariate conditioning.
- **Final Summary:** **Chronos-2 Global LoRA paired with Horizon-Wise Conformalized Quantile Regression** offers the highest overall predictive accuracy (`MAE = 0.2664 m`) and statistically validated `80%` interval calibration (`81.36%`) across `7`-to-`365`-day groundwater forecasting horizons.

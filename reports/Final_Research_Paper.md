# Forecasting Daily and Seasonal Groundwater Heads Across Heterogeneous Aquifers: Accuracy and Conformal Interval Calibration of Time Series Foundation Models

**Team (Group No. 41):** Shravan Shetty (`4MW24CS141`), Shreyas Bhat (`4MW24CS154`), Swasthik Acharya (`4MW24CS172`), Vishnu Prasad (`4MW24CS182`)  
**Faculty Advisor:** Dr. Surajit Deb Barma, Assistant Professor  
**Affiliation:** Department of Computer Science and Engineering, Shri Madhwa Vadiraja Institute of Technology and Management (SMVITM), Bantakal *(Course Mini-Project Draft — Not Yet Submitted for Peer Review)*

---

## Abstract

We evaluate zero-shot and parameter-efficient fine-tuned **Time Series Foundation Models (TSFMs)** alongside classical hydrological baselines and locally trained deep quantile networks for predicting groundwater hydraulic heads at lead times of `7`, `30`, `90`, `180`, and `365` days. Across five hydrogeologically diverse wells from `gwmodeling/challenge` (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`), a leakage-free rolling-origin schedule (`222` valid Test origins; `1,105` genuine uninterpolated target evaluations; $\pm 3$-day matching for weekly series) benchmarks `10` configurations. **Chronos-2 Global LoRA** (`1.00%` trainable parameters over `amazon/chronos-2`) achieves the best overall accuracy (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`), beating strict zero-shot `Chronos-2` (`MAE = 0.2804 m`), `TimesFM 2.5 (200M)` (`0.3188 m`), `Moirai 1.1-R Base` (`0.3296 m`), locally trained PyTorch `QuantileLSTM` (`0.3342 m`), `QuantileNHiTS` (`0.3433 m`), `QuantileTFT` (`0.3720 m`), and `Day-of-Year Climatology` (`0.3617 m`). Because uncalibrated `80%` prediction intervals systematically undercovered (`59.46%–76.92%`), we fit **`Horizon_Wise` Conformalized Quantile Regression (CQR)** strictly on `494` pre-test calibration targets. CQR leaves point predictions strictly invariant (`0.00e+00 m` drift), reduces Weighted Interval Score (`WIS`) in `6/7` probabilistic models (`Chronos-2 Global LoRA`: `0.2028 m`), and restores all four TSFMs (`80.63%–81.45%`) inside `L = 3` origin-block bootstrap `95%` confidence intervals, while exposing persistent conditional undercoverage on `QuantileNHiTS` (`70.59%`) and weekly `Sweden_1` local neural runs (`48.98%–52.65%`).

## Keywords
Groundwater forecasting; Time Series Foundation Models; Chronos-2; Low-Rank Adaptation; Conformalized Quantile Regression; Rolling-origin evaluation; Origin-block bootstrap.

---

## 1. Introduction

Accurate groundwater level forecasts spanning one week (`7` days) to one year (`365` days) support conjunctive water allocation, baseflow stewardship, and drought preparedness across aquifers whose response constants range from weeks to multiple seasons. Local deep-learning architectures require site-specific optimization and struggle when observations are sparse (`Weekly`) or shifted relative to training eras. Recent pretrained Time Series Foundation Models (`TimesFM 2.5`, `Chronos-2`, `Moirai 1.1-R`) promise universal zero-shot extrapolation, yet hydrology demands both calibrated predictive uncertainty and strict temporal integrity across monitoring discontinuities. This paper systematically resolves both questions across `10` competing forecasting models on identical groundwater targets.

## 2. Related Work

International benchmarking in the *Groundwater Time Series Modeling Challenge* (Collenteur et al., `HESS 2024`; `gwmodeling/challenge`) established standardized head time series across sedimentary, fractured bedrock, glacial till, and karstic sites, contrasting lumped grey-box conceptual models with neural black-box forecasters. In general sequence modeling, pretrained foundation architectures (`TimesFM`, `Chronos`, `Moirai`) replace per-series training with patch-based tokenization or distributional density modeling, while parameter-efficient Low-Rank Adaptation (`LoRA`) enables lightweight domain alignment. Separately, finite-sample Conformalized Quantile Regression (Romano et al., 2019) provides distribution-free coverage calibration when evaluated under an exchangeability-respecting holdout partition. Complete external bibliographic metadata unarchived locally are itemized transparently in [`Final_References.csv`](Final_References.csv).

## 3. Research Gap and Contributions

No prior benchmark jointly evaluated zero-shot TSFMs, LoRA fine-tuned TSFMs, quantile-trained local neural baselines (`LSTM`, `N-HiTS`, `TFT`), and naive baselines across `7–365`-day groundwater leads with pre-test conformal calibration and dependent-origin uncertainty quantification. Our contributions are threefold:
1. A zero-leakage multi-well protocol honoring uninterpolated ground truth, protecting a `379`-day inter-period sensor gap (`Netherlands`), removing calibration leakage in `MASE`, and aligning weekly Swedish measurements cleanly (`±3` d).
2. Empirical proof that updating only `1.00%` of `Chronos-2` parameters via Global LoRA improves point and probabilistic skill across both daily and weekly wells, outperforming zero-shot TSFMs (`p = 0.0000` paired WIS bootstrap) and local deep networks.
3. Distribution-free `Horizon_Wise` CQR calibration demonstrating exact `0.00e+00 m` point invariance alongside `L = 3` block-bootstrap evidence showing why nominal `80%` calibration succeeds for foundation models but fails conditionally for `QuantileNHiTS` and sparse weekly neural baselines.

## 4. Dataset and Methodology

We analyze the five public monitoring wells curated in `gwmodeling/challenge` (Table 1). To eliminate future target leakage, each time series is mapped onto a daily calendar grid (`freq="D"`) with linear interpolation strictly bounded to $\le 4$ days (`Daily`: `Netherlands`, `USA`, `Germany`) and $\le 7$ days (`Weekly`: `Sweden_1`, `Sweden_2`). Larger gaps—critically `Netherlands`'s `378` unbridged missing calendar days between calibration and test—remain `NaN`. Two timestamps in `Sweden_1/heads_full.csv` are handled deterministically: `2016-11-01` (`241.51 m` exact duplicate) is retained once, and conflicting observations on `2017-06-13` (`241.58 m`, `241.32 m`) are averaged to `241.45 m` with `duplicate_conflict` preserved. Spikes (`1.5 × IQR` on calibration first differences) are flagged without deletion.

| Well | Region & Setting | Cadence | Genuine Obs (Daily Grid) | Seasonal Amp (m) | Boundary Gap (d) | Valid Test Origins (Slots) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Netherlands** | Drenthe; Unconfined peat / sand | Daily | `7,223` (`7,637`) | `0.188` | `378` (`13` orig dropped) | `26` (`130`) |
| **USA** | Connecticut; Confined bedrock | Daily | `7,042` (`7,246`) | `2.272` | `22` (`2` int `NaN`) | `49` (`240`) |
| **Sweden_1** | N. Sweden; Unconfined granite | Weekly | `1,044` (`7,302`) | `0.744` | `0` (`+-3d` target rule) | `49` (`245`) |
| **Sweden_2** | Abisko; Unconfined till / granite | Weekly | `1,044` (`7,302`) | `1.729` | `0` (`+-3d` target rule) | `49` (`245`) |
| **Germany** | Bavaria; Confined Malm karst | Daily | `7,185` (`7,185`) | `0.590` | `0` | `49` (`245`) |

## 5. Experimental Setup

Every well is partitioned chronologically into `Train_Fit` (weights and neural scalers), `Train_Val` (`1` year prior to conformal validation for early stopping), `Conformal_Calibration` (final `2` years of `heads.csv`: `123` scheduled / `122` active origins yielding `494` genuine calibration targets), and held-out `Test` (`235` candidates minus `13` insufficient-context `Netherlands` origins = `222` valid Test origins yielding `1,105` exact-lead targets). Models receive causal context `Date <= origin` (`MIN_CTX = 365`, `MAX_GAP = 30`, max `2,048` steps for zero-shot TSFMs) and predict `[7, 30, 90, 180, 365]`-day quantiles `Q10–Q90` (with `Q50` point forecasts). Zero-shot models ran in isolated CUDA environments (`TimesFM 2.5` continuous quantile head `2.0.2`; `Chronos-2` `3.0.0`; `Moirai 1.1-R Base` `uni2ts==2.0.0` with `num_samples=100`). `Chronos-2 Global LoRA` (`r=8, alpha=16`, `1,206,912` trainable weights, `bf16`, `400` steps) and pure-PyTorch `QuantileLSTM`, `QuantileNHiTS`, and `QuantileTFT` (`MaskedPinballLoss` excluding non-observed rows; `NonCrossingQuantileProjection`) trained on an RTX 2050 (`seed=42`). Evaluation uses `MAE`, `RMSE`, training-only `MASE`, `Mean_Well_KGE` (avoiding `~1.0` pooled elevation inflation), `WIS`, and `PICP` at `80%`, `60%`, and `40%`.

## 6. Results and Discussion

Across `1,105` matched Test slots (Table 2; Figure [`step11c_overall_10model_accuracy.png`](../results/graphs/step11/step11c_overall_10model_accuracy.png)), **Chronos-2 Global LoRA** achieves `#1` performance on every aggregate accuracy metric (`MAE = 0.2664 m`, `RMSE = 0.4691 m`, `MASE = 0.6768`, `Mean_Well_KGE = 0.5947`) and wins `16/25` well-horizon comparisons over the best naive baseline. Every pretrained TSFM (`Chronos-2 LoRA`, `Chronos-2 Zero-Shot`, `TimesFM 2.5`, `Moirai 1.1-R`) outperforms all locally trained neural models and all three classical baselines (`Day-of-Year Climatology`, `Seasonal Naive`, `Persistence`) on `MAE` and `MASE`.

| Model | Family | MAE (m) | RMSE (m) | MASE | Mean Well KGE | WIS Raw -> Cal | PICP 80% Raw -> Cal | Width 80% Cal (m) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chronos-2 Global LoRA** | Fine-Tuned TSFM | **0.2664** | **0.4691** | **0.6768** | **0.5947** | `0.2031 -> 0.2028` | `72.31% -> 81.36%` | `0.8699` |
| **Chronos-2 Zero-Shot** | Zero-Shot TSFM | `0.2804` | `0.4847` | `0.7182` | `0.5475` | `0.2116 -> 0.2117` | `73.85% -> 81.45%` | `0.9246` |
| **TimesFM 2.5 (200M)** | Zero-Shot TSFM | `0.3188` | `0.5444` | `0.8196` | `0.4253` | `0.2343 -> 0.2341` | `76.92% -> 80.63%` | `1.0236` |
| **Moirai 1.1-R Base** | Zero-Shot TSFM | `0.3296` | `0.5639` | `0.8407` | `0.4856` | `0.2493 -> 0.2487` | `74.21% -> 81.09%` | `1.0754` |
| **QuantileLSTM** | Local DL | `0.3342` | `0.5281` | `0.9421` | `0.4220` | `0.2652 -> 0.2607` | `59.46% -> 76.47%` | `1.1416` |
| **QuantileNHiTS** | Local DL | `0.3433` | `0.5271` | `0.9545` | `0.4496` | `0.2696 -> 0.2632` | `61.63% -> 70.59%` | `0.9530` |
| **DOY Climatology** | Baseline | `0.3617` | `0.5548` | `1.0235` | `0.4848` | `N/A` | `N/A` | `N/A` |
| **QuantileTFT** | Local DL | `0.3720` | `0.5713` | `1.0520` | `0.3784` | `0.2867 -> 0.2830` | `63.53% -> 76.29%` | `1.0722` |
| **Seasonal Naive** | Baseline | `0.3986` | `0.6684` | `0.9533` | `0.4937` | `N/A` | `N/A` | `N/A` |
| **Persistence** | Baseline | `0.4519` | `0.7522` | `1.0741` | `0.3221` | `N/A` | `N/A` | `N/A` |

Horizon breakdown confirms distinct temporal regimes: at `7` d (`n = 220`), TSFMs hold `0.0707–0.0843 m` `MAE` (`2.7x–4.4x` lower than local DL); at `90–180` d, `Persistence` collapses (`0.6495 -> 0.8314 m`) and `DOY Climatology` rises to second overall (`0.3574 / 0.3641 m`), leaving `Chronos-2 Global LoRA` as the sole model beating Climatology across all five leads (`0.3660 m` at `365` d). Across sites, local neural models remain competitive on stationary daily `Germany` (`QuantileLSTM = 0.1377 m`) and `USA` (`0.4250 m`), whereas `Chronos-2` dominates drought-shifted `Netherlands` (`0.1284 m`) and weekly Swedish wells (`Sweden_1 = 0.1347 m`, `Sweden_2 = 0.3740 m`).

## 7. Prediction-Interval Calibration

Pre-test CQR evaluation compared `Global` (`n=494`), `Horizon_Wise` (`5` strata, `n=62–121`), and `Well_Horizon` (`25` strata, `n=12–25`) strictly on `Conformal_Calibration`. `Horizon_Wise` was selected because `Global` pools non-exchangeable horizon scales (`KW p < 0.05` on `4/7` models) while `Well_Horizon` suffers `7.69%` quantization steps and unstable margins (`1`) at `n = 12` (`H = 365` d). Applying frozen `Horizon_Wise` scores ($E_i = \max(q_{\text{lo}}-y_i, y_i-q_{\text{hi}})$) with an anchored monotone envelope around `Q50` to untouched `Test` outputs kept point accuracy strictly invariant (`0.00e+00 m` shift, `0 / 7,735` crossings), lowered `WIS` in `6/7` models, and raised mean `PICP_80` from `68.84%` to `78.27%`. All four TSFMs reached near-nominal coverage across `80%`, `60%`, and `40%`, with **`Chronos-2 Global LoRA`** combining minimal width (`0.8699 m`) with lowest `WIS` (`0.2028 m`), whereas **`QuantileNHiTS`** remained `UNDERCOVERING` (`70.59%`).

## 8. Statistical Uncertainty Analysis

Overlapping `30`-day rolling origins violate binomial independence across `365`-day targets. Stratified circular origin-block bootstrapping (`B = 2,000`, block length `L = 3`) in Step 9D reveals `Cluster_Design_Effect` values from `1.29` (`TimesFM 2.5`) to `2.22` (`QuantileTFT`), shrinking effective Test size from `N = 1,105` to `N_eff = 497.9–856.7`. Under true block `95%` confidence intervals, **all four TSFMs contain nominal `80.0%`** (`Chronos-2 LoRA [78.58%, 84.27%]`, `Chronos-2 ZS [78.47%, 84.42%]`, `TimesFM 2.5 [77.96%, 83.20%]`, `Moirai 1.1-R [78.21%, 84.10%]`), while all three local DL benchmarks lie strictly below `80%` (`QuantileNHiTS [67.03%, 74.11%]`). Paired block tests confirm `Chronos-2 Global LoRA` achieves statistically lower calibrated `WIS` than every comparator (`p = 0.0000`, vs. `Chronos-2 Zero-Shot`: `+0.0088 m`, `95% CI [+0.0050, +0.0123] m`).

## 9. Limitations

1. **Conditional Per-Well Undercoverage:** Marginal split CQR leaves `10/35` `(Model, Well)` cells undercovering post-calibration, notably local DL on `Sweden_1` (`48.98%–52.65%`) and `QuantileNHiTS` on `Netherlands` (`60.00%`).
2. **Annual Horizon Overcoverage & Calibration Window Size:** Reserving `2` years leaves `n = 12–13` per `Well × Horizon` at `365` d, while severe `Val_Conformal` annual residuals widen Test `365` d intervals above nominal (`QuantileLSTM 95.05%`).
3. **Univariate Scope & Confounded Cadence:** Exogenous meteorological predictors (`E-OBS`, `NOAA`) were excluded for univariate TSFM parity, and weekly cadence co-occurs with Nordic aquifers.

## 10. Conclusion and Future Work

Pretrained Time Series Foundation Models adapted via `1%` **Global LoRA** (`Chronos-2 Global LoRA`, `MAE = 0.2664 m`) and paired with pre-test **`Horizon_Wise` CQR** (`PICP_80 = 81.36%`, `WIS = 0.2028 m`) establish a decisive improvement in both point forecasting accuracy and nominal `80%` uncertainty calibration from one week to one year ahead across heterogeneous groundwater wells. Future work will incorporate scale-normalized / hierarchical empirical-Bayes CQR for conditional aquifer validity, online adaptive conformal thresholds (`ACI`) for non-stationary drought shifts, and exogenous meteorological forcing.

## 11. References

1. **Collenteur, R. A., Haaf, E., Liesch, T., Wunsch, A., & Bakker, M. (2024).** *The Groundwater Modeling Challenge*. *HESS*, 28, 5193 (`https://hess.copernicus.org/articles/28/5193/2024/`); `gwmodeling/challenge` (`https://github.com/gwmodeling/challenge`).
2. **Romano, Y., Patterson, E., & Candès, E. J. (2019).** *Conformalized Quantile Regression* *(implemented in `src/calibration/conformal_calibration.py`; venue pages flagged for manual verification in `Final_References.csv`)*.
3. **Pretrained Checkpoints & Ecosystem Metadata:** `google/timesfm-2.5-200m-pytorch` (`timesfm==2.0.2`), `amazon/chronos-2` (`chronos-forecasting==3.0.0`, `peft==0.22.0`), `Salesforce/moirai-1.1-R-base` (`uni2ts==2.0.0`), and site providers `DINOloket` / `SGU` / `USGS` / `ECAD` (complete verification status in [`Final_References.csv`](Final_References.csv)).

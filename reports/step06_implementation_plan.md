# STEP 6A: COMPATIBILITY AND IMPLEMENTATION PLAN
## Zero-Shot Time Series Foundation Models (TimesFM 2.5, Chronos-2, Moirai 1.1-R Base)

**Project:** Groundwater Level Prediction Using Time Series Foundation Models (SMVITM BCS586)  
**Date:** 2026-12-13  
**Scope:** Step 6A planning and compatibility verification prior to implementing any Step 6 model modules or Colab notebooks. Steps 0–5 remain completely untouched.

---

## 1. Preserved Baseline & Experimental State (Steps 0–5)

Verified intact on disk:
- **Configuration & Core:** `config/project_config.py`, `README.md`, `requirements.txt`
- **Data & Features:** `src/data/{data_loader,data_validation,preprocessing}.py`, `src/features/aquifer_descriptors.py`, `data/processed/{well}_{calibration,full}_processed.csv`
- **Experimental Design & Metrics:** `src/evaluation/experimental_design.py`, `src/evaluation/point_metrics.py`, `src/models/baselines.py`
- **Verified Reference Tables:** `results/tables/step04_origin_schedule.csv` (**222 valid test origins**: Netherlands `26`, USA `49`, Sweden_1 `49`, Sweden_2 `49`, Germany `49`; plus pre-test Conformal Calibration origins inside `[cal_end - 2y, cal_end]`) and `results/tables/step05_baseline_{predictions,metrics,summary,validation_checks}.csv` (`3,315` matched predictions across `1,105` valid target slots).

---

## 2. Environment & Package Conflict Analysis

Verified via `nvidia-smi`, local `.venv` (Python 3.15.1), and isolated `uv pip install --dry-run` checks against the three pre-created Python 3.11.9 virtual environments (`.envs/timesfm`, `.envs/chronos`, `.envs/moirai`):

| Environment / Model | Python Version | Resolved Core Packages (`uv` Dry-Run Verified) | GPU / Hardware Notes | Conflict Diagnosis |
| :--- | :--- | :--- | :--- | :--- |
| **Local `.venv` (Steps 1–5)** | 3.15.1 | `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2` | Local `RTX 2050` (4,096 MiB VRAM); PyTorch `cu128` has **no `cp315` wheel** | Cannot run `uni2ts` (`ResolutionImpossible` — no `numpy 1.26` wheel for `cp315`) and lacks CUDA `torch` wheels. |
| **`.envs/timesfm` / Colab** | 3.11.9 (or Colab 3.10–3.12) | `timesfm==2.0.2`, `torch==2.15.0`, `numpy==2.4.6`, `pandas==3.1.2`, `huggingface-hub==2.7.0`, `safetensors==0.8.0` (30 pkgs) | **Primary: Colab GPU** (T4/L4/A100); optional local `.envs/timesfm` (`torch` CUDA `cu128` wheel exists for `cp311`, subject to Windows App Control) | Compatible with `numpy 2.x`; no conflict with standard scientific stack. |
| **`.envs/chronos` / Colab** | 3.11.9 (or Colab 3.10–3.12) | `chronos-forecasting==3.0.0`, `transformers==5.27.1`, `accelerate==1.16.0`, `einops==0.8.2`, `torch==2.15.0`, `numpy==2.4.6`, `pandas==3.1.2` (49 pkgs) | **Primary: Colab GPU**; optional local `.envs/chronos` | Requires `einops>=0.7,<1` (resolves `0.8.2`) and `torch>=2.7`. Conflicts with `uni2ts` (`einops==0.7.*`, `numpy~=1.26.0`). |
| **`.envs/moirai` / Isolated Colab** | 3.11.9 (or Colab 3.10–3.12) | `uni2ts==2.0.0`, `gluonts==0.14.3`, `torch==2.4.1`, `lightning==2.6.6`, **`numpy==1.26.4`**, **`pandas==2.3.3`**, **`scipy==1.11.4`**, **`einops==0.7.0`**, `datasets==2.17.1`, `hydra-core==1.3.0` (79 pkgs) | **Primary: Isolated Colab GPU runtime**; optional local `.envs/moirai` | **Hard isolation required:** `uni2ts` strictly pins `numpy~=1.26.0` and `einops==0.7.*`, which breaks `chronos-forecasting 3.0.0` and `numpy 2.x` environments. |

---

## 3. Model-Specific Google Colab Installation Cells

Each Colab notebook will install **only** its own compatible dependencies in Cell 1 (before heavy imports) and immediately print GPU/CUDA/package versions:

### A. `notebooks/06_TimesFM_ZeroShot.ipynb` (Colab GPU)
```python
!pip install -q "timesfm[torch]==2.0.2"
```
- Verify `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`, VRAM, and `timesfm.TimesFM_2p5_200M_torch`.

### B. `notebooks/07_Chronos_ZeroShot.ipynb` (Colab GPU)
```python
!pip install -q "chronos-forecasting>=2.0" accelerate
```
- Verify `chronos.Chronos2Pipeline` and load `amazon/chronos-2`.

### C. `notebooks/08_Moirai_ZeroShot.ipynb` (Isolated Colab GPU Runtime)
```python
# Run in a FRESH Colab runtime; uni2ts requires numpy~=1.26.0 and einops==0.7.*
!pip install -q "uni2ts" "numpy~=1.26.0" "einops==0.7.*"
```
- **Runtime Restart Guard:** Because Colab preloads `numpy 2.x` in new sessions, the setup cell will check `np.__version__` after install and explicitly instruct a runtime restart (`Runtime -> Restart session`) if `numpy` in memory is not `1.26.x` before importing `uni2ts` / `gluonts`.

---

## 4. Shared Experimental & Evaluation Interface (`src/evaluation/tsfm_evaluation.py`)

To guarantee zero code duplication and strict fairness across `TimesFM`, `Chronos`, `Moirai`, and `Step 5 Baselines`:

1. **Context & Origin Inputs (Reusing Step 4):**
   - Load `results/tables/step04_origin_schedule.csv`.
   - Extract `VALID` origins for `Evaluation_Split == "Test"` (`222` origins) **and** `Evaluation_Split == "Conformal_Calibration"` (pre-test origins inside `[cal_end - 2 years, cal_end]` so Step 9 receives leak-free calibration quantiles without re-running Colab).
   - Call `get_contiguous_context(full_df, origin, max_context_days=2048, max_gap_days=30, min_context_days=365)` so every model receives the exact same causal daily-grid history (`<= origin`) with zero gap crossings.
   - Preserve `Context_Length_Days`, `Context_Observed_Days`, and `Context_Interpolated_Days` per origin.
2. **Exact-Lead Target Matching (Reusing Step 4):**
   - Call `match_observed_target(obs_full, origin + horizon, tol_days)` (`±0` d daily, `±3` d weekly Swedish wells) strictly on `observed == True` measurements.
   - Standardize prediction output schema (`results/predictions/step06_{model}_predictions.csv`):
     `Well, Model, Checkpoint, Origin_Date, Horizon, Target_Date, Matched_Actual_Date, Match_Offset_Days, Actual, Prediction, Q10, Q20, Q30, Q40, Q50, Q60, Q70, Q80, Q90, Error, Abs_Error, Squared_Error, Context_Length_Days, Context_Observed_Days, Context_Interpolated_Days, Origin_Is_Observed, Target_Is_Observed, Device`
3. **Metric & Validation Interface (Reusing `src/evaluation/point_metrics.py`):**
   - Compute `MAE`, `RMSE`, training-only `MASE`, `KGE` (`KGE_r`, `KGE_alpha`, `KGE_beta`), and `Mean_Well_KGE` per `(Well, Model, Horizon)`, `(Model, Horizon)`, `(Well, Model)`, and `(Model)`.
   - Validate checkpoint ID, execution device (`cuda` vs `cpu`), zero future context dates (`context_end <= origin`), `0` NaN/Inf predictions, monotonic quantile ordering (`Q10 <= Q20 <= ... <= Q90`), identical target sets (`1,105` matched targets; `5` `USA` missing slots logged), and save to `results/tables/step06_validation_checks.csv` and `results/tables/step06_execution_log.csv`.

---

## 5. Model-by-Model Technical Design & Limitations

### Model 1: Google TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`)
- **Files:** `src/models/timesfm_model.py`, `notebooks/06_TimesFM_ZeroShot.ipynb`
- **Config:** `ForecastConfig(max_context=2048, max_horizon=512, normalize_inputs=True, per_core_batch_size=1, use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True)`
- **Comparison Note:** We will run primary evaluation with `use_continuous_quantile_head=True` (30M continuous quantile head) and optionally run/compare `use_continuous_quantile_head=False` (discrete head) to verify the Phase-1 collapse discovery cleanly on the 222-origin exact-lead protocol.
- **Horizon/Context:** Natively supports `2048` context and `365`-day forecast in a single `model.forecast(horizon=365, inputs=[ctx])` call (`point[0]`, `quantile[0, :, 1:10]`).

### Model 2: Amazon Chronos-2 (`amazon/chronos-2`)
- **Files:** `src/models/chronos_model.py`, `notebooks/07_Chronos_ZeroShot.ipynb`
- **Config:** `Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" or "cpu")`; univariate input tensor shape `(1, 1, len(ctx))`; `predict_quantiles(inputs=..., prediction_length=365, quantile_levels=[0.1, ..., 0.9])`.
- **Horizon/Context:** Natively supports `context_length <= 8,192` (`2,048` used) and `prediction_length <= 1,024` (`365` used) in one non-autoregressive pass. Second return value (`point_forecast`) is the `0.5` median quantile (explicitly documented).

### Model 3: Salesforce Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`)
- **Files:** `src/models/moirai_model.py`, `notebooks/08_Moirai_ZeroShot.ipynb`
- **Config:** `MoiraiForecast(module=MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base"), prediction_length=365, context_length=..., patch_size="auto", num_samples=100, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)`.
- **Key Technical Check Needed During Step 6D:** `MoiraiForecast` takes a fixed `context_length` at instantiation; since `Netherlands` post-gap contexts start at `391` days and grow to `1,142` days (`< 2,048`), GluonTS/Moirai left-pads shorter histories or supports grouping by `context_length`. We will verify on 1 Netherlands `391`-day sample and 1 `2048`-day sample before running all 222 origins, and compute empirical quantiles `Q10..Q90` + `median` (and `mean` logged) from `forecast.samples`.

---

## 6. Incremental Execution Sequence (Section 10)

1. **Step 6A (Current):** Complete Compatibility & Implementation Plan (no code/models written yet).
2. **Step 6B (Next upon approval):** Create shared `src/evaluation/tsfm_evaluation.py` + **Model 1: TimesFM 2.5** (`src/models/timesfm_model.py` + `notebooks/06_TimesFM_ZeroShot.ipynb`), run sample + full verification, save outputs/graphs, update `experiment_log.md` and `PROJECT_STATUS.md`.
3. **Step 6C:** Implement, execute, and verify **Model 2: Chronos-2** (`src/models/chronos_model.py` + `notebooks/07_Chronos_ZeroShot.ipynb`).
4. **Step 6D:** Implement, execute, and verify **Model 3: Moirai 1.1-R Base** (`src/models/moirai_model.py` + `notebooks/08_Moirai_ZeroShot.ipynb`).
5. **Step 6E:** Generate unified comparison (`step06_model_comparison.csv` + the 5 comparison figures against Step 5 baselines) once all three TSFM prediction tables are verified.

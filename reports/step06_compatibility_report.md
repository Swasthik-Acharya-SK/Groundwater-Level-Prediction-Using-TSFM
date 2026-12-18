# STEP 6 COMPATIBILITY REPORT — Zero-Shot Time Series Foundation Models

**Date:** 2026-12-13  
**Scope:** Compatibility verification prior to implementing `TimesFM 2.5 (200M)`, `Chronos`, and `Moirai` under Step 6.

---

## 1. Existing `requirements.txt` & Local Hardware Inspection

- **`requirements.txt`:** Section 1 (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `statsmodels`, `joblib`, `jupyter`, `nbformat`, `ipykernel`) is active for local CPU; Section 2 (`torch`, `huggingface_hub`, `timesfm[torch]==2.0.2`, `chronos-forecasting`, `uni2ts`, `pytorch-forecasting`, `lightning`) is commented out and reserved for Google Colab GPU.
- **Local GPU (`nvidia-smi`):** Detected `NVIDIA GeForce RTX 2050` with **4,096 MiB (4 GB) VRAM**, Driver `610.91`, CUDA `13.3`.
- **Local Python Interpreters:**
  - `Python 3.15.1` (project `.venv`): Active for Steps 1–5. Neither `torch` nor any TSFM library is installed.
  - `Python 3.11.9` (`C:\Users\Swasthik Acharya\AppData\Local\Programs\Python\Python311\python.exe`): Has `numpy 2.4.6`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scipy 1.17.1`, `scikit-learn 1.9.1`; no `torch` or TSFMs installed. In terminal sandbox runs, Python 3.11 hits Windows Application Control DLL blocks on `pandas` C-extensions.
- **Google Colab GPU:** Cannot be directly queried or tested from this local Antigravity IDE session; CUDA availability, Colab Python version (typically 3.10–3.12), and VRAM (`T4 15 GB` / `L4 22.5 GB` / `A100 40 GB`) must be verified when executing inside Google Colab.

---

## 2. PyPI & Dependency Compatibility Matrix (Verified via `pip install --dry-run`)

| Model / Package | Verified Latest/Pinned Version | Python 3.15.1 (`.venv`) | Python 3.11.9 | Google Colab (Python 3.10–3.12) | Key Dependency Constraints & Conflicts |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PyTorch (CUDA)** | `torch 2.15.0` (CPU PyPI) / `2.11.0+cu128` (`cp311`) | **CPU wheel only** (`cu128` has no `cp315` wheel) | `2.11.0+cu128` wheel exists (2.75 GB), subject to App Control on local `.pyd` | Supported (`torch` preinstalled with CUDA) | Local `.venv` (`3.15`) lacks PyTorch CUDA wheels and faces Windows Smart App Control blocks on newly downloaded `.pyd` binaries. |
| **TimesFM 2.5 (200M)** | `timesfm[torch]==2.0.2` | Resolves (CPU `torch-2.15.0` only) | Compatible (`numpy>=1.26.4`, `torch>=2.0.0`) | **Verified in Phase 1** (`timesfm[torch]==2.0.2` ran in Colab) | `huggingface_hub>=0.23.0`, `safetensors>=0.5.3`, `numpy>=1.26.4`. |
| **Amazon Chronos** | `chronos-forecasting==3.0.0` | Resolves (CPU `torch-2.15.0` only) | Compatible | Compatible (`torch>=2.7,<3`, `transformers>=5.0,<6`, `accelerate>=1.3,<2`) | Requires **`einops>=0.7,<1`** (resolves `einops 0.8.2`) and `pandas>=2.2.2,<4`. |
| **Salesforce Moirai** | `uni2ts==2.0.0` (also `1.1.0–1.2.0`) | **FAILS (`ResolutionImpossible`)** | Resolves (`--ignore-installed`, downgrading `numpy` & `scipy`) | Compatible **ONLY in isolated env** | Strictly pins **`numpy~=1.26.0`**, **`einops==0.7.*`**, **`scipy~=1.11.3`**, `datasets~=2.17.1`, `gluonts~=0.14.3`, `hydra-core==1.3`, `antlr4-python3-runtime==4.9.*`. |

### Critical Dependency Conflict Found
Combining `timesfm==2.0.2`, `chronos-forecasting==3.0.0`, and `uni2ts==2.0.0` in a single `pip install` command **failed** (`numpy-1.26.4` source build error / `ResolutionImpossible`):
1. `uni2ts` requires **`numpy~=1.26.0`** (no Python 3.15 wheel exists) and **`einops==0.7.*`**.
2. `chronos-forecasting` (`3.0.0`) + `pandas 3.1.2` + `scipy 1.18` use **`numpy 2.x`** and **`einops 0.8.2`**.
3. **Conclusion:** **Moirai (`uni2ts`) MUST run in a separate isolated environment** (e.g., dedicated Colab runtime/notebook with `numpy~=1.26.0` and `einops==0.7.*`, or separate Python 3.11 `.venv_moirai` if executed locally outside Smart App Control blocks).

---

## 3. Model Architecture, Context/Horizon Limits & Checkpoint Comparison

| Model | Candidate Checkpoints (Hugging Face) | Max Context | Max Forecast Horizon | Native 365-Day Support? | Quantiles / Intervals Supported |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TimesFM 2.5 (200M)** | `google/timesfm-2.5-200m-pytorch` | Up to 16,384 (Phase 1 used `2,048`) | Up to 512 (`max_horizon=512`) | **Yes (single pass)** | `Q10..Q90` (discrete `use_continuous_quantile_head=False` vs. continuous `True`) |
| **Chronos-2** | `amazon/chronos-2` | Up to 8,192 | Up to 1,024 | **Yes (single pass)** | Arbitrary quantiles via `predict_quantiles()`; point = median (`0.5`) |
| **Chronos-Bolt** | `amazon/chronos-bolt-small` / `base` | Up to 2,048 | **64** (default direct head) | Requires multi-step chunking / `limit_prediction_length=False` degradation | Quantiles via `predict_quantiles()` |
| **Chronos-T5 (v1)** | `amazon/chronos-t5-small` / `base` | 512 | Arbitrary (autoregressive sampling) | Yes (slow autoregressive rollout) | Sample paths (`num_samples`) -> empirical quantiles |
| **Moirai 1.1** | `Salesforce/moirai-1.1-R-small` / `base` / `large` | Flexible (`512–2,048+`) | Flexible (`prediction_length=365`) | **Yes** | Mixture distribution sample paths -> arbitrary quantiles |
| **Moirai 2.0** | `Salesforce/moirai-2.0-R-small` | Up to ~1,680+ | Flexible (`prediction_length=365`) | **Yes** | Direct quantile forecasting (`Moirai2Forecast`) |

---

## 4. Compatibility & Research Decisions Requiring User Confirmation Before Full Implementation

1. **Execution Environment Strategy (Separate Environments):**
   - Run **TimesFM (`06`)**, **Chronos (`07`)**, and **Moirai (`08`)** as **Google Colab GPU notebooks** (each installing only its own compatible dependencies, keeping `uni2ts` isolated with `numpy~=1.26.0` / `einops==0.7.*`), then export predictions under `results/tables/` and evaluate uniformly locally in `.venv`?
   - *(Note: Local RTX 2050 4 GB execution on Python 3.15 `.venv` has no PyTorch CUDA wheels, and local Python 3.11 faces Windows Application Control DLL blocking in sandboxed execution.)*
2. **Chronos Checkpoint Selection:**
   - Recommend **`amazon/chronos-2`** (`Chronos2Pipeline`) because it natively supports `prediction_length = 365` (up to `1,024`) and `context_length` up to `8,192` in one pass without `chronos-bolt`'s 64-step ceiling or `chronos-t5`'s slow autoregressive rollout. *(Or confirm if you want `amazon/chronos-t5-base` / `chronos-bolt-base` as well.)*
3. **Moirai Checkpoint Selection:**
   - Recommend **`Salesforce/moirai-1.1-R-base`** (or `small`) via `MoiraiForecast` and/or **`Salesforce/moirai-2.0-R-small`** via `Moirai2Forecast`. Please confirm which checkpoint(s) you prefer.
4. **Historical Context Construction for Daily vs. Weekly Wells:**
   - Using Step 4's `get_contiguous_context(full_df, origin, max_context_days=2048)` provides contiguous daily-grid history (`<= origin`) while **preserving `observed == True` vs. `interpolated == True` metadata**. For weekly `Sweden_1`/`Sweden_2` wells, confirm whether foundation models should receive:
     - **(A - Recommended, matching Phase 1 Slide 15 & Slide 23):** The continuous **daily-grid context** (`freq="D"`, `max_context=2048` days) with Step 2's `<= 7`-day causal weekly interpolation, **OR**
     - **(B):** Only raw weekly observations (`freq="W"`, ~260–783 points) passed natively to Moirai/Chronos.

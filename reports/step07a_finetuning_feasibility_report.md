# STEP 7A FEASIBILITY REPORT — Parameter Fine-Tuning Audit for TimesFM 2.5, Chronos-2 & Moirai 1.1-R Base

**Date:** 2026-12-14  
**Project:** Groundwater Level Prediction Using Time Series Foundation Models (SMVITM BCS586)  
**Scope:** Independent technical and scientific audit of genuine gradient-based parameter fine-tuning feasibility for the three Step 6 foundation models before any Step 7B implementation or GPU training begins.

> **Important Distinction:** Throughout this audit, **fine-tuning** strictly denotes **gradient-based weight adaptation** (full weight updates or PEFT/LoRA low-rank weight updates) on `Train` groundwater observations. Context conditioning (feeding `2,048` historical steps), RevIN/instance normalization inside forward passes, quantile post-processing, and Step 9 conformal calibration are **inference-time / post-hoc adaptations** and are never classified as parameter fine-tuning.

---

## 1. Executive Feasibility Summary

| Model & Step 6 Checkpoint | Genuine Weight Fine-Tuning Supported? | Official Fine-Tuning API / Path | Required Runtime & Isolation | Colab T4 (15 GB) Practicality | Quantiles Preserved After Fine-Tuning? | Step 7 Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Amazon Chronos-2** (`amazon/chronos-2`, ~120M params) | **YES (Native First-Class)** | `Chronos2Pipeline.fit(finetune_mode="lora" \| "full", prediction_length=365)` (`chronos-forecasting>=2.0`, `peft`) | Colab `numpy 2.x` + `torch>=2.7` + `peft` (shares ecosystem with TimesFM; **isolated from Moirai**) | **High (`LoRA`)** (`~4–8 GB` VRAM w/ `fp16=True`, `batch_size=8..16`) | **Yes** (`predict_quantiles(Q10..Q90)` trained natively with quantile loss) | **PRIMARY Step 7B TSFM Fine-Tuning Candidate (Global LoRA)** |
| **Google TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`, ~231.3M params) | **CONDITIONAL (API Migration Required)** | PyPI `timesfm==2.0.2` has **NO `.fit()`** (`decode()` runs inside `with torch.no_grad():`). Official LoRA requires switching to `transformers>=4.57` (`TimesFm2_5ModelForPrediction`, checkpoint `google/timesfm-2.5-200m-transformers`) + `peft` + custom PyTorch loop (`default horizon_length=128`). | Colab `numpy 2.x` + `transformers>=4.57` + `peft` + `accelerate` (or PyTorch custom loop over `TimesFM_2p5_200M_torch_module`) | **Medium / Constrained** (`231.3M` params; native HF loss is `128`-step direct patch unless unrolled to `365` d, adding custom autoregressive graph overhead) | **Conditional** (Custom loop must explicitly optimize pinball loss over continuous quantile head outputs or freeze/adapt head carefully) | **SECONDARY / Optional Research Extension** (Keep zero-shot Step 6B + Step 9 Conformal; implement LoRA only if explicitly approved with HF checkpoint migration) |
| **Salesforce Moirai 1.1-R Base** (`Salesforce/moirai-1.1-R-base`, ~91M params) | **YES in Framework, LOW Practicality Here** | **No `.fit()` API** in `uni2ts==2.0.0`; requires `uni2ts` repo Hydra CLI (`python -m cli.train -cp conf/finetune`), custom YAML configs, & Hugging Face `datasets` Arrow files built via `SimpleDatasetBuilder`. | **Strictly isolated runtime** (`Python 3.10–3.12`, `uni2ts==2.0.0`, **`numpy~=1.26.0`**, **`einops==0.7.*`**, `scipy~=1.11.4`, runtime restart required) | **Low / Fragile on Colab** (Hydra CLI + Arrow disk builds + Student-t mixture loss overfitting risk on 5 series & $O(L^2)$ attention at `2048+365`) | **Yes** (probabilistic Student-t mixture sample draws via `MoiraiForecast`) | **NOT RECOMMENDED for Step 7B** — preserve Step 6D zero-shot + Step 9 Conformal Calibration instead |

---

## 2. Detailed Model-by-Model Technical Audit

### 2.1 Amazon Chronos-2 (`amazon/chronos-2`)
1. **Verified API (`chronos-forecasting>=2.0`, `chronos/chronos2/pipeline.py`):**
   - `Chronos2Pipeline.fit(inputs, prediction_length, validation_inputs=..., finetune_mode="lora"|"full", lora_config=..., context_length=..., learning_rate=..., num_steps=..., batch_size=..., output_dir=...)` returns a fine-tuned `Chronos2Pipeline`.
   - Same exact checkpoint (`amazon/chronos-2`) and package (`chronos-forecasting>=2.0` + `peft`) used in Step 6C zero-shot inference.
2. **VRAM, RAM & Colab Practicality:**
   - Base model has ~120M parameters. Full fine-tuning (`finetune_mode="full"`) with long contexts risks T4 15 GB OOM and severe overfitting on small univariate hydrological datasets.
   - **LoRA fine-tuning (`finetune_mode="lora"`, `r=8`, `lora_alpha=16`, `fp16=True` on T4, `context_length=512..1024`, `batch_size=8..16`, `num_steps=300..800`)** trains < 2% of weights, preserves base representations, fits comfortably inside Colab T4 (15 GB VRAM) and standard 12.7 GB system RAM, and finishes within a single short Colab session.
3. **Post-Fine-Tuning Probabilistic Support:**
   - Directly optimizes multi-quantile scaled loss during `.fit()`, meaning `finetuned_pipeline.predict_quantiles(..., prediction_length=365, quantile_levels=[0.1..0.9])` remains natively functional with full `Q10..Q90` uncertainty outputs for Step 9 conformal calibration.

### 2.2 Google TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch` vs. HF Transformers Port)
1. **Verified On-Disk Inspection of Installed `timesfm==2.0.2` (`.envs/timesfm`):**
   - Inspecting `TimesFM_2p5_200M_torch` verified **zero training/fit methods** (`['compile', 'compiled_decode', 'forecast', 'forecast_with_covariates', 'from_pretrained', ...]`).
   - Reading `timesfm/timesfm_2p5/timesfm_2p5_torch.py` lines 115–219 confirmed `TimesFM_2p5_200M_torch_module.decode()` executes strictly inside `with torch.no_grad():`!
   - The inner PyTorch module (`TimesFM_2p5_200M_torch_module`, `231,289,280` total parameters) does expose `.forward(inputs, masks, decode_caches)`, but without an official loss function or trainer in PyPI `timesfm==2.0.2`.
2. **Official Google Research LoRA Path (`google/timesfm-2.5-200m-transformers`):**
   - Official PEFT/LoRA support in `google-research/timesfm` targets `TimesFm2_5ModelForPrediction` in `transformers>=4.57` with checkpoint **`google/timesfm-2.5-200m-transformers`** (different Hugging Face model wrapper/checkpoint than `timesfm==2.0.2`'s `google/timesfm-2.5-200m-pytorch`), plus `peft` (`LoraConfig`).
   - **Critical Architectural Limitation (`horizon_length = 128`):** `TimesFm2_5ModelForPrediction`'s built-in `future_values` training loss natively supervises a single output patch horizon of `128` steps. Extending supervised fine-tuning to **`365` days** requires custom differentiable multi-step autoregressive rollout (`3` × `128`-day decode steps with gradient checkpointing/backprop), which substantially increases T4 VRAM pressure and custom PyTorch complexity.
3. **Scientific Recommendation:**
   - **Do NOT alter Step 6B's `timesfm==2.0.2` inference pipeline.** Treat TimesFM 2.5 fine-tuning as an **optional custom extension** only if checkpoint migration to `google/timesfm-2.5-200m-transformers` (or custom PyTorch LoRA/linear-probing) is explicitly approved; otherwise evaluate TimesFM zero-shot + Step 9 conformal calibration alongside **Chronos-2 LoRA** and **local deep learning baselines (`LSTM`, `N-HiTS`, `TFT`)**.

### 2.3 Salesforce Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`)
1. **API & Packaging Barriers:**
   - `MoiraiForecast` and `MoiraiModule` provide **no Python `.fit()` API**.
   - Official fine-tuning relies on cloning `uni2ts` source, preparing custom Arrow/HuggingFace datasets (`SimpleDatasetBuilder`), writing Hydra YAML dataset/model configs under `cli/conf/finetune/`, and executing `python -m cli.train` via PyTorch Lightning inside the strictly isolated `numpy~=1.26.0` + `einops==0.7.*` runtime (requiring a Colab session restart).
2. **Architectural & Data-Sufficiency Risks:**
   - `MoiraiFinetune` tunes all weights (no out-of-the-box LoRA config in `cli/conf/finetune`) of a ~91M-parameter masked encoder optimizing a 4-component mixture negative log-likelihood (`Student-t` / `Normal` / `LogNormal` / `NegativeBinomial`). Adapting all 91M weights via CLI on only 5 time series risks posterior collapse / severe overfitting unless heavy freeze schedules are hand-authored inside `uni2ts`.
3. **Scientific Recommendation:**
   - **Do NOT force `uni2ts` CLI fine-tuning on Colab for Step 7B.** Rely on Moirai 1.1-R Base strictly in zero-shot mode (Step 6D) + post-hoc leak-free **Step 9 conformal calibration**, which requires zero fragile Hydra/Arrow tooling and avoids overfitting.

---

## 3. Data Sufficiency Assessment Across the Five Groundwater Wells

Audited directly from `data/processed/{well}_calibration_processed.csv` strictly **before** the 2-year Step 9 `Val_Conformal` reserve (`Date < Val_Conformal_Start`):

| Well | Frequency | Train Date Span (`< Val_Conformal`) | Calendar Days | Genuine `observed == True` | Interpolated Daily Grid | Internal `NaN`s | Contiguous Segments (`<= 30d` gap) | Stride-30 `(ctx>=365, h=365)` Windows |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Netherlands** | Daily | `2000-01-01 .. 2013-09-09` | 5,001 | 4,965 | 3 | 33 | 1 | 143 |
| **USA** | Daily | `2002-03-01 .. 2014-12-25` | 4,683 | 4,575 | 9 | 99 | 1 | 132 |
| **Sweden_1** | **Weekly** | `2001-01-02 .. 2013-12-28` | 4,744 | **678** | **4,066** | 0 | 1 | 134 *(on daily grid)* |
| **Sweden_2** | **Weekly** | `2001-01-02 .. 2013-12-28` | 4,744 | **678** | **4,066** | 0 | 1 | 134 *(on daily grid)* |
| **Germany** | Daily | `2002-05-01 .. 2014-12-30` | 4,627 | 4,627 | 0 | 0 | 1 | 130 |
| **Total (5 Wells)** | Mixed | — | **23,799** | **15,523** | **8,144** | **132** | **5** | **673** *(daily sliding max: 20,093)* |

### Key Scientific Data Constraints Found
1. **No `> 30`-Day Gaps Inside `Train`:** Every well forms a single contiguous training segment without `> 30`-day gaps (unlike Netherlands' post-calibration `379`-day boundary gap!).
2. **Extreme Parameter-to-Sample Ratio:** Even combining all 5 wells gives only `15,523` real observations (`14,167` daily + `1,356` weekly). Updating `91M–231M` parameters via **full fine-tuning** has a parameter-to-sample ratio $> 5,000\times$ and will almost certainly overfit compared to **PEFT/LoRA (`r=8`, `< 1–2M` trainable parameters)** plus **lightweight local deep learning baselines (`LSTM`, `N-HiTS`, `TFT`)**.
3. **Swedish Weekly Interpolation Trap (`4,066` vs `678` points):** For `Sweden_1` and `Sweden_2`, `85.7%` of daily-grid `Train` rows are Step 2 linear interpolations (`<= 7` d). While daily-grid history gives consistent `freq="D"` input patching, **validation/early-stopping metrics and custom loss terms MUST evaluate strictly on genuine `observed == True` measurements (`626` train_fit + `52` train_val points)** rather than letting models optimize straight-line interpolation residuals!

# STEP 7A IMPLEMENTATION PLAN — Model-Specific Fine-Tuning & Local DL Architecture

**Date:** 2026-12-14  
**Project:** Groundwater Level Prediction Using Time Series Foundation Models (SMVITM BCS586)  
**Scope:** Detailed model-specific implementation roadmap for Step 7B following approval of Steps 7A feasibility and experimental design. No Step 7B code or GPU training starts until user approval.

---

## 1. Recommended Step 7 Architecture (Two Complementary Tracks)

Because fine-tuning all three TSFMs uniformly is neither API-supported nor scientifically sound on 15,523 groundwater observations:

1. **Track 7B-1 — TSFM Parameter-Efficient Fine-Tuning (`Chronos-2 Global LoRA`, Primary TSFM Adaptation):**
   - Checkpoint: `amazon/chronos-2` (`chronos-forecasting>=2.0`, `peft`, `accelerate`)
   - Mode: `finetune_mode="lora"` (`LoraConfig(r=8, lora_alpha=16, target_modules=["q", "k", "v", "o"], lora_dropout=0.05)`) — verified against `Chronos2Pipeline.fit` target modules on the active `chronos-forecasting` install before training.
   - Training Inputs: Strictly `Train_Fit` segments across all 5 wells (`< Val_Conformal_Start - 1 year`, preserving `USA` interior `NaN`s).
   - Validation Inputs & Model Selection: Causal `Train_Val` windows (`[Train_End - 1y, Train_End]`), selecting checkpoints **only** on genuine `observed == True` targets (`±3` d in Sweden). `Val_Conformal` (`[cal_end - 2y, cal_end]`) and `Test` stay completely untouched.
   - Hyperparameters:
     - `prediction_length = 365`, `context_length = 1024` (training context `1,024` for T4 15 GB safety; inference evaluated at the Step 6 `max_context = 2,048` d limit!)
     - Loss: Chronos-2 native multi-quantile pinball loss (`Q10..Q90` preserved natively)
     - `learning_rate = 1e-5` (conservative for small data), `batch_size = 8` (halving backoff on OOM), `num_steps = 400`, `fp16 = True`, `random_seed = 42`
   - Checkpoint Saving: Save adapter & weights into `results/checkpoints/step07_chronos2_lora/` cleanly; reload frozen checkpoint for evaluation over the exact `222` Test + `123` Conformal origins via `src/evaluation/tsfm_evaluation.py`.

2. **Track 7B-2 — Local Deep Learning Benchmarks (`LSTM`, `N-HiTS`, `TFT`):**
   - Preserved from the project master methodology (`methodology.md` & `PROJECT_STATUS.md`) to answer a core research question: *How does a domain-trained neural baseline (`LSTM`, `N-HiTS`, `TFT`) compare against zero-shot and LoRA-fine-tuned TSFMs?*
   - **Shared Design Across All 3 DL Models:**
     - Fitted strictly on per-well `Train_Fit` z-score scalers (`StandardScaler` over `Train_Fit observed == True` only, inverted back to meters before scoring).
     - `context_length = 365` days (or `730` d for `N-HiTS`/`TFT`), direct `365`-step output predicting quantiles `[0.1, 0.2, ..., 0.9]` via **Masked Multi-Quantile Pinball Loss** (evaluating loss **strictly on `target_observed == True`** so Swedish interpolated days receive zero weight).
     - Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine/plateau scheduler, early stopping (`patience=8`, `max_epochs=60`) on `Train_Val` observed targets, gradient clipping (`1.0`), `seed = 42`, batch size `32` (`CUDA` with OOM backoff to `16`/`8`).

3. **Explicit Non-Implementation / Deferred Decisions for Step 7B:**
   - **TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, `timesfm==2.0.2`):** Kept strictly zero-shot in Step 6B + Step 9 conformal calibration by default (PyPI `timesfm==2.0.2` has no `.fit()`; `TimesFm2_5ModelForPrediction` uses a different checkpoint `google/timesfm-2.5-200m-transformers` and `horizon_length=128`). *Can be added in an optional Step 7C sub-experiment only if checkpoint migration is explicitly approved.*
   - **Moirai 1.1-R Base (`Salesforce/moirai-1.1-R-base`, `uni2ts==2.0.0`):** Kept strictly zero-shot in Step 6D + Step 9 conformal calibration (lacks `.fit()`, requires cloning `uni2ts` Hydra CLI + Arrow disk builds in isolated `numpy 1.26` runtime, high overfitting risk across 91M full weights on 5 series).

---

## 2. Google Colab Runtime Requirements

| Notebook / Task | Colab Runtime Profile | Core Packages | Estimated VRAM | Compatibility Isolation Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`10_Chronos2_FineTuning.ipynb`** | Standard Colab T4 GPU (`Python 3.10–3.12`, `numpy 2.x`) | `chronos-forecasting>=2.0`, `peft`, `accelerate`, `torch>=2.7` | `~5–8 GB` (`LoRA`, `fp16=True`, `bs=8`) | Compatible with standard Colab env; **never mix with `uni2ts`**. |
| **`11_Deep_Learning_Baselines.ipynb`** (`LSTM`, `N-HiTS`, `TFT`) | Standard Colab T4 GPU (or local RTX 2050 `4 GB` `.envs/timesfm` / dedicated `.envs/dl` for compact PyTorch `LSTM`/`N-HiTS`) | `torch`, `numpy`, `pandas`, `scikit-learn` (pure PyTorch implementations avoid `pytorch-forecasting` / `lightning` version pin conflicts!) | `~1–3 GB` (`batch_size=32`) | Writing clean PyTorch modules for `LSTM`, `N-HiTS`, and quantile `TFT` eliminates `pytorch-forecasting` + `numpy 1.26` dependency conflicts completely! |

---

## 3. Exact Step 7B Deliverables to Create (Upon Approval)

- **Source Modules:**
  - `src/evaluation/finetuning_splits.py` — Leak-free `Train_Fit` / `Train_Val` window builder, `Train_Fit`-only scalers, and `observed == True` target masking + automated chronological leakage tests.
  - `src/models/chronos_finetune.py` — `Chronos2Pipeline.fit(finetune_mode="lora")` training wrapper, checkpoint saving (`results/checkpoints/step07_chronos2_lora/`), OOM backoff, and frozen evaluation via `src/evaluation/tsfm_evaluation.py`.
  - `src/models/deep_learning_models.py` — Reproducible PyTorch `QuantileLSTM`, `QuantileNHiTS`, and `QuantileTFT` (multi-quantile pinball loss masked on genuine observations) + Step 6 evaluator export.
- **Notebooks:**
  - `notebooks/10_Chronos2_FineTuning.ipynb`
  - `notebooks/11_Deep_Learning_Baselines.ipynb`
- **Outputs (Generated Only After Real Training Execution):**
  - `results/tables/step07_{chronos_lora,lstm,nhits,tft}_{predictions,metrics,summary,validation_checks,execution_log}.csv`
  - `results/predictions/step07_{chronos_lora,lstm,nhits,tft}_conformal_predictions.csv` (strictly out-of-sample on untouched `Val_Conformal` for Step 9!)
  - `results/checkpoints/step07_*` (saved weights & training loss curves)
  - 300-DPI figures (`results/graphs/step07_*.png` & `presentation/figures/step07_*.png`)

---

## 4. Unresolved Prerequisites & Blockers Before Full Step 7 Completion
1. **Pending Step 6 Zero-Shot GPU Results:** Real `step06_{timesfm,chronos,moirai}_*.csv` tables have not yet been completed/synced from GPU execution (`notebooks/06`–`08`). While Step 7B training only depends on `Train_Fit`/`Train_Val` CSVs (and can be prepared/tested immediately), **comparing Zero-Shot vs. Fine-Tuned accuracy in Step 8/10 requires completing the genuine Step 6 GPU runs first**.
2. **Checkpoint / Target-Module Verification on Installed `chronos-forecasting`:** In `10_Chronos2_FineTuning.ipynb`, the first step must inspect `inspect.signature(Chronos2Pipeline.fit)` and `pipeline.model.named_modules()` on the installed Colab version to verify exact LoRA `target_modules` names before launching optimization.
3. **Approval Gate:** Waiting for user approval on (a) selecting **Chronos-2 Global LoRA** as the primary TSFM fine-tuning method (`TimesFM` & `Moirai` kept zero-shot + Step 9 conformalized), and (b) implementing pure PyTorch quantile **`LSTM`**, **`N-HiTS`**, and **`TFT`** in Step 7B.

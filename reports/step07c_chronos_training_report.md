# Step 7C Training Report: Chronos-2 Global LoRA Implementation & Colab Execution Guide

- **Project:** Groundwater Level Prediction Using Time Series Foundation Models (TSFMs)
- **Step:** Step 7C — Chronos-2 Global LoRA GPU Verification and Fine-Tuning
- **Current Status:** **Pipeline & Notebook Implemented + Contract-Verified Locally; Live Google Colab T4 GPU Execution Pending**
- **Preservation Check:** All completed Steps 0–6E outputs (`step06_timesfm_*.csv`, Step 5 baselines), Step 7A reports, Step 7B-1 `notebooks/10_Chronos2_FineTuning.ipynb`, and Step 7B-2 `deep_learning_models.py` / `11_Deep_Learning_Baselines.ipynb` were preserved untouched.

---

## 1. Execution Environment Reality (Local Antigravity Sandbox vs. Colab T4 GPU)

An inspection of the local Windows environment confirmed:
- `.venv` (`Python 3.15.1`): `torch`, `chronos-forecasting`, `peft`, and `accelerate` are not installed.
- `.envs/chronos`: Empty virtual environment stub (`No module named 'torch'`).
- `.envs/timesfm` (`Python 3.11.9`, `torch==2.11.0+cu128`, RTX 2050 `4095.5 MB`): Contains `timesfm==2.0.2` only (`chronos` = `False`, `peft` = `False`).
- `models/step07/chronos2_global_lora/`: Does not yet exist on disk (`PENDING_COLAB_GPU`).

**Rule 2 Compliance:** Because genuine Chronos-2 fine-tuning requires `amazon/chronos-2` weight download, `chronos-forecasting>=2.0`, `peft`, `accelerate`, and a Google Colab T4 GPU (`15 GB` VRAM), no synthetic training curves, fake VRAM metrics, or dummy LoRA checkpoints were written to `models/`.

---

## 2. Step 7C Upgrades Implemented & Locally Verified

1. **`src/models/chronos_finetune.py` (`train_chronos_global_lora`)**:
   - Targets **`models/step07/chronos2_global_lora/`** as the default dedicated artifact root.
   - Uses conservative **`batch_size=4`** with automatic CUDA OOM batch-halving backoff (`4 -> 2 -> 1`) via `_fit_with_oom_backoff()` and `torch.cuda.empty_cache()`.
   - Enforces `lora_r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `target_modules=["self_attention.q", "self_attention.v", "self_attention.k", "self_attention.o", "output_patch_embedding.output_layer"]`, `prediction_length=365`, `context_length=1024`, `num_steps=400`, `eval_steps=25`, `early_stopping_patience=5` (`Train_Val` only), `seed=42`, and `fp16=True` on CUDA.
   - **Signature-Safe & Colab-Resilient Guards:** Filters `extra_kwargs` against live `inspect.signature(Chronos2Pipeline.fit)` and `TrainingArguments.__init__` (`_filter_fit_kwargs()`), protects completed checkpoints against accidental silent overwrite (`overwrite_existing=False`), and auto-detects intermediate `checkpoint-*` folders (`auto_resume=True`) for safe Colab disconnect recovery.
   - Guarantees all 5 monitoring wells (`Netherlands`, `USA`, `Sweden_1`, `Sweden_2`, `Germany`) enter the `Train_Fit` training corpus while `Val_Conformal` and `Test` stay completely untouched (`Interpolated_Points_In_Target = 0`).
   - Saves:
     - `best_lora_checkpoint/` (selected via `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`)
     - `final_lora_adapter/` (`save_pretrained()`)
     - `training_config.json`
     - `training_history.csv` & `validation_history.csv`
     - `execution_log.csv` & `execution_log.json`
     - `gpu_memory_report.json` & `gpu_memory_report.csv`
     - `validation_checks.csv` (`10` checks including `Frozen_Base_Weights_Unchanged`, `Final_Adapter_And_Base_Model_Identified`, `Zero_Test_Predictions_Generated`)
   - Verifies pre- vs. post-fit target weight deltas, frozen non-LoRA base weight invariance (`<= 1e-6`), finite/monotonic `Q10..Q90` outputs, and checkpoint reload equivalence (`reload_max_diff <= 1e-4`).

2. **`notebooks/12_Chronos2_Global_LoRA_Training.ipynb`** (23 cells, Section 14 academic format, Colab T4 GPU metadata):
   - **Cell 1 (`1.1`):** Drive mount + automatic `Groundwater_TSFM_Project` discovery + `nvidia-smi`.
   - **Cell 2 (`1.2`):** Conditional `chronos-forecasting>=2.0`, `peft`, `accelerate` install (`IN_COLAB` only).
   - **Cell 3 (`2.1`):** Five-well `Train_Fit`/`Train_Val` corpus verification (`Interpolated_Points_In_Target == 0`).
   - **Cell 4 (`3.1`):** Live `amazon/chronos-2` & `Chronos2Pipeline.fit` API + `named_modules()` gate.
   - **Cell 5 (`4.1`):** Mandatory 4-step GPU smoke test gate (`6/6 PASS` incl. frozen base check).
   - **Cell 6 (`5.1`):** Safe 5-well Global LoRA training (`overwrite_existing=False`, `auto_resume=True`) writing all outputs to `models/step07/chronos2_global_lora/`.
   - **Cell 7 (`6.1`):** 9-artifact verification, loss curves (`step07c_chronos_lora_loss_curves.png`), pre-test `Train_Val` fan plot (`step07c_chronos_lora_trainval_sample.png`), copies to `presentation/figures/`, and clean stop before test evaluation.

---

## 3. Manual Steps Required in Google Colab (T4 GPU)

1. Ensure `Groundwater_TSFM_Project/` (including updated `src/models/chronos_finetune.py` and `notebooks/12_Chronos2_Global_LoRA_Training.ipynb`) is synced to Google Drive.
2. Open `notebooks/12_Chronos2_Global_LoRA_Training.ipynb` in Google Colab and select **Runtime -> Change runtime type -> T4 GPU**.
3. Run all cells (`Sections 1 -> 6`) sequentially. Confirm `API VERIFICATION GATE PASSED` (`Section 3`) and `4-STEP GPU SMOKE TEST GATE PASSED (5/5)` (`Section 4`) before Section 5 starts full training.
4. Sync `models/step07/chronos2_global_lora/`, `results/logs/step07_chronos_lora_loss_history.csv`, and `results/graphs/step07c_*.png` back to the local workspace so genuine Colab GPU numbers can be appended to this report.

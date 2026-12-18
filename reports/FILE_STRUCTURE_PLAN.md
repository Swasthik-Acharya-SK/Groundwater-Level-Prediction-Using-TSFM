# FILE STRUCTURE PLAN

Target root directory: `C:\Users\Swasthik Acharya\.gemini\antigravity\scratch\Groundwater_TSFM_Project\`

Files will be created **step by step** as each methodology stage is approved and verified (no empty placeholder files).

---

## Proposed Directory & File Mapping

```text
Groundwater_TSFM_Project/
├── README.md                          # Project overview, environment guide (Colab vs VS Code), quickstart
├── requirements.txt                   # Split/annotated local CPU vs Colab GPU dependencies
├── .gitignore                         # Ignore raw/large caches, checkpoints, .ipynb_checkpoints
│
├── config/
│   └── project_config.py              # Single source of truth: wells, leads, STEP, MAX_GAP, MIN_CTX, paths, seeds
│
├── data/
│   ├── raw/                           # Cloned gwmodeling/challenge CSVs & READMEs (read-only, never modified)
│   ├── processed/                     # Standardized daily-grid CSVs + observed/interpolated/spike flags + scalers
│   └── metadata/                      # Well metadata summary, rolling-origin schedule (222 origins), aquifer descriptors
│
├── notebooks/                         # All notebooks adhere strictly to Section 14 academic format & are executed
│   ├── 01_Data_Exploration.ipynb      # Step 1 & Step 3 EDA
│   ├── 02_Data_Preprocessing.ipynb    # Step 2 QC, daily grid, short-gap interpolation, spike flags, scaling
│   ├── 03_Experimental_Design.ipynb   # Step 4 Splits, 222 rolling origins, gap-crossing & ±3d weekly alignment checks
│   ├── 04_Baseline_Models.ipynb       # Step 5 Persistence, Seasonal Naive, DOY Climatology
│   ├── 05_TimesFM_Forecasting.ipynb   # Step 6 TimesFM 2.5 (discrete & continuous quantile head) [Colab GPU]
│   ├── 06_Chronos_Forecasting.ipynb   # Step 6 Chronos zero-shot [Colab GPU]
│   ├── 07_Moirai_Forecasting.ipynb    # Step 6 Moirai zero-shot [Colab GPU]
│   ├── 08_Deep_Learning_Models.ipynb  # Step 7 LSTM, N-HiTS, TFT + TSFM fine-tuning [Colab GPU]
│   └── 09_Evaluation_and_Calibration.ipynb  # Steps 8–10 Unified metrics, PICP/WIS, conformal calibration, plots
│
├── src/                               # Modular Python source (every file uses Section 5 mandatory header)
│   ├── data/
│   │   ├── data_loader.py             # [Both] Load raw heads/heads_full, detect date column, deduplicate
│   │   ├── data_validation.py         # [Both] Gap audit, duplicate check, date-arithmetic & leakage checks
│   │   └── preprocessing.py           # [Both] Replace user stub: daily grid, short-gap interp, IQR flags, scaler
│   ├── features/
│   │   └── aquifer_descriptors.py     # [Both] Seasonal amplitude, trend, inter-annual std, ACF-365, e-fold lag
│   ├── models/
│   │   ├── baselines.py               # [Both] Persistence, Seasonal Naive, DOY Climatology
│   │   ├── timesfm_model.py           # [Colab GPU / Torch] TimesFM 2.5 wrapper (discrete & continuous head)
│   │   ├── chronos_model.py           # [Colab GPU] Chronos wrapper
│   │   ├── moirai_model.py            # [Colab GPU] Moirai wrapper
│   │   └── deep_learning_models.py    # [Colab GPU] LSTM, N-HiTS, TFT quantile models + fine-tuning helpers
│   ├── evaluation/
│   │   ├── point_metrics.py           # [Both] MAE, RMSE, training-only MASE, KGE, exact-lead & ±3d matcher
│   │   ├── interval_metrics.py        # [Both] PICP (80/60/40%), width, WIS, quantile crossing rate
│   │   └── conformal_calibration.py   # [Both] Leak-free chronological conformal interval calibration
│   └── visualization/
│       ├── forecasting_plots.py       # [Both] Raw vs processed, actual vs predicted, interval plots
│       └── comparison_plots.py        # [Both] Horizon curves, model comparison, PICP/WIS reliability plots
│
├── results/
│   ├── predictions/                   # Per-model rolling-origin point & quantile forecast CSV/Parquet files
│   ├── metrics/                       # Step-numbered metric tables (MAE, RMSE, MASE, KGE, PICP, WIS)
│   ├── graphs/                        # Publication-grade figures generated during evaluation
│   ├── tables/                        # Summary & pivot comparison tables (CSV/Markdown)
│   └── logs/                          # Execution logs, library/model versions, hardware diagnostics
│
├── reports/
│   ├── PROJECT_AUDIT.md               # [Created] Initial audit of Phase-1 materials
│   ├── PROJECT_STATUS.md              # [Created] Current status tracker
│   ├── EXISTING_WORK_SUMMARY.md       # [Created] Summary of uploaded PPTX, notebook, and stub
│   ├── METHODOLOGY_COMPLETION_PLAN.md # [Created] Step 1–10 execution roadmap
│   ├── FILE_STRUCTURE_PLAN.md         # [Created] This structure plan
│   ├── methodology.md                 # [To create in Stage 0] Living methodology specification
│   ├── experiment_log.md              # [To create in Stage 0] Chronological log of verified runs
│   └── results_summary.md             # [To create in Step 10] Final verified findings
│
└── presentation/
    └── figures/                       # Clean copies of slide-ready graphs for Phase-2 PPTX & report
```

---

## Preservation Rule for Original Reference Files
- The original uploaded Phase-1 notebook (`ground_water_analysis_Phase_1_(2)_(2).ipynb`) and Phase-1 presentation will **never be overwritten**. Once inside the workspace, they can be archived untouched in a `reference/` subfolder if desired.

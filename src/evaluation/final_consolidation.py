"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: final_consolidation.py

METHODOLOGY STEP:
Step 10 — Final Research Consolidation and Project Completion (Read-Only)

PURPOSE:
Performs the repository-wide Phase 10A artifact inventory, Phase 10B read-only
consolidation of all 10 model configurations across Step 8 and Steps 9A-9D,
and Phase 10E automated reproducibility verification across the completed
project without modifying any upstream datasets, model checkpoints,
predictions, or conformal calibration parameters.

WHY THIS FILE IS REQUIRED:
Steps 0-9D produced modular pipelines across 24 notebooks, source packages,
raw and processed datasets, trained checkpoints, 100+ CSV evaluation tables,
and 60+ 300-DPI research figures. Step 10 requires one deterministic, read-only
audit module that catalogs every artifact, unifies Overall / Horizon-Wise /
Well-Wise results into `reports/Final_Results_Summary.csv`, and validates
end-to-end reproducibility prior to final academic reporting and defense.

STRICT RESTRICTIONS:
- Strictly read-only with respect to Steps 0-9D files and directories.
- Zero model retraining, zero recalibration, zero overwriting of upstream CSVs.
- Deterministic baselines remain explicitly `N/A` for probabilistic metrics.
============================================================
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, ensure_directories
from src.evaluation.unified_evaluation import MODEL_META, MODEL_ORDER, PROBABILISTIC_MODELS


# Superseded or partially executed notebooks retained for audit transparency
LEGACY_NOTEBOOK_NOTES: Dict[str, str] = {
    "04_Experimental_Design.ipynb": (
        "2/6 code cells unexecuted in legacy standalone notebook; "
        "authoritative Step 4 schedule/outputs generated cleanly via "
        "src/evaluation/experimental_design.py and verified by Steps 5-9D."
    ),
    "10_Chronos2_FineTuning.ipynb": (
        "Superseded draft Step 7B-1/7C notebook (5/5 unexecuted); "
        "replaced by executed 07B_Shared_Splits_And_SmokeTests.ipynb, "
        "07C_Chronos2_Global_LoRA.ipynb, and consolidated 07_Step7_FineTuning_Training_And_Audit.ipynb."
    ),
    "12_Chronos2_Global_LoRA_Training.ipynb": (
        "Superseded Colab-sync draft notebook (7/7 unexecuted); "
        "actual RTX 2050 GPU execution captured in executed 07C_Chronos2_Global_LoRA.ipynb "
        "and 07_Step7_FineTuning_Training_And_Audit.ipynb."
    ),
    "06C_Chronos2_ZeroShot.ipynb": (
        "Executed Step 6C mirror copy retained alongside canonical 07_Chronos_ZeroShot.ipynb."
    ),
}

CRITICAL_STEP_FILES: List[str] = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "config/project_config.py",
    "results/tables/step03_aquifer_metadata_categorical.csv",
    "results/tables/step03_aquifer_metadata_numerical.csv",
    "results/tables/step03_hydrological_descriptors.csv",
    "results/tables/step04_origin_schedule.csv",
    "results/tables/step04_origin_summary.csv",
    "results/tables/step04_evaluation_windows.csv",
    "results/tables/step05_baseline_metrics.csv",
    "results/tables/step06_model_comparison.csv",
    "results/tables/step08_overall_metrics.csv",
    "results/tables/step08_horizon_metrics.csv",
    "results/tables/step08_well_metrics.csv",
    "results/tables/step08_unified_test_predictions.csv",
    "results/tables/step08_unified_conformal_predictions.csv",
    "results/tables/step09a_calibration_readiness.csv",
    "results/tables/step09b_calibration_parameters.csv",
    "results/tables/step09b_calibration_strategy_comparison.csv",
    "results/tables/step09c_calibrated_test_predictions.csv",
    "results/tables/step09c_raw_vs_calibrated_metrics.csv",
    "results/tables/step09c_horizon_wise_metrics.csv",
    "results/tables/step09c_well_wise_metrics.csv",
    "results/tables/step09d_overall_research_comparison.csv",
    "results/tables/step09d_coverage_uncertainty_analysis.csv",
    "results/tables/step09d_research_findings.csv",
    "reports/methodology.md",
    "reports/experiment_log.md",
    "reports/PROJECT_STATUS.md",
]


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _infer_step_tag(rel_path: str) -> str:
    """Infer methodology step tag cleanly from a relative workspace path."""
    low = rel_path.lower()
    if low.startswith("data/raw/"):
        return "Step 1 (Raw Data)"
    if low.startswith("data/processed/"):
        return "Step 2 (Processed Data)"
    if low.startswith("models/step07/"):
        return "Step 7 (Model Checkpoints)"
    for token, label in [
        ("step03", "Step 3"),
        ("03_", "Step 3"),
        ("aquifer", "Step 3"),
        ("step04", "Step 4"),
        ("04_", "Step 4"),
        ("experimental_design", "Step 4"),
        ("step05", "Step 5"),
        ("05_", "Step 5"),
        ("baseline", "Step 5"),
        ("step06b", "Step 6B"),
        ("06_timesfm", "Step 6B"),
        ("timesfm", "Step 6B"),
        ("step06c", "Step 6C"),
        ("06c_", "Step 6C"),
        ("07_chronos", "Step 6C"),
        ("chronos_model", "Step 6C"),
        ("step06d", "Step 6D"),
        ("08_moirai", "Step 6D"),
        ("moirai", "Step 6D"),
        ("step06e", "Step 6E"),
        ("step06_", "Step 6"),
        ("09_zeroshot", "Step 6E"),
        ("zeroshot_comparison", "Step 6E"),
        ("step07", "Step 7"),
        ("07a_", "Step 7A"),
        ("07b_", "Step 7B"),
        ("07c_", "Step 7C"),
        ("07d_", "Step 7D"),
        ("07e_", "Step 7E"),
        ("07_step7", "Step 7"),
        ("deep_learning", "Step 7B-2 / 7D"),
        ("chronos_finetune", "Step 7B-1 / 7C"),
        ("finetuning_splits", "Step 7B-1"),
        ("training_audit", "Step 7E"),
        ("10_chronos2", "Step 7B-1 (Draft)"),
        ("11_deep", "Step 7B-2 / 7D"),
        ("12_chronos2", "Step 7C (Draft)"),
        ("step08", "Step 8"),
        ("10_unified", "Step 8"),
        ("unified_evaluation", "Step 8"),
        ("step09a", "Step 9A"),
        ("09a_", "Step 9A"),
        ("calibration_preparation", "Step 9A"),
        ("step09b", "Step 9B"),
        ("09b_", "Step 9B"),
        ("conformal_calibration", "Step 9B"),
        ("step09c", "Step 9C"),
        ("09c_", "Step 9C"),
        ("calibrated_test", "Step 9C"),
        ("step09d", "Step 9D"),
        ("09d_", "Step 9D"),
        ("calibration_analysis", "Step 9D"),
        ("step10", "Step 10"),
        ("10_final", "Step 10"),
        ("final_", "Step 10"),
    ]:
        if token in low:
            return label
    if low.startswith(("config/", "readme.md", "requirements.txt", ".gitignore")):
        return "Stage 0 (Foundation)"
    return "Supporting / General"


def _inspect_notebook(path: Path) -> Tuple[str, str]:
    """Return execution status and detail note for an .ipynb notebook."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        executed = sum(1 for c in code_cells if c.get("execution_count") is not None)
        errors = sum(
            1
            for c in code_cells
            for out in c.get("outputs", [])
            if out.get("output_type") == "error"
        )
        note = LEGACY_NOTEBOOK_NOTES.get(path.name, "")
        if errors > 0:
            status = f"ERROR ({executed}/{len(code_cells)} exec, {errors} err)"
        elif len(code_cells) == 0:
            status = "MARKDOWN_ONLY (0 code cells)"
        elif executed == len(code_cells):
            status = f"EXECUTED_OK ({executed}/{len(code_cells)} code, 0 err)"
        else:
            status = f"UNEXECUTED ({executed}/{len(code_cells)} code, 0 err)"
        meta_note = f"total_cells={len(cells)}; code_cells={len(code_cells)}"
        if note:
            meta_note = f"{meta_note}; {note}"
        return status, meta_note
    except Exception as exc:
        return "PARSE_ERROR", str(exc)


def build_repository_inventory(project_root: Path | str = _PROJECT_ROOT) -> pd.DataFrame:
    """Scan workspace folders (excluding virtualenvs) and catalog every artifact cleanly."""
    root = Path(project_root)
    rows: List[Dict[str, Any]] = []

    top_files = [root / "README.md", root / "requirements.txt", root / ".gitignore"]
    scan_dirs = [
        ("Config", root / "config"),
        ("Source_Code", root / "src"),
        ("Notebooks", root / "notebooks"),
        ("Data", root / "data"),
        ("Models", root / "models"),
        ("Results_Tables", root / "results" / "tables"),
        ("Results_Predictions", root / "results" / "predictions"),
        ("Results_Graphs", root / "results" / "graphs"),
        ("Results_Logs", root / "results" / "logs"),
        ("Reports", root / "reports"),
        ("Presentation", root / "presentation"),
    ]

    def _add_file(category: str, path: Path) -> None:
        if not path.is_file():
            return
        if any(part in {"__pycache__", ".ipynb_checkpoints", ".git", ".envs", ".venv"} for part in path.parts):
            return
        rel = path.relative_to(root).as_posix()
        step_tag = _infer_step_tag(rel)
        size_bytes = path.stat().st_size
        exec_status = "VALID_ARTIFACT"
        note = ""

        if path.suffix.lower() == ".ipynb":
            exec_status, note = _inspect_notebook(path)
        elif category == "Results_Graphs":
            fig_mirror = root / "presentation" / "figures" / path.name
            note = "Mirrored in presentation/figures" if fig_mirror.exists() else "Only in results/graphs"
        elif "step06_chronos_" in path.name:
            note = "Chronos-2 canonical Step 6C mirror (`step06_chronos2_*` also present)"
        elif "step06_chronos2_" in path.name:
            note = "Chronos-2 Step 6C primary export"

        rows.append(
            {
                "Category": category,
                "Methodology_Step": step_tag,
                "Relative_Path": rel,
                "Extension": path.suffix.lower() or "(none)",
                "Size_Bytes": int(size_bytes),
                "Status": exec_status,
                "Audit_Note": note,
            }
        )

    for fp in top_files:
        _add_file("Root_Project", fp)

    for cat, folder in scan_dirs:
        if not folder.exists():
            continue
        for fp in sorted(folder.rglob("*")):
            _add_file(cat, fp)

    inv_df = pd.DataFrame(rows)
    if not inv_df.empty:
        inv_df = inv_df.sort_values(["Category", "Methodology_Step", "Relative_Path"]).reset_index(drop=True)
    return inv_df


def build_final_results_summary(project_root: Path | str = _PROJECT_ROOT) -> pd.DataFrame:
    """
    Consolidate verified Step 8, Step 9C, and Step 9D evaluation tables into
    one canonical read-only dataset covering Overall, Horizon_Wise, and Well_Wise views.
    Deterministic baselines retain NaN (N/A) on probabilistic metrics.
    """
    root = Path(project_root)
    tdir = root / "results" / "tables"

    s8_overall = pd.read_csv(tdir / "step08_overall_metrics.csv")
    s8_horizon = pd.read_csv(tdir / "step08_horizon_metrics.csv")
    s8_well = pd.read_csv(tdir / "step08_well_metrics.csv")

    s9c_overall = pd.read_csv(tdir / "step09c_raw_vs_calibrated_metrics.csv")
    s9c_horizon = pd.read_csv(tdir / "step09c_horizon_wise_metrics.csv")
    s9c_well = pd.read_csv(tdir / "step09c_well_wise_metrics.csv")

    s9d_overall = pd.read_csv(tdir / "step09d_overall_research_comparison.csv")
    s9d_boot = pd.read_csv(tdir / "step09d_coverage_uncertainty_analysis.csv")

    records: List[Dict[str, Any]] = []

    # 1. Overall section (all 10 models, n=1105)
    s9d_map = s9d_overall.set_index("Model").to_dict(orient="index")
    boot_map = s9d_boot.set_index("Model").to_dict(orient="index")
    for _, row in s8_overall.iterrows():
        m = row["Model"]
        r9d = s9d_map.get(m, {})
        rb = boot_map.get(m, {})
        is_prob = bool(row["Is_Probabilistic"])
        records.append(
            {
                "Aggregation_Scope": "Overall",
                "Horizon_Days": "ALL",
                "Well": "ALL",
                "Model": m,
                "Family": row["Family"],
                "Is_Probabilistic": is_prob,
                "Samples": int(row["Samples"]),
                "MAE_m": float(row["MAE"]),
                "RMSE_m": float(row["RMSE"]),
                "MASE": float(row["MASE"]),
                "Well_or_MeanWell_KGE": float(row["Mean_Well_KGE"]),
                "Pooled_KGE": float(row["Pooled_KGE"]),
                "Beats_Best_Baseline_WellHorizon_Count": int(row["Beats_Best_Baseline_WellHorizon_RMSE_Count"]),
                "WIS_Raw_m": float(r9d["WIS_Raw"]) if is_prob else np.nan,
                "WIS_Cal_m": float(r9d["WIS_Cal"]) if is_prob else np.nan,
                "Delta_WIS_Pct": float(r9d["WIS_Pct_Change"]) if is_prob else np.nan,
                "PICP_80_Raw_Pct": float(r9d["PICP_80_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_80_Cal_Pct": float(r9d["PICP_80_Cal"]) * 100.0 if is_prob else np.nan,
                "Delta_PICP_80_pp": float(r9d["Delta_PICP_80_pp"]) if is_prob else np.nan,
                "PICP_60_Raw_Pct": float(r9d["PICP_60_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_60_Cal_Pct": float(r9d["PICP_60_Cal"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Raw_Pct": float(r9d["PICP_40_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Cal_Pct": float(r9d["PICP_40_Cal"]) * 100.0 if is_prob else np.nan,
                "Mean_Width_80_Raw_m": float(r9d["Mean_Width_80_Raw"]) if is_prob else np.nan,
                "Mean_Width_80_Cal_m": float(r9d["Mean_Width_80_Cal"]) if is_prob else np.nan,
                "PICP_80_Cal_BlockCI95_Lo_Pct": float(rb["PICP_80_Cal_CI95_Lo"]) if is_prob else np.nan,
                "PICP_80_Cal_BlockCI95_Hi_Pct": float(rb["PICP_80_Cal_CI95_Hi"]) if is_prob else np.nan,
                "Nominal_80_Inside_BlockCI95": rb.get("Nominal_80_Inside_BlockCI95", "N/A") if is_prob else "N/A",
                "Calibration_Status_80": r9d.get("Calibration_Flag_80", "N/A") if is_prob else "N/A",
                "Rank_MAE": int(r9d["Rank_MAE"]) if pd.notna(r9d.get("Rank_MAE")) else np.nan,
                "Rank_RMSE": int(r9d["Rank_RMSE"]) if pd.notna(r9d.get("Rank_RMSE")) else np.nan,
                "Rank_MASE": int(r9d["Rank_MASE"]) if pd.notna(r9d.get("Rank_MASE")) else np.nan,
                "Rank_KGE": int(r9d["Rank_Mean_Well_KGE"]) if pd.notna(r9d.get("Rank_Mean_Well_KGE")) else np.nan,
                "Rank_WIS": int(r9d["Rank_WIS_Probabilistic_Only"]) if is_prob else np.nan,
            }
        )

    # 2. Horizon_Wise section (10 models x 5 horizons = 50 rows)
    s9c_h_map = s9c_horizon.set_index(["Model", "Horizon"]).to_dict(orient="index")
    for _, row in s8_horizon.iterrows():
        m = row["Model"]
        h = int(row["Horizon"])
        is_prob = m in PROBABILISTIC_MODELS
        r9 = s9c_h_map.get((m, h), {})
        records.append(
            {
                "Aggregation_Scope": "Horizon_Wise",
                "Horizon_Days": h,
                "Well": "ALL",
                "Model": m,
                "Family": row["Family"],
                "Is_Probabilistic": is_prob,
                "Samples": int(row["Samples"]),
                "MAE_m": float(row["MAE"]),
                "RMSE_m": float(row["RMSE"]),
                "MASE": float(row["MASE"]),
                "Well_or_MeanWell_KGE": float(row["Mean_Well_KGE"]),
                "Pooled_KGE": float(row["Pooled_KGE"]),
                "Beats_Best_Baseline_WellHorizon_Count": np.nan,
                "WIS_Raw_m": float(r9["WIS_Raw"]) if is_prob else np.nan,
                "WIS_Cal_m": float(r9["WIS_Cal"]) if is_prob else np.nan,
                "Delta_WIS_Pct": float(r9["WIS_Pct_Change"]) if is_prob else np.nan,
                "PICP_80_Raw_Pct": float(r9["PICP_80_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_80_Cal_Pct": float(r9["PICP_80_Cal"]) * 100.0 if is_prob else np.nan,
                "Delta_PICP_80_pp": float(r9["Delta_PICP_80_pp"]) if is_prob else np.nan,
                "PICP_60_Raw_Pct": float(r9["PICP_60_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_60_Cal_Pct": float(r9["PICP_60_Cal"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Raw_Pct": float(r9["PICP_40_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Cal_Pct": float(r9["PICP_40_Cal"]) * 100.0 if is_prob else np.nan,
                "Mean_Width_80_Raw_m": float(r9["Mean_Width_80_Raw"]) if is_prob else np.nan,
                "Mean_Width_80_Cal_m": float(r9["Mean_Width_80_Cal"]) if is_prob else np.nan,
                "PICP_80_Cal_BlockCI95_Lo_Pct": np.nan,
                "PICP_80_Cal_BlockCI95_Hi_Pct": np.nan,
                "Nominal_80_Inside_BlockCI95": "N/A",
                "Calibration_Status_80": r9.get("Calibration_Flag_80", "N/A") if is_prob else "N/A",
                "Rank_MAE": np.nan,
                "Rank_RMSE": np.nan,
                "Rank_MASE": np.nan,
                "Rank_KGE": np.nan,
                "Rank_WIS": np.nan,
            }
        )

    # 3. Well_Wise section (10 models x 5 wells = 50 rows)
    s9c_w_map = s9c_well.set_index(["Model", "Well"]).to_dict(orient="index")
    for _, row in s8_well.iterrows():
        m = row["Model"]
        w = row["Well"]
        is_prob = m in PROBABILISTIC_MODELS
        r9 = s9c_w_map.get((m, w), {})
        records.append(
            {
                "Aggregation_Scope": "Well_Wise",
                "Horizon_Days": "ALL",
                "Well": w,
                "Model": m,
                "Family": row["Family"],
                "Is_Probabilistic": is_prob,
                "Samples": int(row["Samples"]),
                "MAE_m": float(row["MAE"]),
                "RMSE_m": float(row["RMSE"]),
                "MASE": float(row["MASE"]),
                "Well_or_MeanWell_KGE": float(row["KGE"]),
                "Pooled_KGE": np.nan,
                "Beats_Best_Baseline_WellHorizon_Count": np.nan,
                "WIS_Raw_m": float(r9["WIS_Raw"]) if is_prob else np.nan,
                "WIS_Cal_m": float(r9["WIS_Cal"]) if is_prob else np.nan,
                "Delta_WIS_Pct": float(r9["WIS_Pct_Change"]) if is_prob else np.nan,
                "PICP_80_Raw_Pct": float(r9["PICP_80_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_80_Cal_Pct": float(r9["PICP_80_Cal"]) * 100.0 if is_prob else np.nan,
                "Delta_PICP_80_pp": float(r9["Delta_PICP_80_pp"]) if is_prob else np.nan,
                "PICP_60_Raw_Pct": float(r9["PICP_60_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_60_Cal_Pct": float(r9["PICP_60_Cal"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Raw_Pct": float(r9["PICP_40_Raw"]) * 100.0 if is_prob else np.nan,
                "PICP_40_Cal_Pct": float(r9["PICP_40_Cal"]) * 100.0 if is_prob else np.nan,
                "Mean_Width_80_Raw_m": float(r9["Mean_Width_80_Raw"]) if is_prob else np.nan,
                "Mean_Width_80_Cal_m": float(r9["Mean_Width_80_Cal"]) if is_prob else np.nan,
                "PICP_80_Cal_BlockCI95_Lo_Pct": np.nan,
                "PICP_80_Cal_BlockCI95_Hi_Pct": np.nan,
                "Nominal_80_Inside_BlockCI95": "N/A",
                "Calibration_Status_80": r9.get("Calibration_Flag_80", "N/A") if is_prob else "N/A",
                "Rank_MAE": np.nan,
                "Rank_RMSE": np.nan,
                "Rank_MASE": np.nan,
                "Rank_KGE": np.nan,
                "Rank_WIS": np.nan,
            }
        )

    out_df = pd.DataFrame(records)
    return out_df


def run_final_reproducibility_audit(
    project_root: Path | str = _PROJECT_ROOT,
    inventory_df: Optional[pd.DataFrame] = None,
    summary_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute read-only end-to-end reproducibility checks spanning Steps 0-9D.
    """
    root = Path(project_root)
    if inventory_df is None:
        inventory_df = build_repository_inventory(root)
    if summary_df is None:
        summary_df = build_final_results_summary(root)

    checks: List[Dict[str, str]] = []

    def _rec(name: str, status: str, actual: Any, expected: Any, note: str) -> None:
        checks.append(
            {
                "Check_Name": name,
                "Status": status,
                "Actual": str(actual),
                "Expected": str(expected),
                "Notes": note,
            }
        )

    # 1. Critical Step 0-9D files
    missing_critical = [rel for rel in CRITICAL_STEP_FILES if not (root / rel).exists()]
    _rec(
        "Critical_Artifacts_Present",
        "PASS" if len(missing_critical) == 0 else "FAIL",
        f"{len(CRITICAL_STEP_FILES) - len(missing_critical)}/{len(CRITICAL_STEP_FILES)}",
        f"{len(CRITICAL_STEP_FILES)}/{len(CRITICAL_STEP_FILES)}",
        "Missing: " + (", ".join(missing_critical) if missing_critical else "none"),
    )

    # 2. Five benchmark raw & processed well datasets
    raw_ok = all((root / "data" / "raw" / "challenge" / "data" / w / "heads.csv").exists() for w in DATA_CONFIG.wells)
    proc_ok = all((root / "data" / "processed" / f"{w}_full_processed.csv").exists() for w in DATA_CONFIG.wells)
    _rec(
        "Five_Well_Datasets_Intact",
        "PASS" if (raw_ok and proc_ok) else "FAIL",
        f"raw={raw_ok}, processed={proc_ok}",
        "raw=True, processed=True",
        f"Wells verified: {list(DATA_CONFIG.wells)}",
    )

    # 3. Four Step 7 model checkpoints
    ckpt_dirs = [
        "models/step07/quantile_lstm/best_checkpoint.pt",
        "models/step07/quantile_nhits/best_checkpoint.pt",
        "models/step07/quantile_tft/best_checkpoint.pt",
        "models/step07/chronos2_global_lora/best_lora_checkpoint",
    ]
    ckpt_present = sum(1 for rel in ckpt_dirs if (root / rel).exists())
    _rec(
        "All_Four_Trained_Checkpoints_Present",
        "PASS" if ckpt_present == 4 else "FAIL",
        f"{ckpt_present}/4",
        "4/4",
        "QuantileLSTM, QuantileNHiTS, QuantileTFT, Chronos-2 Global LoRA",
    )

    # 4. Step 4 origin counts & Test targets
    sched = pd.read_csv(root / "results" / "tables" / "step04_origin_schedule.csv")
    test_origins = int(((sched["Evaluation_Split"] == "Test") & (sched["Status"] == "VALID")).sum())
    cal_origins_sched = int((sched["Evaluation_Split"] == "Conformal_Calibration").sum())
    s8_test = pd.read_csv(root / "results" / "tables" / "step08_unified_test_predictions.csv")
    s9c_test = pd.read_csv(root / "results" / "tables" / "step09c_calibrated_test_predictions.csv")
    _rec(
        "Step4_Rolling_Origin_Count",
        "PASS" if (test_origins == 222 and cal_origins_sched == 123) else "FAIL",
        f"Test={test_origins}, Cal_Sched={cal_origins_sched}",
        "Test=222, Cal_Sched=123",
        "Verified against step04_origin_schedule.csv",
    )
    _rec(
        "Step8_Ten_Model_Test_Target_Parity",
        "PASS" if (len(s8_test) == 11050 and s8_test["Model"].nunique() == 10) else "FAIL",
        f"rows={len(s8_test)}, models={s8_test['Model'].nunique()}",
        "rows=11050, models=10",
        "10 models x 1,105 identical observed Test slots",
    )
    _rec(
        "Step9C_Calibrated_Test_Row_Parity",
        "PASS" if (len(s9c_test) == 7735 and s9c_test["Model"].nunique() == 7) else "FAIL",
        f"rows={len(s9c_test)}, models={s9c_test['Model'].nunique()}",
        "rows=7735, models=7",
        "7 probabilistic models x 1,105 identical observed Test slots",
    )

    # 5. Zero quantile crossing and zero point-forecast drift
    q_cols = ["Q10_Cal", "Q20_Cal", "Q30_Cal", "Q40_Cal", "Q50_Cal", "Q60_Cal", "Q70_Cal", "Q80_Cal", "Q90_Cal"]
    q_mat = s9c_test[q_cols].to_numpy(dtype=float)
    cross_count = int(np.sum(np.diff(q_mat, axis=1) < -1e-10))
    raw_vs_cal = pd.read_csv(root / "results" / "tables" / "step09c_raw_vs_calibrated_metrics.csv")
    max_pt_diff = float(raw_vs_cal["Point_Invariance_Max_Diff"].dropna().max())
    _rec(
        "Calibrated_Quantile_Monotonicity_And_Point_Invariance",
        "PASS" if (cross_count == 0 and max_pt_diff <= 1e-12) else "FAIL",
        f"crossings={cross_count}, max_pt_diff={max_pt_diff:.2e}",
        "crossings=0, max_pt_diff<=1e-12",
        "CQR point-forecast invariance and Chernozhukov rearrangement monotonicity",
    )

    # 6. Notebook execution audit across workspace
    nb_inv = inventory_df[inventory_df["Category"] == "Notebooks"]
    err_nbs = nb_inv[nb_inv["Status"].str.startswith("ERROR")]["Relative_Path"].tolist()
    unexec_nbs = nb_inv[nb_inv["Status"].str.startswith("UNEXECUTED")]["Relative_Path"].tolist()
    _rec(
        "Notebook_Zero_Error_Audit",
        "PASS" if len(err_nbs) == 0 else "FAIL",
        f"{len(nb_inv) - len(err_nbs)}/{len(nb_inv)} error-free ({len(unexec_nbs)} legacy/superseded unexec)",
        f"{len(nb_inv)}/{len(nb_inv)} error-free",
        "Unexecuted legacy/superseded: " + (", ".join(unexec_nbs) if unexec_nbs else "none"),
    )

    # 7. Consolidated summary completeness
    scope_counts = summary_df["Aggregation_Scope"].value_counts().to_dict() if not summary_df.empty else {}
    ok_sum = (scope_counts.get("Overall") == 10 and scope_counts.get("Horizon_Wise") == 50 and scope_counts.get("Well_Wise") == 50)
    _rec(
        "Final_Results_Summary_Shape",
        "PASS" if ok_sum else "FAIL",
        str(scope_counts),
        "{'Overall': 10, 'Horizon_Wise': 50, 'Well_Wise': 50}",
        "Deterministic baselines keep N/A (NaN) on probabilistic metrics",
    )

    # 8. Deterministic baselines remain N/A on probabilistic metrics
    det_rows = summary_df[~summary_df["Is_Probabilistic"]]
    det_clean = bool(det_rows["WIS_Cal_m"].isna().all() and (det_rows["Calibration_Status_80"] == "N/A").all())
    _rec(
        "Deterministic_Baselines_NA_Preserved",
        "PASS" if det_clean else "FAIL",
        f"na_clean={det_clean}",
        "na_clean=True",
        "Persistence, Seasonal Naive, DOY Climatology explicitly N/A for conformal calibration",
    )

    # 9. Graph mirror check
    graphs_dir = root / "results" / "graphs"
    figs_dir = root / "presentation" / "figures"
    graph_names = {p.name for p in graphs_dir.glob("*.png")} if graphs_dir.exists() else set()
    fig_names = {p.name for p in figs_dir.glob("*.png")} if figs_dir.exists() else set()
    unmirrored = sorted(graph_names - fig_names)
    _rec(
        "Research_Figure_Mirror_Coverage",
        "WARN" if unmirrored else "PASS",
        f"results/graphs={len(graph_names)}, presentation/figures={len(fig_names)}",
        "All step figures mirrored",
        "Unmirrored in presentation/figures: " + (", ".join(unmirrored) if unmirrored else "none"),
    )

    # 10. Read-only upstream check logs from Step 9D present & passing
    s9d_checks = pd.read_csv(root / "results" / "tables" / "step09d_validation_checks.csv")
    s9d_fails = int((s9d_checks["Status"] == "FAIL").sum()) if "Status" in s9d_checks.columns else -1
    _rec(
        "Upstream_Step9D_Integrity",
        "PASS" if s9d_fails == 0 else "FAIL",
        f"Step9D fails={s9d_fails}",
        "Step9D fails=0",
        "Step 9D upstream SHA-256 verification status preserved",
    )

    checks_df = pd.DataFrame(checks)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_artifacts": int(len(inventory_df)),
        "notebooks_total": int(len(nb_inv)),
        "notebooks_error_free": int(len(nb_inv) - len(err_nbs)),
        "notebooks_unexecuted_legacy": unexec_nbs,
        "checks_pass": int((checks_df["Status"] == "PASS").sum()),
        "checks_warn": int((checks_df["Status"] == "WARN").sum()),
        "checks_fail": int((checks_df["Status"] == "FAIL").sum()),
        "step08_overall_sha256": _sha256_file(root / "results" / "tables" / "step08_overall_metrics.csv"),
        "step09c_raw_vs_cal_sha256": _sha256_file(root / "results" / "tables" / "step09c_raw_vs_calibrated_metrics.csv"),
        "step09d_overall_sha256": _sha256_file(root / "results" / "tables" / "step09d_overall_research_comparison.csv"),
    }
    return checks_df, meta


def run_step10_consolidation(project_root: Path | str = _PROJECT_ROOT) -> Dict[str, Any]:
    """Run Phases 10A, 10B, and 10E read-only consolidation and export Step 10 tables."""
    root = Path(project_root)
    ensure_directories([root / "reports", root / "results" / "tables", root / "presentation"])

    inv_df = build_repository_inventory(root)
    summary_df = build_final_results_summary(root)
    checks_df, meta = run_final_reproducibility_audit(root, inv_df, summary_df)

    inv_path = root / "reports" / "Final_Artifact_Inventory.csv"
    sum_path = root / "reports" / "Final_Results_Summary.csv"
    chk_path = root / "results" / "tables" / "step10_final_validation_checks.csv"
    log_path = root / "results" / "tables" / "step10_execution_log.csv"

    inv_df.to_csv(inv_path, index=False)
    summary_df.to_csv(sum_path, index=False)
    checks_df.to_csv(chk_path, index=False)

    log_df = pd.DataFrame(
        [
            {
                "Timestamp_UTC": meta["timestamp_utc"],
                "Total_Artifacts_Inventoried": meta["total_artifacts"],
                "Notebooks_Total": meta["notebooks_total"],
                "Notebooks_Error_Free": meta["notebooks_error_free"],
                "Summary_Rows": int(len(summary_df)),
                "Checks_Pass": meta["checks_pass"],
                "Checks_Warn": meta["checks_warn"],
                "Checks_Fail": meta["checks_fail"],
                "Step08_Overall_SHA256": meta["step08_overall_sha256"],
                "Step09C_RawVsCal_SHA256": meta["step09c_raw_vs_cal_sha256"],
                "Step09D_Overall_SHA256": meta["step09d_overall_sha256"],
            }
        ]
    )
    log_df.to_csv(log_path, index=False)

    return {
        "inventory_df": inv_df,
        "summary_df": summary_df,
        "checks_df": checks_df,
        "meta": meta,
        "paths": {
            "inventory": str(inv_path),
            "summary": str(sum_path),
            "checks": str(chk_path),
            "log": str(log_path),
        },
    }


if __name__ == "__main__":
    res = run_step10_consolidation(_PROJECT_ROOT)
    print(f"Step 10 Consolidation Complete: {res['meta']['checks_pass']} PASS / {res['meta']['checks_warn']} WARN / {res['meta']['checks_fail']} FAIL")
    print(res["checks_df"].to_string(index=False))

"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: calibrated_test_evaluation.py

METHODOLOGY STEP:
Step 9C — Independent Calibrated Test Evaluation

PURPOSE:
Evaluates strictly out-of-sample whether the frozen `Horizon_Wise` Conformalized
Quantile Regression (CQR) calibration parameters fitted in Step 9B improve
prediction-interval calibration, interval sharpness, and Weighted Interval Score
(WIS) on the untouched Step 8 Test dataset (`1,105` genuine observed targets
per model across `222` rolling origins and five benchmark wells).

WHY THIS FILE IS REQUIRED:
Step 9B demonstrated finite-sample CQR behavior inside the `Conformal_Calibration`
split without touching held-out `Test` observations. Step 9C provides the true
out-of-sample verification: loading frozen Step 9B `Horizon_Wise` parameters,
applying them to defensive copies of raw Test predictions (`7` probabilistic
models = `7,735` rows; `3` deterministic baselines kept explicitly `N/A`),
confirming exact point-metric invariance (`MAE`, `RMSE`, `MASE`, `Mean_Well_KGE`),
and honestly reporting residual undercoverage or overcoverage across models,
horizons, and wells without ever refitting parameters on Test data.

INPUTS (STRICTLY READ-ONLY):
- `results/tables/step09b_calibration_parameters.csv` (frozen `Horizon_Wise` shifts)
- `results/tables/step08_unified_test_predictions.csv` (untouched raw Test forecasts)
- Training-only MASE denominators from `src.evaluation.point_metrics`

OUTPUTS:
- `results/tables/step09c_calibrated_test_predictions.csv` (`7,735` calibrated Test rows)
- `results/tables/step09c_raw_vs_calibrated_metrics.csv` (Overall `10`-model comparison)
- `results/tables/step09c_horizon_wise_metrics.csv` (`7` models x `5` horizons)
- `results/tables/step09c_well_wise_metrics.csv` (`7` models x `5` wells)
- `results/tables/step09c_calibration_validation_checks.csv`
- `results/tables/step09c_execution_log.csv`
- 300-DPI comparison figures in `results/graphs/` & `presentation/figures/`

STRICT RESTRICTIONS:
- Zero refitting or modification of Step 9B parameters.
- Zero calculation of new conformal nonconformity scores from Test targets.
- Zero strategy selection using Test outcomes (primary = frozen `Horizon_Wise`).
- Zero edits to Steps 4–9B files or model checkpoints.
============================================================
"""

from __future__ import annotations

import hashlib
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, PATHS, ensure_directories
from src.calibration.conformal_calibration import (
    PRIMARY_STRATEGY,
    apply_cqr_to_predictions_copy,
)
from src.evaluation.experimental_design import load_processed_well_pair
from src.evaluation.point_metrics import (
    compute_kge_components,
    compute_mae,
    compute_mase,
    compute_rmse,
    compute_training_mase_denominator,
)
from src.evaluation.tsfm_evaluation import QUANTILE_COLUMNS
from src.evaluation.unified_evaluation import (
    CANONICAL_MODELS,
    MODEL_META,
    MODEL_ORDER,
    PROBABILISTIC_MODELS,
)
from src.evaluation.zeroshot_comparison import compute_wis_array


# ============================================================
# 1. CALIBRATION COVERAGE CLASSIFICATION & GROUP METRICS
# ============================================================

def _classify_coverage(picp: float, nominal: float, tol: float = 0.05) -> str:
    """Classify empirical PICP objectively relative to nominal target +/- tol."""
    if not np.isfinite(picp):
        return "N/A"
    if picp < nominal - tol:
        return "UNDERCOVERING"
    if picp > nominal + tol:
        return "OVERCOVERING"
    return "NEAR_NOMINAL"


def _compute_group_raw_vs_cal_row(
    grp: pd.DataFrame,
    mase_denominators: Dict[str, float],
    scope: str,
    model_name: str,
    well_label: str = "ALL",
    horizon_label: Any = np.nan,
    mean_well_kge_raw: float = np.nan,
    mean_well_kge_cal: float = np.nan,
) -> dict:
    """Compute raw vs calibrated point and probabilistic metrics for one group."""
    actual = grp["Actual"].to_numpy(dtype=float)
    pred_raw = grp["Prediction"].to_numpy(dtype=float)
    pred_cal = grp["Q50_Cal"].to_numpy(dtype=float)

    mae_raw = compute_mae(actual, pred_raw)
    rmse_raw = compute_rmse(actual, pred_raw)
    mae_cal = compute_mae(actual, pred_cal)
    rmse_cal = compute_rmse(actual, pred_cal)

    if well_label != "ALL":
        mase_raw = compute_mase(actual, pred_raw, mase_denominators[well_label])
        mase_cal = compute_mase(actual, pred_cal, mase_denominators[well_label])
    else:
        mase_raw = float(
            np.mean([abs(float(a) - float(p)) / mase_denominators[w] for w, a, p in zip(grp["Well"], actual, pred_raw)])
        )
        mase_cal = float(
            np.mean([abs(float(a) - float(p)) / mase_denominators[w] for w, a, p in zip(grp["Well"], actual, pred_cal)])
        )

    pkge_raw, _, _, _ = compute_kge_components(actual, pred_raw)
    pkge_cal, _, _, _ = compute_kge_components(actual, pred_cal)
    if well_label != "ALL":
        mw_kge_raw = pkge_raw
        mw_kge_cal = pkge_cal
    else:
        mw_kge_raw = mean_well_kge_raw
        mw_kge_cal = mean_well_kge_cal

    wis_raw = float(
        np.mean(
            compute_wis_array(
                actual,
                grp["Q10_Raw"],
                grp["Q20_Raw"],
                grp["Q30_Raw"],
                grp["Q50_Raw"],
                grp["Q70_Raw"],
                grp["Q80_Raw"],
                grp["Q90_Raw"],
            )
        )
    )
    wis_cal = float(
        np.mean(
            compute_wis_array(
                actual,
                grp["Q10_Cal"],
                grp["Q20_Cal"],
                grp["Q30_Cal"],
                grp["Q50_Cal"],
                grp["Q70_Cal"],
                grp["Q80_Cal"],
                grp["Q90_Cal"],
            )
        )
    )

    cov80_raw = float(((actual >= grp["Q10_Raw"]) & (actual <= grp["Q90_Raw"])).mean())
    cov60_raw = float(((actual >= grp["Q20_Raw"]) & (actual <= grp["Q80_Raw"])).mean())
    cov40_raw = float(((actual >= grp["Q30_Raw"]) & (actual <= grp["Q70_Raw"])).mean())

    cov80_cal = float(grp["Covered_80_Cal"].mean())
    cov60_cal = float(grp["Covered_60_Cal"].mean())
    cov40_cal = float(grp["Covered_40_Cal"].mean())

    w80_raw = float((grp["Q90_Raw"] - grp["Q10_Raw"]).mean())
    w60_raw = float((grp["Q80_Raw"] - grp["Q20_Raw"]).mean())
    w40_raw = float((grp["Q70_Raw"] - grp["Q30_Raw"]).mean())

    w80_cal = float(grp["IW_80_Cal"].mean())
    w60_cal = float((grp["Q80_Cal"] - grp["Q20_Cal"]).mean())
    w40_cal = float((grp["Q70_Cal"] - grp["Q30_Cal"]).mean())

    raw_q9 = grp[[f"{c}_Raw" for c in QUANTILE_COLUMNS]].to_numpy(dtype=float)
    raw_cross_rate = float(np.any(np.diff(raw_q9, axis=1) < -1e-6, axis=1).mean())
    post_cross_rate = float(grp["Post_Mono_Crossing"].mean())

    mace_raw = float(np.mean([abs(cov80_raw - 0.80), abs(cov60_raw - 0.60), abs(cov40_raw - 0.40)]))
    mace_cal = float(np.mean([abs(cov80_cal - 0.80), abs(cov60_cal - 0.60), abs(cov40_cal - 0.40)]))

    return {
        "Scope": scope,
        "Model": model_name,
        "Family": MODEL_META[model_name]["Family"],
        "Is_Probabilistic": True,
        "Strategy": PRIMARY_STRATEGY,
        "Well": well_label,
        "Horizon": horizon_label,
        "Samples": int(len(grp)),
        "MAE_Raw": mae_raw,
        "MAE_Cal": mae_cal,
        "RMSE_Raw": rmse_raw,
        "RMSE_Cal": rmse_cal,
        "MASE_Raw": mase_raw,
        "MASE_Cal": mase_cal,
        "Pooled_KGE_Raw": pkge_raw,
        "Pooled_KGE_Cal": pkge_cal,
        "Mean_Well_KGE_Raw": mw_kge_raw,
        "Mean_Well_KGE_Cal": mw_kge_cal,
        "Point_Invariance_Max_Diff": float(np.max(np.abs(pred_cal - pred_raw))),
        "WIS_Raw": wis_raw,
        "WIS_Cal": wis_cal,
        "Delta_WIS": wis_cal - wis_raw,
        "WIS_Pct_Change": round(100.0 * (wis_cal - wis_raw) / wis_raw, 2) if wis_raw > 0 else np.nan,
        "PICP_80_Raw": cov80_raw,
        "PICP_80_Cal": cov80_cal,
        "Delta_PICP_80_pp": (cov80_cal - cov80_raw) * 100.0,
        "Cov80_Error_Cal_pp": (cov80_cal - 0.80) * 100.0,
        "PICP_60_Raw": cov60_raw,
        "PICP_60_Cal": cov60_cal,
        "Delta_PICP_60_pp": (cov60_cal - cov60_raw) * 100.0,
        "PICP_40_Raw": cov40_raw,
        "PICP_40_Cal": cov40_cal,
        "Delta_PICP_40_pp": (cov40_cal - cov40_raw) * 100.0,
        "MACE_Raw_pp": mace_raw * 100.0,
        "MACE_Cal_pp": mace_cal * 100.0,
        "Mean_Width_80_Raw": w80_raw,
        "Mean_Width_80_Cal": w80_cal,
        "Delta_Width_80_m": w80_cal - w80_raw,
        "Mean_Width_60_Raw": w60_raw,
        "Mean_Width_60_Cal": w60_cal,
        "Mean_Width_40_Raw": w40_raw,
        "Mean_Width_40_Cal": w40_cal,
        "Quantile_Crossing_Rate_Raw": raw_cross_rate,
        "Quantile_Crossing_Rate_Cal": post_cross_rate,
        "Pre_Mono_Crossing_Count_Cal": int(grp["Pre_Mono_Crossing_7"].sum()),
        "Calibration_Flag_80": _classify_coverage(cov80_cal, 0.80, tol=0.05),
        "Calibration_Flag_60": _classify_coverage(cov60_cal, 0.60, tol=0.05),
        "Calibration_Flag_40": _classify_coverage(cov40_cal, 0.40, tol=0.05),
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# ============================================================
# 2. END-TO-END STEP 9C ORCHESTRATOR & VISUALIZATIONS
# ============================================================

def run_step09c_calibrated_test_evaluation(
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate frozen Step 9B `Horizon_Wise` conformal adjustments on the untouched
    Step 8 independent Test dataset (`1,105` observed targets per model).
    """
    ensure_directories([PATHS.results_tables, PATHS.results_graphs, PATHS.presentation_figures])
    started_utc = datetime.now(timezone.utc).isoformat()

    params_path = PATHS.results_tables / "step09b_calibration_parameters.csv"
    raw_test_path = PATHS.results_tables / "step08_unified_test_predictions.csv"
    if not params_path.exists() or not raw_test_path.exists():
        raise FileNotFoundError("Missing frozen Step 9B parameters or Step 8 Test predictions!")

    params_sha_before = _file_sha256(params_path)
    raw_test_sha_before = _file_sha256(raw_test_path)

    params_df = pd.read_csv(params_path)
    raw_test_all = pd.read_csv(raw_test_path)

    # Split probabilistic models (7 x 1,105 = 7,735) vs deterministic baselines (3 x 1,105 = 3,315)
    raw_prob_test = raw_test_all[raw_test_all["Model"].isin(PROBABILISTIC_MODELS)].copy(deep=True)
    raw_base_test = raw_test_all[~raw_test_all["Model"].isin(PROBABILISTIC_MODELS)].copy(deep=True)

    # Apply frozen Horizon_Wise parameters strictly to a defensive copy (ZERO refitting)
    cal_test_df, mono_diag = apply_cqr_to_predictions_copy(
        raw_df=raw_prob_test,
        params_df=params_df,
        strategy_name=PRIMARY_STRATEGY,
    )

    # Compute training-only MASE denominators strictly from calibration processed files
    mase_denominators: Dict[str, float] = {}
    for w in DATA_CONFIG.wells:
        cal_df, _ = load_processed_well_pair(w)
        mase_denominators[w] = compute_training_mase_denominator(cal_df, w)

    # Build Well-Wise (35 rows), Horizon-Wise (35 rows), and Overall (7 prob + 3 N/A baselines = 10 rows)
    well_rows: List[dict] = []
    for (m, w), grp in cal_test_df.groupby(["Model", "Well"], sort=True):
        well_rows.append(
            _compute_group_raw_vs_cal_row(
                grp=grp,
                mase_denominators=mase_denominators,
                scope="Well_Wise",
                model_name=str(m),
                well_label=str(w),
                horizon_label=np.nan,
            )
        )
    well_df = pd.DataFrame(well_rows)

    horizon_rows: List[dict] = []
    for (m, h), grp in cal_test_df.groupby(["Model", "Horizon"], sort=True):
        # Compute mean well-wise KGE within horizon h
        wk_raw = []
        wk_cal = []
        for _, wg in grp.groupby("Well"):
            kr, _, _, _ = compute_kge_components(wg["Actual"], wg["Prediction"])
            kc, _, _, _ = compute_kge_components(wg["Actual"], wg["Q50_Cal"])
            wk_raw.append(kr)
            wk_cal.append(kc)
        horizon_rows.append(
            _compute_group_raw_vs_cal_row(
                grp=grp,
                mase_denominators=mase_denominators,
                scope="Horizon_Wise",
                model_name=str(m),
                well_label="ALL",
                horizon_label=int(h),
                mean_well_kge_raw=float(np.nanmean(wk_raw)),
                mean_well_kge_cal=float(np.nanmean(wk_cal)),
            )
        )
    horizon_df = pd.DataFrame(horizon_rows)

    overall_rows: List[dict] = []
    # Deterministic baselines explicitly listed with exact Step 8 point accuracy & N/A intervals
    for bname in ("Persistence", "Seasonal Naive", "Day-of-Year Climatology"):
        bgrp = raw_base_test[raw_base_test["Model"] == bname]
        act = bgrp["Actual"].to_numpy(dtype=float)
        prd = bgrp["Prediction"].to_numpy(dtype=float)
        mase_val = float(
            np.mean([abs(float(a) - float(p)) / mase_denominators[w] for w, a, p in zip(bgrp["Well"], act, prd)])
        )
        pkge, _, _, _ = compute_kge_components(act, prd)
        mwkge = float(
            np.nanmean([compute_kge_components(wg["Actual"], wg["Prediction"])[0] for _, wg in bgrp.groupby("Well")])
        )
        overall_rows.append(
            {
                "Scope": "Overall",
                "Model": bname,
                "Family": "Baseline",
                "Is_Probabilistic": False,
                "Strategy": "N/A_POINT_ONLY_BASELINE",
                "Well": "ALL",
                "Horizon": np.nan,
                "Samples": int(len(bgrp)),
                "MAE_Raw": compute_mae(act, prd),
                "MAE_Cal": np.nan,
                "RMSE_Raw": compute_rmse(act, prd),
                "RMSE_Cal": np.nan,
                "MASE_Raw": mase_val,
                "MASE_Cal": np.nan,
                "Pooled_KGE_Raw": pkge,
                "Pooled_KGE_Cal": np.nan,
                "Mean_Well_KGE_Raw": mwkge,
                "Mean_Well_KGE_Cal": np.nan,
                "Point_Invariance_Max_Diff": np.nan,
                "WIS_Raw": np.nan,
                "WIS_Cal": np.nan,
                "Delta_WIS": np.nan,
                "WIS_Pct_Change": np.nan,
                "PICP_80_Raw": np.nan,
                "PICP_80_Cal": np.nan,
                "Delta_PICP_80_pp": np.nan,
                "Cov80_Error_Cal_pp": np.nan,
                "PICP_60_Raw": np.nan,
                "PICP_60_Cal": np.nan,
                "Delta_PICP_60_pp": np.nan,
                "PICP_40_Raw": np.nan,
                "PICP_40_Cal": np.nan,
                "Delta_PICP_40_pp": np.nan,
                "MACE_Raw_pp": np.nan,
                "MACE_Cal_pp": np.nan,
                "Mean_Width_80_Raw": np.nan,
                "Mean_Width_80_Cal": np.nan,
                "Delta_Width_80_m": np.nan,
                "Mean_Width_60_Raw": np.nan,
                "Mean_Width_60_Cal": np.nan,
                "Mean_Width_40_Raw": np.nan,
                "Mean_Width_40_Cal": np.nan,
                "Quantile_Crossing_Rate_Raw": np.nan,
                "Quantile_Crossing_Rate_Cal": np.nan,
                "Pre_Mono_Crossing_Count_Cal": 0,
                "Calibration_Flag_80": "N/A_BASELINE",
                "Calibration_Flag_60": "N/A_BASELINE",
                "Calibration_Flag_40": "N/A_BASELINE",
            }
        )

    for m in PROBABILISTIC_MODELS:
        mgrp = cal_test_df[cal_test_df["Model"] == m]
        wsub = well_df[well_df["Model"] == m]
        overall_rows.append(
            _compute_group_raw_vs_cal_row(
                grp=mgrp,
                mase_denominators=mase_denominators,
                scope="Overall",
                model_name=m,
                well_label="ALL",
                horizon_label=np.nan,
                mean_well_kge_raw=float(wsub["Mean_Well_KGE_Raw"].mean()),
                mean_well_kge_cal=float(wsub["Mean_Well_KGE_Cal"].mean()),
            )
        )

    overall_df = pd.DataFrame(overall_rows)
    overall_df["Ord"] = overall_df["Model"].map({m: i for i, m in enumerate(MODEL_ORDER)})
    overall_df = overall_df.sort_values("Ord").drop(columns=["Ord"]).reset_index(drop=True)

    # Sort horizon_df and well_df canonically
    horizon_df["Ord"] = horizon_df["Model"].map({m: i for i, m in enumerate(PROBABILISTIC_MODELS)})
    horizon_df = horizon_df.sort_values(["Ord", "Horizon"]).drop(columns=["Ord"]).reset_index(drop=True)
    well_df["Ord"] = well_df["Model"].map({m: i for i, m in enumerate(PROBABILISTIC_MODELS)})
    well_df = well_df.sort_values(["Ord", "Well"]).drop(columns=["Ord"]).reset_index(drop=True)

    # ============================================================
    # 3. STEP 9C AUTOMATED VALIDATION CHECKS
    # ============================================================
    checks: List[dict] = []

    def _add(cid: int, name: str, status: str, detail: str) -> None:
        checks.append(
            {
                "Check_ID": f"STEP09C_{cid:02d}",
                "Check_Name": name,
                "Passed": status == "PASS",
                "Status": status,
                "Detail": detail,
            }
        )

    prob_ov = overall_df[overall_df["Is_Probabilistic"]]
    base_ov = overall_df[~overall_df["Is_Probabilistic"]]

    # 1. Exact Test population (7,735 calibrated rows; 1,105 per model; 222 origins)
    n_test_orig = int(cal_test_df[["Well", "Origin_Date"]].drop_duplicates().shape[0])
    per_m_cnts = cal_test_df.groupby("Model").size().to_dict()
    _add(1, "Untouched_1105_Test_Targets_Per_Prob_Model", "PASS" if (len(cal_test_df) == 7735 and n_test_orig == 222 and all(v == 1105 for v in per_m_cnts.values())) else "FAIL", f"Loaded {len(cal_test_df)} Test rows across 7 probabilistic models ({n_test_orig} origins)")

    # 2. Frozen Step 9B Horizon_Wise parameters applied cleanly without refitting
    p_hw = params_df[params_df["Strategy"] == PRIMARY_STRATEGY]
    params_sha_after = _file_sha256(params_path)
    raw_test_sha_after = _file_sha256(raw_test_path)
    _add(2, "Frozen_Step09B_Parameters_Applied_Unmodified", "PASS" if (params_sha_before == params_sha_after and raw_test_sha_before == raw_test_sha_after and len(p_hw) == 105) else "FAIL", f"SHA256 unchanged (params={params_sha_after}, test={raw_test_sha_after}); applied {len(p_hw)} frozen Horizon_Wise rows")

    # 3. Deterministic baselines excluded & marked N/A
    _add(3, "Three_Baselines_Explicitly_Marked_NA", "PASS" if (len(base_ov) == 3 and bool((base_ov["Calibration_Flag_80"] == "N/A_BASELINE").all())) else "FAIL", f"3 deterministic baselines kept N/A: {base_ov['Model'].tolist()}")

    # 4. Zero duplicates & exact actual parity vs untouched raw Test
    dup_cnt = int(cal_test_df.duplicated(subset=["Model", "Well", "Origin_Date", "Horizon"]).sum())
    max_act_diff = float(np.max(np.abs(cal_test_df["Actual"].to_numpy() - raw_prob_test.sort_values(["Model", "Well", "Origin_Date", "Horizon"])["Actual"].to_numpy())))
    # Align cleanly via index for actual diff check
    merged_act = cal_test_df.merge(raw_prob_test[["Model", "Well", "Origin_Date", "Horizon", "Actual"]], on=["Model", "Well", "Origin_Date", "Horizon"], suffixes=("_cal", "_raw"))
    max_act_diff = float(np.max(np.abs(merged_act["Actual_cal"] - merged_act["Actual_raw"])))
    _add(4, "Zero_Duplicates_And_Exact_Actual_Parity", "PASS" if (dup_cnt == 0 and max_act_diff == 0.0) else "FAIL", f"Duplicate keys={dup_cnt}, max |Actual_cal - Actual_raw|={max_act_diff:.2e} m")

    # 5. Finite calibrated quantiles & point forecasts
    cal_q_cols = [f"{c}_Cal" for c in QUANTILE_COLUMNS]
    nf_cnt = int((~np.isfinite(cal_test_df[["Prediction", *cal_q_cols]].to_numpy(dtype=float))).sum())
    _add(5, "Zero_NonFinite_Calibrated_Values", "PASS" if nf_cnt == 0 else "FAIL", f"Non-finite values across Prediction & Q10_Cal..Q90_Cal = {nf_cnt}")

    # 6. Point forecast invariance across MAE, RMSE, MASE, Mean_Well_KGE
    pt_inv_max = float(prob_ov["Point_Invariance_Max_Diff"].max())
    mae_diff = float((prob_ov["MAE_Cal"] - prob_ov["MAE_Raw"]).abs().max())
    rmse_diff = float((prob_ov["RMSE_Cal"] - prob_ov["RMSE_Raw"]).abs().max())
    mase_diff = float((prob_ov["MASE_Cal"] - prob_ov["MASE_Raw"]).abs().max())
    kge_diff = float((prob_ov["Mean_Well_KGE_Cal"] - prob_ov["Mean_Well_KGE_Raw"]).abs().max())
    inv_ok = max(pt_inv_max, mae_diff, rmse_diff, mase_diff, kge_diff) <= 1e-12
    _add(6, "Point_Metric_Invariance_Verified", "PASS" if inv_ok else "FAIL", f"Max diffs: Q50={pt_inv_max:.2e}, MAE={mae_diff:.2e}, RMSE={rmse_diff:.2e}, MASE={mase_diff:.2e}, Mean_Well_KGE={kge_diff:.2e}")

    # 7. Calibrated quantile monotonicity enforced (and raw Chronos-2 Zero-Shot crossing preserved in Raw)
    raw_cross_cnt = int((prob_ov["Quantile_Crossing_Rate_Raw"] * prob_ov["Samples"]).round().sum())
    post_cross_cnt = int(cal_test_df["Post_Mono_Crossing"].sum())
    _add(7, "Quantile_Ordering_Preserved_And_Monotonic", "PASS" if post_cross_cnt == 0 else "FAIL", f"Raw crossings preserved ({raw_cross_cnt} row); Pre-mono CQR crossings={mono_diag['pre_mono_crossings_7_cnt']} -> Post-mono crossings={post_cross_cnt}")

    # 8. Well-wise & Horizon-wise full coverage computed
    _add(8, "Model_Well_Horizon_Tables_Complete", "PASS" if (len(overall_df) == 10 and len(horizon_df) == 35 and len(well_df) == 35) else "FAIL", f"Overall={len(overall_df)}, Horizon_Wise={len(horizon_df)}, Well_Wise={len(well_df)}")

    # 9. Honest undercoverage/overcoverage audit across models & wells (flag any persistent miscalibration)
    undercov_models = prob_ov.loc[prob_ov["Calibration_Flag_80"] == "UNDERCOVERING", "Model"].tolist()
    overcov_models = prob_ov.loc[prob_ov["Calibration_Flag_80"] == "OVERCOVERING", "Model"].tolist()
    well_undercov_cnt = int((well_df["Calibration_Flag_80"] == "UNDERCOVERING").sum())
    well_overcov_cnt = int((well_df["Calibration_Flag_80"] == "OVERCOVERING").sum())
    status_9 = "WARN" if (undercov_models or overcov_models or well_undercov_cnt > 0 or well_overcov_cnt > 0) else "PASS"
    _add(9, "Residual_Under_Or_Overcoverage_Audited", status_9, f"Overall 80% flags: under={undercov_models}, over={overcov_models}; Well-wise flags (of 35): under={well_undercov_cnt}, over={well_overcov_cnt}")

    # 10. All 7 models checked for WIS & PICP changes honestly
    _add(10, "WIS_And_Width_Diagnostics_Audited", "PASS", f"WIS improved in {int((prob_ov['Delta_WIS'] < 0).sum())}/7 models; mean PICP_80 moved from {prob_ov['PICP_80_Raw'].mean()*100:.2f}% to {prob_ov['PICP_80_Cal'].mean()*100:.2f}%")

    validation_df = pd.DataFrame(checks)
    exec_log_df = pd.DataFrame(
        [
            {
                "Timestamp_UTC": started_utc,
                "Python_Version": platform.python_version(),
                "Frozen_Strategy": PRIMARY_STRATEGY,
                "Params_SHA256_16": params_sha_after,
                "Raw_Test_SHA256_16": raw_test_sha_after,
                "Probabilistic_Models_Evaluated": int(len(PROBABILISTIC_MODELS)),
                "Baselines_Excluded_NA": int(len(base_ov)),
                "Calibrated_Test_Rows": int(len(cal_test_df)),
                "Pre_Mono_Test_Crossings_7": mono_diag["pre_mono_crossings_7_cnt"],
                "Post_Mono_Test_Crossings": mono_diag["post_mono_crossings_cnt"],
                "Refitting_Performed": False,
            }
        ]
    )

    saved_csvs: Dict[str, Path] = {}
    if save_outputs:
        out_map = {
            "step09c_calibrated_test_predictions.csv": cal_test_df,
            "step09c_raw_vs_calibrated_metrics.csv": overall_df,
            "step09c_horizon_wise_metrics.csv": horizon_df,
            "step09c_well_wise_metrics.csv": well_df,
            "step09c_calibration_validation_checks.csv": validation_df,
            "step09c_execution_log.csv": exec_log_df,
        }
        for fname, frame in out_map.items():
            p = PATHS.results_tables / fname
            frame.to_csv(p, index=False)
            saved_csvs[fname] = p

    saved_graphs = _generate_step09c_graphs(
        overall_df=overall_df,
        horizon_df=horizon_df,
        well_df=well_df,
        save_outputs=save_outputs,
        show_plots=show_plots,
    )

    return {
        "cal_test_df": cal_test_df,
        "overall_df": overall_df,
        "horizon_df": horizon_df,
        "well_df": well_df,
        "mono_diag": mono_diag,
        "validation_df": validation_df,
        "exec_log_df": exec_log_df,
        "saved_csvs": saved_csvs,
        "saved_graphs": saved_graphs,
    }


def _generate_step09c_graphs(
    overall_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    well_df: pd.DataFrame,
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """Generate 300-DPI Raw vs Calibrated Test evaluation figures."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    saved: Dict[str, List[Path]] = {}
    target_dirs = [PATHS.results_graphs, PATHS.presentation_figures] if save_outputs else []

    def _save(fig: "plt.Figure", fname: str) -> None:
        if save_outputs:
            outs = []
            for d in target_dirs:
                p = d / fname
                fig.savefig(p, dpi=300, bbox_inches="tight")
                outs.append(p)
            saved[fname] = outs
        if show_plots:
            plt.show()
        plt.close(fig)

    prob_ov = overall_df[overall_df["Is_Probabilistic"]].set_index("Model").loc[PROBABILISTIC_MODELS].reset_index()
    xm = np.arange(len(PROBABILISTIC_MODELS))
    leads = list(EXPERIMENT_CONFIG.lead_times_days)
    x_pos = np.arange(len(leads))
    wells = list(DATA_CONFIG.wells)

    # Figure 1: Raw vs Calibrated PICP across 80%, 60%, and 40%
    fig1, axes1 = plt.subplots(1, 3, figsize=(17.0, 5.0), sharey=True)
    for ax, (lvl, rc, cc) in zip(
        axes1,
        [(80, "PICP_80_Raw", "PICP_80_Cal"), (60, "PICP_60_Raw", "PICP_60_Cal"), (40, "PICP_40_Raw", "PICP_40_Cal")],
    ):
        ax.bar(xm - 0.18, prob_ov[rc] * 100.0, width=0.35, color="#b0b0b0", edgecolor="#333333", label="Raw Uncalibrated")
        ax.bar(
            xm + 0.18,
            prob_ov[cc] * 100.0,
            width=0.35,
            color=[MODEL_META[m]["Color"] for m in PROBABILISTIC_MODELS],
            alpha=0.90,
            edgecolor="#111111",
            label="CQR Calibrated (Horizon_Wise)",
        )
        ax.axhline(lvl, color="#111111", linestyle="--", linewidth=1.2, label=f"Nominal {lvl}%")
        ax.axhspan(lvl - 5, lvl + 5, color="#2ca02c", alpha=0.08)
        for i, val in enumerate(prob_ov[cc] * 100.0):
            ax.text(i + 0.18, val + 1.2, f"{val:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
        ax.set_xticks(xm)
        ax.set_xticklabels(PROBABILISTIC_MODELS, rotation=26, ha="right", fontsize=8.0)
        ax.set_ylim(0, 102)
        ax.set_title(f"{lvl}% Nominal Interval Coverage", fontweight="bold")
        if lvl == 80:
            ax.set_ylabel("Held-Out Test PICP (%)")
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax.legend(fontsize=7.8, loc="upper right")
    fig1.suptitle(
        "Step 9C (1/3): Raw vs. Frozen CQR Calibrated Test Coverage Across 80%, 60%, and 40% (n = 1,105)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig1.tight_layout()
    _save(fig1, "step09c_raw_vs_calibrated_picp.png")

    # Figure 2: Raw vs Calibrated WIS and 80% Mean Width
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(15.5, 5.2))
    ax2a.bar(xm - 0.18, prob_ov["WIS_Raw"], width=0.35, color="#b0b0b0", edgecolor="#333333", label="WIS Raw")
    ax2a.bar(
        xm + 0.18,
        prob_ov["WIS_Cal"],
        width=0.35,
        color=[MODEL_META[m]["Color"] for m in PROBABILISTIC_MODELS],
        alpha=0.90,
        edgecolor="#111111",
        label="WIS Calibrated",
    )
    for i, (wr, wc) in enumerate(zip(prob_ov["WIS_Raw"], prob_ov["WIS_Cal"])):
        ax2a.text(i + 0.18, wc + 0.004, f"{wc:.4f}", ha="center", fontsize=7.8, fontweight="bold")
    ax2a.set_xticks(xm)
    ax2a.set_xticklabels(PROBABILISTIC_MODELS, rotation=24, ha="right", fontsize=8.3)
    ax2a.set_ylim(0, max(prob_ov["WIS_Raw"].max(), prob_ov["WIS_Cal"].max()) * 1.18)
    ax2a.set_ylabel("Weighted Interval Score (m) — lower is better")
    ax2a.set_title("Held-Out Test WIS: Raw vs. Calibrated", fontweight="bold")
    ax2a.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2a.legend(fontsize=8.3)

    ax2b.bar(xm - 0.18, prob_ov["Mean_Width_80_Raw"], width=0.35, color="#b0b0b0", edgecolor="#333333", label="80% Width Raw")
    ax2b.bar(
        xm + 0.18,
        prob_ov["Mean_Width_80_Cal"],
        width=0.35,
        color=[MODEL_META[m]["Color"] for m in PROBABILISTIC_MODELS],
        alpha=0.90,
        edgecolor="#111111",
        label="80% Width Calibrated",
    )
    for i, wc in enumerate(prob_ov["Mean_Width_80_Cal"]):
        ax2b.text(i + 0.18, wc + 0.02, f"{wc:.3f}m", ha="center", fontsize=7.8, fontweight="bold")
    ax2b.set_xticks(xm)
    ax2b.set_xticklabels(PROBABILISTIC_MODELS, rotation=24, ha="right", fontsize=8.3)
    ax2b.set_ylim(0, max(prob_ov["Mean_Width_80_Raw"].max(), prob_ov["Mean_Width_80_Cal"].max()) * 1.18)
    ax2b.set_ylabel("Mean 80% Interval Width (m)")
    ax2b.set_title("Held-Out Test 80% Interval Width: Raw vs. Calibrated", fontweight="bold")
    ax2b.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2b.legend(fontsize=8.3)
    fig2.suptitle(
        "Step 9C (2/3): Probabilistic Sharpness vs. Scoring Trade-Off After Horizon-Wise CQR",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig2.tight_layout()
    _save(fig2, "step09c_raw_vs_calibrated_wis_and_width.png")

    # Figure 3: Horizon-Wise Calibrated PICP_80 Curves + Well-Wise Calibrated PICP_80 Heatmap
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.1, 1.05]})
    for m in PROBABILISTIC_MODELS:
        meta = MODEL_META[m]
        sh = horizon_df[horizon_df["Model"] == m].sort_values("Horizon")
        ax3a.plot(
            x_pos,
            sh["PICP_80_Cal"] * 100.0,
            color=meta["Color"],
            marker=meta["Marker"],
            linestyle=meta["Linestyle"],
            linewidth=2.1,
            label=m,
        )
    ax3a.axhline(80.0, color="#111111", linestyle="--", linewidth=1.2, label="Nominal 80%")
    ax3a.axhspan(75.0, 85.0, color="#2ca02c", alpha=0.08)
    ax3a.set_xticks(x_pos)
    ax3a.set_xticklabels([f"{h}d" for h in leads])
    ax3a.set_ylim(25, 102)
    ax3a.set_xlabel("Forecast Lead Time (days)")
    ax3a.set_ylabel("Calibrated Test PICP 80% (%)")
    ax3a.set_title("Horizon-Wise Calibrated 80% Coverage", fontweight="bold")
    ax3a.grid(True, linestyle=":", alpha=0.45)
    ax3a.legend(fontsize=7.8, loc="lower left")

    mat_w = (well_df.pivot(index="Model", columns="Well", values="PICP_80_Cal").loc[PROBABILISTIC_MODELS, wells] * 100.0)
    im = ax3b.imshow(mat_w.values, cmap="RdYlGn", aspect="auto", vmin=30.0, vmax=100.0)
    ax3b.set_yticks(np.arange(len(PROBABILISTIC_MODELS)))
    ax3b.set_yticklabels(PROBABILISTIC_MODELS, fontsize=8.6)
    ax3b.set_xticks(np.arange(len(wells)))
    ax3b.set_xticklabels(wells, rotation=18, ha="right", fontsize=8.8)
    for i in range(mat_w.shape[0]):
        for j in range(mat_w.shape[1]):
            v = float(mat_w.values[i, j])
            txt_c = "white" if v < 52 or v > 92 else "#111111"
            ax3b.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.6, fontweight="bold", color=txt_c)
    cbar = fig3.colorbar(im, ax=ax3b, fraction=0.04, pad=0.03)
    cbar.set_label("Calibrated PICP 80% (%) [Target = 80%]")
    ax3b.set_title("Well-Wise Calibrated 80% Coverage Heterogeneity", fontweight="bold")

    fig3.suptitle(
        "Step 9C (3/3): Out-of-Sample Calibration Across Horizons & Wells (Highlighting Residual Gaps)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig3.tight_layout()
    _save(fig3, "step09c_horizon_and_well_calibration_diagnostics.png")

    return saved


if __name__ == "__main__":
    out = run_step09c_calibrated_test_evaluation(save_outputs=True, show_plots=False)
    print("\n=== STEP 9C RAW VS CALIBRATED OVERALL METRICS ===")
    cols = [
        "Model",
        "Is_Probabilistic",
        "MAE_Raw",
        "RMSE_Raw",
        "WIS_Raw",
        "WIS_Cal",
        "Delta_WIS",
        "PICP_80_Raw",
        "PICP_80_Cal",
        "PICP_60_Cal",
        "PICP_40_Cal",
        "Mean_Width_80_Raw",
        "Mean_Width_80_Cal",
        "Calibration_Flag_80",
    ]
    print(out["overall_df"][cols].round(4).to_string(index=False))
    print("\n=== STEP 9C VALIDATION CHECKS ===")
    print(out["validation_df"][["Check_ID", "Check_Name", "Status", "Detail"]].to_string(index=False))

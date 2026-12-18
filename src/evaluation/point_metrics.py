"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: point_metrics.py

METHODOLOGY STEP:
Step 5 & Step 8 — Point-Forecast Evaluation Metrics

PURPOSE:
Provides standardized, leak-free point-forecast accuracy metrics (`MAE`, `RMSE`,
training-only `MASE`, and Kling–Gupta Efficiency `KGE`) for evaluating naive
baselines, Time Series Foundation Models, and local deep learning models
consistently by model, well, and forecasting horizon.

WHY THIS FILE IS REQUIRED:
Phase-1 notebook Cell 43 exported `baseline_metrics.csv` before fixing a
calibration-inclusive MASE denominator leak, and Cell 89 lacked `MASE` and
`KGE`. Centralizing metric functions ensures every model family is scored
identically and reproducibly with explicit edge-case handling.

INPUTS:
- Genuine observed target arrays (`actual`) and model forecasts (`predicted`).
- Training-only genuine observations (`Date < validation_start`, `observed == True`)
  for MASE seasonal naive scaling denominators.

PROCESS:
1. Compute `MAE` and `RMSE`.
2. Compute training-only seasonal naive scaling denominators (`lag = 52` for
   weekly Swedish wells, `lag = 365` for daily wells) and `MASE`.
3. Compute `KGE` (`1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)`) with explicit
   guards for sample size `< 2`, zero variance, or zero mean.
4. Aggregate metrics by `(Model, Well, Horizon)`, by `(Model, Well)`, and overall.

EXPECTED OUTPUTS:
Reusable metric dictionaries and `pandas.DataFrame` metric summaries.

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.evaluation.point_metrics
(runs self-tests on synthetic edge cases and prints training MASE denominators)

IMPORTANT NOTES:
- `compute_training_mase_denominator()` strictly forbids observations from the
  2-year validation/conformal window or test period.
- Pure NumPy/Pandas implementation avoids compiled scikit-learn `.pyd`
  dependencies under Windows Application Control.

============================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, EXPERIMENT_CONFIG, PATHS


# ============================================================
# 1. CORE POINT-FORECAST METRICS
# ============================================================

def compute_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Error (same units as hydraulic head, meters)."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    if len(y) == 0:
        return float("nan")
    return float(np.mean(np.abs(y - yhat)))


def compute_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root Mean Squared Error (meters)."""
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    if len(y) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def compute_training_mase_denominator(
    cal_df: pd.DataFrame,
    well: str,
    validation_years: int = EXPERIMENT_CONFIG.validation_years_from_calibration_end,
) -> float:
    """
    Compute the in-sample seasonal-naive MAE denominator strictly on the
    `Training` split (`Date < calibration_end - validation_years` and
    `observed == True`), preventing validation or test leakage.
    """
    df = cal_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    cal_end = df["Date"].max()
    val_start = cal_end - pd.DateOffset(years=validation_years)

    train_obs = (
        df.loc[(df["Date"] < val_start) & (df["observed"] == True), ["Date", "head"]]
        .dropna()
        .sort_values("Date")
    )
    if len(train_obs) < 2:
        raise ValueError(f"Insufficient training observations to compute MASE denominator for {well}.")

    vals = train_obs["head"].to_numpy(dtype=float)
    seasonal_lag = 52 if well in DATA_CONFIG.weekly_wells else 365
    if len(vals) > seasonal_lag:
        scale = float(np.mean(np.abs(vals[seasonal_lag:] - vals[:-seasonal_lag])))
    else:
        scale = float(np.mean(np.abs(np.diff(vals))))

    if not np.isfinite(scale) or scale <= 0.0:
        return float("nan")
    return scale


def compute_mase(actual: np.ndarray, predicted: np.ndarray, mase_denom: float) -> float:
    """Mean Absolute Scaled Error (`MAE / training_seasonal_naive_MAE`)."""
    if not np.isfinite(mase_denom) or mase_denom <= 0.0:
        return float("nan")
    return compute_mae(actual, predicted) / float(mase_denom)


def compute_kge_components(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Compute Kling–Gupta Efficiency (Gupta et al., 2009) and its three components:
    `(KGE, r, alpha, beta)`:
        r     = Pearson correlation(actual, predicted)
        alpha = std(predicted) / std(actual)
        beta  = mean(predicted) / mean(actual)
        KGE   = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)

    Edge-case handling:
    - Returns all `NaN` if fewer than 2 finite pairs exist.
    - Returns `NaN` for `KGE` (and `r`/`alpha` where undefined) if `std(actual) == 0`,
      `std(predicted) == 0`, or `mean(actual) == 0` to avoid division-by-zero.
    """
    y = np.asarray(actual, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]

    if len(y) < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    mean_y = float(np.mean(y))
    mean_yhat = float(np.mean(yhat))
    std_y = float(np.std(y, ddof=0))
    std_yhat = float(np.std(yhat, ddof=0))

    if std_y <= 1e-12 or std_yhat <= 1e-12 or abs(mean_y) <= 1e-12:
        alpha = std_yhat / std_y if std_y > 1e-12 else float("nan")
        beta = mean_yhat / mean_y if abs(mean_y) > 1e-12 else float("nan")
        return float("nan"), float("nan"), alpha, beta

    r = float(np.corrcoef(y, yhat)[0, 1])
    alpha = std_yhat / std_y
    beta = mean_yhat / mean_y
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return kge, r, alpha, beta


def compute_kge(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Return scalar Kling–Gupta Efficiency (`KGE`)."""
    kge, _, _, _ = compute_kge_components(actual, predicted)
    return kge


# ============================================================
# 2. DATAFRAME GROUPED EVALUATION HELPERS
# ============================================================

def summarize_point_metrics(
    predictions_df: pd.DataFrame,
    mase_denominators: Dict[str, float],
    group_cols: Sequence[str] = ("Well", "Model", "Horizon"),
) -> pd.DataFrame:
    """
    Aggregate `Samples`, `MAE`, `RMSE`, `MASE`, `KGE`, `KGE_r`, `KGE_alpha`,
    `KGE_beta`, and `Mean_Bias` across specified grouping columns.
    """
    required = {"Well", "Model", "Horizon", "Actual", "Prediction"}
    missing = required - set(predictions_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in predictions_df: {sorted(missing)}")

    df = predictions_df.dropna(subset=["Actual", "Prediction"]).copy()
    rows: List[dict] = []

    if not group_cols:
        groups = [((), df)]
    else:
        groups = list(df.groupby(list(group_cols), sort=True))

    for keys, group in groups:
        if not isinstance(keys, tuple):
            keys = (keys,)
        actual = group["Actual"].to_numpy(dtype=float)
        pred = group["Prediction"].to_numpy(dtype=float)

        mae = compute_mae(actual, pred)
        rmse = compute_rmse(actual, pred)
        kge, r, alpha, beta = compute_kge_components(actual, pred)

        if "Well" in group_cols:
            well_name = keys[list(group_cols).index("Well")]
            mase = compute_mase(actual, pred, mase_denominators.get(well_name, float("nan")))
        else:
            # When aggregating across multiple wells, average per-well MASE safely
            # by computing per-row normalized absolute error where available
            per_row_scaled = [
                abs(a - p) / mase_denominators[w]
                for w, a, p in zip(group["Well"], actual, pred)
                if np.isfinite(mase_denominators.get(w, float("nan"))) and mase_denominators[w] > 0
            ]
            mase = float(np.mean(per_row_scaled)) if per_row_scaled else float("nan")

        row_dict = {col: key for col, key in zip(group_cols, keys)}
        row_dict.update(
            {
                "Samples": int(len(group)),
                "MAE": mae,
                "RMSE": rmse,
                "MASE": mase,
                "KGE": kge,
                "KGE_r": r,
                "KGE_alpha": alpha,
                "KGE_beta": beta,
                "Mean_Bias": float(np.mean(pred - actual)),
            }
        )
        rows.append(row_dict)

    out = pd.DataFrame(rows)
    if not out.empty and group_cols:
        out = out.sort_values(list(group_cols)).reset_index(drop=True)
    return out


if __name__ == "__main__":
    # Edge-case sanity tests for KGE and MASE
    assert np.isclose(compute_kge([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)
    assert np.isnan(compute_kge([1.0], [1.0]))
    assert np.isnan(compute_kge([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]))
    assert np.isnan(compute_kge([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]))

    print("KGE edge-case unit tests passed.")
    print("\nTraining-only MASE denominators:")
    for w in DATA_CONFIG.wells:
        cal_df = pd.read_csv(PATHS.data_processed / f"{w}_calibration_processed.csv", parse_dates=["Date"])
        denom = compute_training_mase_denominator(cal_df, w)
        print(f"  {w:12s}: {denom:.4f} m")

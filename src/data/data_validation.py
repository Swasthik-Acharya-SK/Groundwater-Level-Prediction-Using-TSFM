"""
============================================================
PROJECT: GROUNDWATER LEVEL PREDICTION USING TSFMs
MODULE: data_validation.py

METHODOLOGY STEP:
Step 1 — Dataset Collection and Understanding

PURPOSE:
Performs non-destructive data-quality audits on raw `heads.csv` (calibration)
and `heads_full.csv` (full record) files across all five groundwater wells,
checking schemas, date ranges, sampling intervals, missing calendar days,
duplicate dates (including conflicting values), post-calibration gaps, and
descriptive statistics.

WHY THIS FILE IS REQUIRED:
Scientific validity requires catching data anomalies—such as the 379-day
Netherlands calibration-to-test gap and the duplicate dates in
`Sweden_1/heads_full.csv`—before preprocessing or modeling begins.

INPUTS:
Raw well DataFrames loaded via `src.data.data_loader.load_all_well_pairs()`.

PROCESS:
1. Summarize calibration and full record counts, date spans, and null counts.
2. Audit duplicate timestamps and distinguish exact duplicates vs. value conflicts.
3. Quantify sampling intervals, missing calendar dates, and multi-day gaps.
4. Measure exact calibration-end to test-start gaps for each well.
5. Compute descriptive statistics (min, max, mean, std, quartiles, IQR) per well.
6. Optionally export Step 1 audit tables to `data/metadata/` and `results/tables/`.

EXPECTED OUTPUTS:
Structured `pandas.DataFrame` audit reports and optional CSV artifacts:
- `results/tables/step01_calibration_summary.csv`
- `results/tables/step01_full_vs_calibration_summary.csv`
- `results/tables/step01_duplicate_audit.csv`
- `results/tables/step01_gap_audit.csv`
- `results/tables/step01_descriptive_stats.csv`
- `data/metadata/step01_well_metadata.csv`

EXECUTION ENVIRONMENT:
Both (Google Colab / VS Code local Python)

HOW TO RUN:
python -m src.data.data_validation
(from the Groundwater_TSFM_Project root directory)

IMPORTANT NOTES:
- Strictly read-only: never removes duplicates, interpolates gaps, or modifies
  raw head values.
- Conflicting duplicate dates (e.g., `Sweden_1` on `2017-06-13`) are surfaced
  explicitly for transparent resolution in Step 2.

============================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.project_config import DATA_CONFIG, PATHS, ensure_directories
from src.data.data_loader import load_all_well_pairs, load_locations_table


# ============================================================
# 1. CALIBRATION & FULL DATASET SUMMARIES
# ============================================================

def summarize_series_quality(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
    dataset_type: str = "calibration",
) -> pd.DataFrame:
    """Compute core schema, date-range, interval, and missingness summary."""
    rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        df = well_pairs[well][dataset_type]
        dates = df["Date"].dropna()
        diffs = dates.sort_values().diff().dt.days.dropna()

        full_calendar = pd.date_range(dates.min(), dates.max(), freq="D")
        unique_dates = pd.DatetimeIndex(dates.unique())
        missing_calendar_days = len(full_calendar.difference(unique_dates))

        rows.append(
            {
                "Well": well,
                "Dataset": dataset_type,
                "Date_Column": df["raw_date_col"].iloc[0],
                "Total_Rows": int(len(df)),
                "Unique_Dates": int(dates.nunique()),
                "Duplicate_Date_Extra_Rows": int(dates.duplicated().sum()),
                "Null_Dates": int(df["Date"].isna().sum()),
                "Null_Heads": int(df["head"].isna().sum()),
                "Start_Date": dates.min().date(),
                "End_Date": dates.max().date(),
                "Calendar_Span_Days": int((dates.max() - dates.min()).days + 1),
                "Missing_Calendar_Days": int(missing_calendar_days),
                "Median_Interval_Days": float(diffs.median()),
                "Max_Interval_Days": float(diffs.max()),
            }
        )
    return pd.DataFrame(rows)


def summarize_calibration_vs_test(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Compare calibration (`heads.csv`) against post-calibration test observations."""
    rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        cal = well_pairs[well]["calibration"]
        full = well_pairs[well]["full"]

        cal_end = cal["Date"].max()
        test = full[full["Date"] > cal_end].copy()
        first_test = test["Date"].min() if not test.empty else pd.NaT
        last_test = test["Date"].max() if not test.empty else pd.NaT
        gap_after_cal = int((first_test - cal_end).days) if pd.notna(first_test) else None

        test_diffs = test["Date"].sort_values().diff().dt.days.dropna()
        expected_step = 7 if well in DATA_CONFIG.weekly_wells else 1
        irregular_test_steps = int((test_diffs != expected_step).sum())

        rows.append(
            {
                "Well": well,
                "Sampling_Type": "Weekly" if well in DATA_CONFIG.weekly_wells else "Daily",
                "Cal_Rows": int(len(cal)),
                "Cal_Start": cal["Date"].min().date(),
                "Cal_End": cal_end.date(),
                "Full_Rows": int(len(full)),
                "Full_Unique_Dates": int(full["Date"].nunique()),
                "Test_Rows_Raw": int(len(test)),
                "Test_Unique_Dates": int(test["Date"].nunique()),
                "First_Test_Date": first_test.date() if pd.notna(first_test) else None,
                "Last_Test_Date": last_test.date() if pd.notna(last_test) else None,
                "Cal_End_to_First_Test_Days": gap_after_cal,
                "Test_Max_Gap_Days": float(test_diffs.max()) if len(test_diffs) else 0.0,
                "Test_Irregular_Intervals": irregular_test_steps,
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 2. DUPLICATE DATE & VALUE-CONFLICT AUDIT
# ============================================================

def audit_duplicate_dates(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """
    Inspect all duplicate dates across `calibration` and `full` datasets.

    Distinguishes exact duplicates (identical `head` values) from conflicting
    duplicates (different `head` measurements recorded on the same calendar date).
    """
    audit_rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        for dataset_type in ("calibration", "full"):
            df = well_pairs[well][dataset_type]
            dup_mask = df.duplicated(subset=["Date"], keep=False)
            if not dup_mask.any():
                continue

            dup_df = df.loc[dup_mask].sort_values("Date")
            for dup_date, group in dup_df.groupby("Date"):
                values = group["head"].tolist()
                unique_vals = group["head"].dropna().unique()
                is_conflict = len(unique_vals) > 1
                audit_rows.append(
                    {
                        "Well": well,
                        "Dataset": dataset_type,
                        "Duplicate_Date": pd.Timestamp(dup_date).date(),
                        "Occurrences": int(len(group)),
                        "Values": str([round(float(v), 6) for v in values]),
                        "Value_Spread_m": float(np.max(unique_vals) - np.min(unique_vals)) if len(unique_vals) else 0.0,
                        "Conflict_Flag": bool(is_conflict),
                    }
                )
    if not audit_rows:
        return pd.DataFrame(
            columns=[
                "Well", "Dataset", "Duplicate_Date", "Occurrences",
                "Values", "Value_Spread_m", "Conflict_Flag",
            ]
        )
    return pd.DataFrame(audit_rows)


# ============================================================
# 3. SAMPLING GAPS & DESCRIPTIVE STATISTICS
# ============================================================

def audit_sampling_gaps(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
    dataset_type: str = "full",
) -> pd.DataFrame:
    """List all intervals exceeding the expected nominal sampling cadence."""
    gap_rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        expected_step = 7 if well in DATA_CONFIG.weekly_wells else 1
        df = well_pairs[well][dataset_type].copy()
        cal_end = well_pairs[well]["calibration"]["Date"].max()

        unique_dates = pd.Series(sorted(df["Date"].dropna().unique()))
        prev_dates = unique_dates.shift(1)
        diff_days = (unique_dates - prev_dates).dt.days

        irregular_mask = diff_days.notna() & (diff_days != expected_step)
        for idx in unique_dates.index[irregular_mask]:
            start_d = pd.Timestamp(prev_dates.loc[idx])
            end_d = pd.Timestamp(unique_dates.loc[idx])
            gap_d = int(diff_days.loc[idx])
            if end_d <= cal_end:
                period = "Calibration"
            elif start_d <= cal_end < end_d:
                period = "Cal-to-Test Boundary"
            else:
                period = "Test"
            gap_rows.append(
                {
                    "Well": well,
                    "Dataset": dataset_type,
                    "Period": period,
                    "Prev_Observed_Date": start_d.date(),
                    "Next_Observed_Date": end_d.date(),
                    "Interval_Days": gap_d,
                    "Missing_Days_Between": gap_d - 1,
                }
            )
    return pd.DataFrame(gap_rows)


def compute_descriptive_statistics(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Compute descriptive statistics for calibration, test, and full periods."""
    stat_rows: List[dict] = []
    for well in DATA_CONFIG.wells:
        cal = well_pairs[well]["calibration"]
        full = well_pairs[well]["full"]
        cal_end = cal["Date"].max()
        test = full[full["Date"] > cal_end]

        for label, subset in (("Calibration", cal), ("Test", test), ("Full", full)):
            s = subset["head"].dropna()
            q25, q50, q75 = s.quantile([0.25, 0.50, 0.75])
            stat_rows.append(
                {
                    "Well": well,
                    "Period": label,
                    "Count": int(len(s)),
                    "Mean_m": float(s.mean()),
                    "Std_m": float(s.std(ddof=1)),
                    "Min_m": float(s.min()),
                    "Q25_m": float(q25),
                    "Median_m": float(q50),
                    "Q75_m": float(q75),
                    "Max_m": float(s.max()),
                    "IQR_m": float(q75 - q25),
                    "Total_Range_m": float(s.max() - s.min()),
                }
            )
    return pd.DataFrame(stat_rows)


# ============================================================
# 4. METADATA & ARTIFACT EXPORT
# ============================================================

def build_well_metadata_table(
    well_pairs: Dict[str, Dict[str, pd.DataFrame]],
    locations_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Combine site coordinates, hydrogeological notes, and observed spans."""
    if locations_df is None:
        locations_df = load_locations_table()

    aquifer_notes = {
        "Netherlands": "Unconfined peat (~1.5 m) over fine sand (Drenthe); surface drainage present",
        "USA": "Confined fractured crystalline bedrock (Connecticut); surface elevation ~156.9 m",
        "Sweden_1": "Unconfined fractured granite; open borehole (57 m depth), coniferous forest",
        "Sweden_2": "Unconfined unsorted glacial till over granitic bedrock; shrub/grass cover",
        "Germany": "Confined Upper Jurassic Malm karst, partly artesian (Bavaria); ~375 masl",
    }

    cal_vs_test = summarize_calibration_vs_test(well_pairs)
    merged = cal_vs_test.merge(locations_df, on="Well", how="left")
    merged["Aquifer_Setting"] = merged["Well"].map(aquifer_notes)
    merged["Unit"] = "meters (hydraulic head)"
    return merged


def run_step1_validation(save_outputs: bool = True) -> Dict[str, pd.DataFrame]:
    """Execute the full Step 1 audit and optionally save CSV tables."""
    well_pairs = load_all_well_pairs()
    locations_df = load_locations_table()

    outputs = {
        "calibration_summary": summarize_series_quality(well_pairs, "calibration"),
        "full_summary": summarize_series_quality(well_pairs, "full"),
        "calibration_vs_test": summarize_calibration_vs_test(well_pairs),
        "duplicate_audit": audit_duplicate_dates(well_pairs),
        "gap_audit": audit_sampling_gaps(well_pairs, "full"),
        "descriptive_stats": compute_descriptive_statistics(well_pairs),
        "well_metadata": build_well_metadata_table(well_pairs, locations_df),
    }

    if save_outputs:
        ensure_directories([PATHS.data_metadata, PATHS.results_tables])
        outputs["calibration_summary"].to_csv(
            PATHS.results_tables / "step01_calibration_summary.csv", index=False
        )
        outputs["calibration_vs_test"].to_csv(
            PATHS.results_tables / "step01_full_vs_calibration_summary.csv", index=False
        )
        outputs["duplicate_audit"].to_csv(
            PATHS.results_tables / "step01_duplicate_audit.csv", index=False
        )
        outputs["gap_audit"].to_csv(
            PATHS.results_tables / "step01_gap_audit.csv", index=False
        )
        outputs["descriptive_stats"].to_csv(
            PATHS.results_tables / "step01_descriptive_stats.csv", index=False
        )
        outputs["well_metadata"].to_csv(
            PATHS.data_metadata / "step01_well_metadata.csv", index=False
        )

    return outputs


# ============================================================
# 5. EXPLORATORY VISUALIZATIONS (STEP 1)
# ============================================================

def generate_step1_exploratory_plots(
    well_pairs: Optional[Dict[str, Dict[str, pd.DataFrame]]] = None,
    save_outputs: bool = True,
    show_plots: bool = False,
) -> Dict[str, List[Path]]:
    """
    Generate publication-quality Step 1 exploratory graphs for all five wells.

    Produces:
    1. `step01_raw_timeseries_all_wells.png`: Calibration vs. test series with
       the 379-day Netherlands post-calibration gap highlighted.
    2. `step01_calibration_vs_test_coverage.png`: Timeline and data-availability
       comparison across the five wells.
    3. `step01_head_distributions_by_well.png`: Calibration vs. test head
       variability (boxplots in meters).
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    if well_pairs is None:
        well_pairs = load_all_well_pairs()

    saved_paths: Dict[str, List[Path]] = {}
    target_dirs: List[Path] = []
    if save_outputs:
        target_dirs = [PATHS.results_graphs, PATHS.presentation_figures]
        ensure_directories(target_dirs)

    def _save_fig(fig: "plt.Figure", filename: str) -> None:
        if not save_outputs:
            return
        paths: List[Path] = []
        for out_dir in target_dirs:
            out_file = out_dir / filename
            fig.savefig(out_file, dpi=300, bbox_inches="tight")
            paths.append(out_file)
        saved_paths[filename] = paths

    # --- Plot 1: 5-well Calibration vs. Test Raw Groundwater Head Series ---
    fig1, axes1 = plt.subplots(5, 1, figsize=(13, 14), sharex=False)
    for ax, well in zip(axes1, DATA_CONFIG.wells):
        cal = well_pairs[well]["calibration"]
        full = well_pairs[well]["full"]
        cal_end = cal["Date"].max()
        test = full[full["Date"] > cal_end]
        freq_label = "Weekly" if well in DATA_CONFIG.weekly_wells else "Daily"

        ax.plot(cal["Date"], cal["head"], color="#1f5a8a", linewidth=0.85, label="Calibration (heads.csv)")
        ax.plot(test["Date"], test["head"], color="#9e1b32", linewidth=0.85, label="Test (heads_full.csv > cal_end)")
        ax.axvline(cal_end, color="#333333", linestyle="--", linewidth=0.9, alpha=0.8, label="Calibration End")

        if well == "Netherlands" and not test.empty:
            first_test = test["Date"].min()
            ax.axvspan(cal_end, first_test, color="#f4a261", alpha=0.28, label="379-Day Gap")

        ax.set_title(f"{well} ({freq_label}) — Raw Hydraulic Head Series", fontsize=11, fontweight="bold")
        ax.set_ylabel("Head (m)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, ncol=4 if well == "Netherlands" else 3, frameon=True)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    axes1[-1].set_xlabel("Date (Year)", fontsize=10)
    fig1.suptitle(
        "Step 1: Raw Calibration vs. Test Groundwater Levels Across Five Benchmark Wells",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig1.tight_layout()
    _save_fig(fig1, "step01_raw_timeseries_all_wells.png")
    if show_plots:
        plt.show()
    plt.close(fig1)

    # --- Plot 2: Calibration vs. Test Timeline & Gap Overview ---
    cal_vs_test = summarize_calibration_vs_test(well_pairs)
    fig2, ax2 = plt.subplots(figsize=(12, 4.8))
    y_positions = np.arange(len(DATA_CONFIG.wells))[::-1]

    for y_pos, (_, row) in zip(y_positions, cal_vs_test.iterrows()):
        cal_start = mdates.date2num(pd.Timestamp(row["Cal_Start"]))
        cal_end_num = mdates.date2num(pd.Timestamp(row["Cal_End"]))
        test_start = mdates.date2num(pd.Timestamp(row["First_Test_Date"]))
        test_end = mdates.date2num(pd.Timestamp(row["Last_Test_Date"]))

        ax2.barh(y_pos, cal_end_num - cal_start, left=cal_start, height=0.45, color="#1f5a8a",
                 label="Calibration Span" if y_pos == y_positions[0] else "")
        ax2.barh(y_pos, test_end - test_start, left=test_start, height=0.45, color="#9e1b32",
                 label="Test Span" if y_pos == y_positions[0] else "")
        if row["Cal_End_to_First_Test_Days"] and row["Cal_End_to_First_Test_Days"] > 7:
            ax2.barh(y_pos, test_start - cal_end_num, left=cal_end_num, height=0.45, color="#f4a261",
                     hatch="///", edgecolor="#b25900",
                     label="Cal-to-Test Gap (>7 d)" if row["Well"] == "Netherlands" else "")
            ax2.text(
                (cal_end_num + test_start) / 2.0,
                y_pos + 0.28,
                f"{int(row['Cal_End_to_First_Test_Days'])} d gap",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#8c3b00",
                fontweight="bold",
            )

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(
        [f"{r['Well']} ({r['Sampling_Type']})" for _, r in cal_vs_test.iterrows()],
        fontsize=10,
    )
    ax2.xaxis_date()
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlabel("Observation Timeline (Year)", fontsize=10)
    ax2.set_title("Step 1: Observation Coverage, Sampling Cadence, and Boundary Gaps", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=9, frameon=True)
    fig2.tight_layout()
    _save_fig(fig2, "step01_calibration_vs_test_coverage.png")
    if show_plots:
        plt.show()
    plt.close(fig2)

    # --- Plot 3: Calibration vs. Test Head Distributions (Relative to Calibration Mean) ---
    fig3, axes3 = plt.subplots(1, 5, figsize=(14, 4.5), sharey=False)
    for ax, well in zip(axes3, DATA_CONFIG.wells):
        cal_vals = well_pairs[well]["calibration"]["head"].dropna()
        cal_end = well_pairs[well]["calibration"]["Date"].max()
        full = well_pairs[well]["full"]
        test_vals = full.loc[full["Date"] > cal_end, "head"].dropna()

        bp = ax.boxplot(
            [cal_vals.values, test_vals.values],
            tick_labels=["Cal", "Test"],
            patch_artist=True,
            widths=0.5,
            medianprops={"color": "#111111", "linewidth": 1.5},
        )
        bp["boxes"][0].set_facecolor("#6baed6")
        bp["boxes"][1].set_facecolor("#fb6a4a")
        ax.set_title(well, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        if well == "Netherlands":
            ax.set_ylabel("Groundwater Head (m)", fontsize=10)

    fig3.suptitle(
        "Step 1: Hydraulic Head Distribution — Calibration vs. Test Period by Well",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig3.tight_layout()
    _save_fig(fig3, "step01_head_distributions_by_well.png")
    if show_plots:
        plt.show()
    plt.close(fig3)

    return saved_paths


if __name__ == "__main__":
    reports = run_step1_validation(save_outputs=True)
    plots = generate_step1_exploratory_plots(save_outputs=True, show_plots=False)
    print("=" * 72)
    print("STEP 1 DATA VALIDATION REPORT")
    print("=" * 72)
    print("\n1. Calibration vs. Test Overview:")
    print(reports["calibration_vs_test"].to_string(index=False))
    print("\n2. Duplicate Date Audit:")
    print(reports["duplicate_audit"].to_string(index=False))
    print("\n3. Non-Nominal Sampling Gaps (Top 20):")
    print(reports["gap_audit"].head(20).to_string(index=False))
    print("\n4. Descriptive Statistics:")
    print(reports["descriptive_stats"].round(4).to_string(index=False))
    print("\nSaved tables to:", PATHS.results_tables)
    print("Saved metadata to:", PATHS.data_metadata)
    print("Saved plots:")
    for fname, path_list in plots.items():
        print(f"  - {fname}: {[str(p) for p in path_list]}")

"""Phase 5 (Polished Phase 7) — Side-by-Side Comparison of All 10 Models on an Identical Sample."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import plot_10model_sample_comparison
from components.metrics import (
    PRIMARY_MODEL,
    metric_card_html,
    render_chart_caption,
    render_page_header,
)
from config import COUNTRY_METADATA, COUNTRY_ORDER, HORIZONS_DAYS
from utils.data_loader import (
    diagnose_missing_target,
    get_sample_predictions,
    get_valid_test_origins,
    get_well_overview_table,
)


def render_model_comparison() -> None:
    render_page_header(
        badge="Phase 5 · Same-Target 10-Model Sample Comparison",
        title="All 10 Models — Sample-Level Forecast Comparison",
        subtitle=(
            "Compare all 10 models (3 naive baselines, 3 zero-shot TSFMs, 1 LoRA fine-tuned TSFM, and "
            "3 local deep-learning models) on an identical Well, Origin_Date, and Horizon target."
        ),
    )

    well_df = get_well_overview_table()

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.1, 0.9])
        with c1:
            default_idx = COUNTRY_ORDER.index("USA")
            country = st.selectbox(
                "Country",
                options=list(COUNTRY_ORDER),
                index=default_idx,
                key="comp_country",
                help="Select benchmark country.",
            )
        with c2:
            country_wells = list(COUNTRY_METADATA[country]["wells"])
            well = st.selectbox(
                "Monitoring Well",
                options=country_wells,
                key="comp_well",
                help="Monitoring well inside the chosen country.",
            )
        with c3:
            valid_origins = get_valid_test_origins(well)
            origin_date = st.selectbox(
                "Valid Test Origin Date",
                options=valid_origins,
                index=0,
                key="comp_origin",
                help="Test rolling origin date shared identically across all 10 models.",
            )
        with c4:
            horizon = st.selectbox(
                "Forecast Horizon (Days)",
                options=list(HORIZONS_DAYS),
                index=1,
                key="comp_horizon",
                help="Exact forecast horizon in days (7, 30, 90, 180, or 365).",
            )

        interval_mode = st.radio(
            "Interval Display Mode (7 Probabilistic Models Only)",
            options=["Calibrated (Horizon-Wise CQR)", "Raw (Uncalibrated)"],
            horizontal=True,
            key="comp_interval_mode",
            help="Deterministic baselines (Persistence, Seasonal Naive, Day-of-Year Climatology) always show N/A for intervals.",
        )
    use_calibrated = interval_mode.startswith("Calibrated")

    sample_df = get_sample_predictions(well=well, origin_date=origin_date, horizon=horizon)
    if sample_df.empty:
        reason = diagnose_missing_target(well=well, origin_date=origin_date, horizon=horizon)
        st.warning(
            f"**No Matched Evaluation Record for ({well}, {origin_date}, {horizon}d):** {reason}\n\n"
            "Select another horizon or origin date above to inspect a genuine observed target."
        )
        return

    well_meta = well_df[well_df["Well"] == well].iloc[0]
    best_sample = sample_df.sort_values("Abs_Error", ascending=True).iloc[0]
    lora_sample = sample_df[sample_df["Model"] == PRIMARY_MODEL].iloc[0]

    # Sample Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            metric_card_html(
                "Target / Matched Date",
                str(best_sample["Matched_Actual_Date"]),
                f"Target: {best_sample['Target_Date']} (offset {int(best_sample['Match_Offset_Days']):+d}d, {well_meta['Sampling_Type']})",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            metric_card_html(
                "Genuine Observed Actual",
                f"{float(best_sample['Actual']):.4f} m",
                f"Identical target across all {len(sample_df)} models",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            metric_card_html(
                "Lowest Error on This Sample",
                str(best_sample["Model"]),
                f"Abs Error = {float(best_sample['Abs_Error']):.4f} m (single sample only)",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            metric_card_html(
                f"{PRIMARY_MODEL} (#1 Overall)",
                f"{float(lora_sample['Prediction']):.4f} m",
                f"Sample Abs Error = {float(lora_sample['Abs_Error']):.4f} m",
            ),
            unsafe_allow_html=True,
        )

    st.info(
        f"**Single-Sample Winner vs. Overall Leader:** **{best_sample['Model']}** achieved the lowest absolute error "
        f"(`{float(best_sample['Abs_Error']):.4f} m`) on this individual `(Well={well}, Origin={origin_date}, Horizon={horizon}d)` snapshot. "
        f"However, single-date rankings fluctuate with weather and seasonality — across all `1,105` matched Test targets on the **Evaluation Dashboard**, "
        f"**{PRIMARY_MODEL}** ranks **#1 overall** (`MAE = 0.2664 m`, `WIS = 0.2028 m`)."
    )

    # Interactive Actual vs Predicted Chart
    fig = plot_10model_sample_comparison(
        sample_df=sample_df,
        well=well,
        origin_date=origin_date,
        horizon=horizon,
        use_calibrated=use_calibrated,
    )
    st.plotly_chart(fig, width="stretch")
    render_chart_caption(
        "Figure note: Markers show each model's point prediction (m) ordered top-to-bottom by lowest sample absolute error; "
        "the vertical red dashed line is the genuine measured groundwater head. Horizontal bars depict 80% [Q10, Q90] intervals "
        "for the 7 probabilistic models only — the 3 deterministic baselines emit point forecasts without intervals."
    )

    # Sortable 10-Model Table (N/A explicitly shown for deterministic baselines)
    q10_col = "Q10_Cal" if use_calibrated else "Q10"
    q90_col = "Q90_Cal" if use_calibrated else "Q90"
    iw80_col = "IW_80_Cal" if use_calibrated else "IW_80_Raw"
    cov80_col = "Covered_80_Cal" if use_calibrated else "Covered_80_Raw"

    table_rows = []
    ordered_df = sample_df.sort_values("Abs_Error", ascending=True).reset_index(drop=True)
    for idx, row in ordered_df.iterrows():
        is_prob = bool(row["Is_Probabilistic"])
        table_rows.append(
            {
                "Sample_Rank": idx + 1,
                "Model": str(row["Model"]),
                "Family": str(row["Model_Family"]),
                "Probabilistic": "Yes" if is_prob else "No (Point Only)",
                "Actual_m": round(float(row["Actual"]), 4),
                "Prediction_m": round(float(row["Prediction"]), 4),
                "Signed_Error_m": round(float(row["Error"]), 4),
                "Abs_Error_m": round(float(row["Abs_Error"]), 4),
                "Q10_m": f"{float(row[q10_col]):.4f}" if is_prob and pd.notna(row[q10_col]) else "N/A",
                "Q90_m": f"{float(row[q90_col]):.4f}" if is_prob and pd.notna(row[q90_col]) else "N/A",
                "Width_80_m": f"{float(row[iw80_col]):.4f}" if is_prob and pd.notna(row[iw80_col]) else "N/A",
                "Covered_80": ("Yes" if bool(row[cov80_col]) else "No") if is_prob and pd.notna(row[cov80_col]) else "N/A",
            }
        )

    st.markdown("**Complete 10-Model Sample Comparison Table (Click Column Headers to Sort)**")
    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Sample_Rank": st.column_config.NumberColumn("Sample Rank", format="%d"),
            "Actual_m": st.column_config.NumberColumn("Actual (m)", format="%.4f"),
            "Prediction_m": st.column_config.NumberColumn("Predicted (m)", format="%.4f"),
            "Signed_Error_m": st.column_config.NumberColumn("Signed Err (m)", format="%+.4f"),
            "Abs_Error_m": st.column_config.NumberColumn("Abs Err (m)", format="%.4f"),
        },
    )


if __name__ == "__main__":
    render_model_comparison()

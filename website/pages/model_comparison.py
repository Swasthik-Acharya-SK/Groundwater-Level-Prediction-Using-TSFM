"""Phase 5 (Portfolio Redesign) — Side-by-Side Comparison of All 10 Models on an Identical Sample."""

from __future__ import annotations

import html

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


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_model_comparison() -> None:
    """Render the responsive 10-Model Sample Comparison page with portfolio-inspired sequential reveals."""
    render_page_header(
        badge="Phase 5 · Same-Target 10-Model Sample Comparison",
        title="All 10 Models — Sample-Level Forecast Comparison",
        subtitle=(
            "Compare all 10 models (3 naive baselines, 3 zero-shot TSFMs, 1 LoRA fine-tuned TSFM, and "
            "3 local deep-learning models) on an identical Well, Origin_Date, and Horizon target slice."
        ),
    )

    st.markdown(
        _html_block(
            """
            <style>
            .gw-mc-kpi-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.9rem;
                margin-bottom: 1rem;
            }
            .gw-mc-kpi-grid .kpi-value {
                font-size: 1.12rem;
                word-break: break-word;
            }
            .gw-mc-panel-head {
                font-size: 0.96rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.14rem;
            }
            .gw-mc-panel-sub {
                font-size: 0.78rem;
                color: #94a3b8;
                margin-bottom: 0.55rem;
            }
            .gw-mc-pill-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin-bottom: 0.85rem;
            }
            @media (max-width: 1120px) {
                .gw-mc-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap !important;
                    gap: 0.75rem !important;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    flex: 1 1 215px !important;
                    min-width: 210px !important;
                }
            }
            @media (max-width: 640px) {
                .gw-mc-kpi-grid {
                    grid-template-columns: 1fr;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
                    flex-direction: column !important;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    width: 100% !important;
                    flex: 1 1 100% !important;
                }
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )

    well_df = get_well_overview_table()

    # Section 1 — Synchronized Target & Origin Filter Panel
    with st.container(border=True):
        st.markdown(
            '<div class="gw-mc-panel-head">Shared Target Slice Selector</div>'
            '<div class="gw-mc-panel-sub">Select one genuine Test target evaluated identically across all 10 benchmark models (no re-scoring).</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.15, 0.85])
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
            default_origin_idx = next(
                (
                    i
                    for i, od in enumerate(valid_origins)
                    if not get_sample_predictions(well=well, origin_date=od, horizon=30).empty
                    and len(get_sample_predictions(well=well, origin_date=od, horizon=30)) == 10
                ),
                0,
            )
            if "comp_origin" in st.session_state and st.session_state["comp_origin"] not in valid_origins:
                del st.session_state["comp_origin"]
            origin_date = st.selectbox(
                "Valid Test Origin Date",
                options=valid_origins,
                index=default_origin_idx,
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

    # Section 2 — Sample Snapshot KPI Strip
    st.markdown(
        f'<div class="section-heading reveal">Target Snapshot Metrics · {html.escape(well)} ({int(horizon)}d Lead)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        _html_block(
            f"""
            <div class="gw-mc-kpi-grid">
                {metric_card_html(
                    "Target / Matched Date",
                    str(best_sample["Matched_Actual_Date"]),
                    f"Target: {best_sample['Target_Date']} (offset {int(best_sample['Match_Offset_Days']):+d}d · {well_meta['Sampling_Type']})",
                )}
                {metric_card_html(
                    "Genuine Observed Actual",
                    f"{float(best_sample['Actual']):.4f} m",
                    f"Identical measured head across all {len(sample_df)} models",
                )}
                {metric_card_html(
                    "Lowest Error on This Sample",
                    str(best_sample["Model"]),
                    f"Abs Error = {float(best_sample['Abs_Error']):.4f} m (single sample only)",
                )}
                {metric_card_html(
                    f"{PRIMARY_MODEL} (#1 Overall)",
                    f"{float(lora_sample['Prediction']):.4f} m",
                    f"Sample Abs Error = {float(lora_sample['Abs_Error']):.4f} m",
                )}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        _html_block(
            f"""
            <div class="highlight-card reveal" style="margin-bottom:1.1rem;">
                <div class="objective-id">Research Context · Single Sample vs. Aggregate Benchmark</div>
                <div class="objective-text">
                    <b>{html.escape(str(best_sample['Model']))}</b> achieved the lowest absolute error
                    (<b>{float(best_sample['Abs_Error']):.4f} m</b>) on this individual
                    (<code>Well={html.escape(well)}</code>, <code>Origin={html.escape(origin_date)}</code>,
                    <code>Horizon={int(horizon)}d</code>) target. Across all <b>1,105</b> matched Test targets on the
                    <b>Evaluation Dashboard</b>, <b>{html.escape(PRIMARY_MODEL)}</b> ranks <b>#1 overall</b>
                    (<code>MAE = 0.2664 m</code>, <code>Cal WIS = 0.2028 m</code>).
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # Section 3 — Interactive Actual vs Predicted Chart (Ordered by Sample Absolute Error)
    st.markdown(
        '<div class="section-heading reveal">Point Forecast & 80% Interval Alignment Across All 10 Models</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        _html_block(
            f"""
            <div class="gw-mc-pill-row reveal">
                <span class="well-count-pill">7 Probabilistic Models (80% PI Bars)</span>
                <span class="well-count-pill">3 Deterministic Baselines (Point Only · PI N/A)</span>
                <span class="well-count-pill">Genuine Actual = {float(best_sample['Actual']):.4f} m</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    fig = plot_10model_sample_comparison(
        sample_df=sample_df,
        well=well,
        origin_date=origin_date,
        horizon=horizon,
        use_calibrated=use_calibrated,
    )
    fig.update_layout(
        margin=dict(l=185, r=30, t=64, b=110),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
        hoverlabel=dict(
            bgcolor="#0b1628",
            bordercolor="#3b82f6",
            font=dict(color="#f8fafc", family="Inter, -apple-system, sans-serif", size=12),
        ),
    )
    st.plotly_chart(fig, width="stretch")
    render_chart_caption(
        "Figure note: Markers show each model's point prediction (m) ordered top-to-bottom by lowest sample absolute error; "
        "the vertical red dashed line is the genuine measured groundwater head. Horizontal bars depict 80% [Q10, Q90] intervals "
        "for the 7 probabilistic models only — the 3 deterministic baselines emit point forecasts without intervals."
    )

    # Section 4 — Sortable 10-Model Table (N/A explicitly shown for deterministic baselines)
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

    st.markdown(
        '<div class="section-heading reveal">Complete 10-Model Sample Comparison Table</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            '<div class="gw-mc-panel-head">Exact Sample Metrics Across Baselines, TSFMs & Deep Learning</div>'
            '<div class="gw-mc-panel-sub">Click any column header to sort · Deterministic baselines display N/A for prediction intervals and coverage.</div>',
            unsafe_allow_html=True,
        )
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
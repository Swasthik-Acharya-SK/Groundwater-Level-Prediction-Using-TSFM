"""Phase 2 (Polished Phase 7) — Home Page with objectives, 10 models, dataset & country/well overview, and findings."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from components.metrics import BENCHMARK_MODELS_OVERVIEW
from config import (
    ACADEMIC_CONTEXT,
    COUNTRY_METADATA,
    COUNTRY_ORDER,
    HORIZONS_DAYS,
    PROJECT_DESCRIPTION,
    PROJECT_TITLE,
    RESEARCH_OBJECTIVES,
)
from utils.data_loader import (
    get_well_overview_table,
    load_final_results_summary,
    validate_all_datasets,
)


def _kpi_card_html(label: str, value: str, sub: str) -> str:
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        "</div>"
    )


def render_home_page() -> None:
    """Render the polished Research Home Dashboard."""
    validation = validate_all_datasets()
    well_df = get_well_overview_table()
    summary_df = load_final_results_summary()
    overall_df = summary_df[summary_df["Aggregation_Scope"] == "Overall"].sort_values("Rank_MAE")
    top_row = overall_df.iloc[0]
    zs_row = overall_df[overall_df["Family"] == "Zero-Shot TSFM"].sort_values("Rank_MAE").iloc[0]
    nhits_row = overall_df[overall_df["Model"] == "QuantileNHiTS"].iloc[0]

    # Hero Section
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">{html.escape(ACADEMIC_CONTEXT)}</div>
            <h1 class="hero-title">{html.escape(PROJECT_TITLE)}</h1>
            <p class="hero-desc">{html.escape(PROJECT_DESCRIPTION)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Research KPI Strip (pulled dynamically from verified CSVs)
    total_genuine = int(well_df["Genuine_Observed_Count"].sum())
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            _kpi_card_html(
                "Monitoring Network",
                f"{validation['total_wells']} Wells / 4 Countries",
                f"{total_genuine:,} genuine measurements (m)",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            _kpi_card_html(
                "Benchmarked Models",
                f"{validation['total_models']} Models",
                f"{validation['total_probabilistic_models']} probabilistic + 3 naive baselines",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            _kpi_card_html(
                "Evaluation Protocol",
                f"{validation['total_test_targets']:,} Test Targets",
                f"222 origins · leads {list(HORIZONS_DAYS)} d",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            _kpi_card_html(
                "Top Ranked Model (#1 MAE)",
                str(top_row["Model"]),
                f"MAE {top_row['MAE_m']:.4f} m · Cal PICP80 {top_row['PICP_80_Cal_Pct']:.2f}%",
            ),
            unsafe_allow_html=True,
        )

    # Key Research Highlights
    st.markdown('<div class="section-heading">Key Verified Research Findings</div>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown(
            f"""
            <div class="highlight-card">
                <div class="objective-id">Finding 1 · Overall Leader</div>
                <div class="objective-title">{html.escape(str(top_row['Model']))} Ranks #1</div>
                <div class="objective-text">
                    Leads all 10 models across every overall metric:
                    <b>MAE = {top_row['MAE_m']:.4f} m</b>, <b>RMSE = {top_row['RMSE_m']:.4f} m</b>,
                    <b>MASE = {top_row['MASE']:.4f}</b>, and <b>Calibrated WIS = {top_row['WIS_Cal_m']:.4f} m</b>,
                    winning <b>{int(top_row['Beats_Best_Baseline_WellHorizon_Count'])}/25</b> well-horizon baseline comparisons.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f"""
            <div class="highlight-card">
                <div class="objective-id">Finding 2 · Zero-Shot Transfer</div>
                <div class="objective-title">Pretrained TSFMs Beat Local DL & Baselines</div>
                <div class="objective-text">
                    Without groundwater-specific training, <b>{html.escape(str(zs_row['Model']))}</b> achieves
                    <b>MAE = {zs_row['MAE_m']:.4f} m</b> (#2 overall), and all 4 TSFMs outperform local
                    deep learning (`0.3342–0.3720 m`) and naive baselines (`0.3617–0.4519 m`).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h3:
        st.markdown(
            f"""
            <div class="highlight-card">
                <div class="objective-id">Finding 3 · Conformal Calibration</div>
                <div class="objective-title">Horizon-Wise CQR Restores 80% Coverage</div>
                <div class="objective-text">
                    Pre-test CQR moves all 4 TSFMs into <b>80.63%–81.45%</b> Test coverage inside 95% block CIs
                    with <b>0.00e+00 m</b> point-prediction drift, while honestly exposing undercoverage on
                    <b>QuantileNHiTS ({nhits_row['PICP_80_Cal_Pct']:.2f}%)</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Three Research Objectives
    st.markdown('<div class="section-heading">Research Objectives</div>', unsafe_allow_html=True)
    obj_cols = st.columns(len(RESEARCH_OBJECTIVES))
    for col, obj in zip(obj_cols, RESEARCH_OBJECTIVES):
        with col:
            st.markdown(
                f"""
                <div class="objective-card">
                    <div class="objective-id">{html.escape(obj['id'])}</div>
                    <div class="objective-title">{html.escape(obj['title'])}</div>
                    <div class="objective-text">{html.escape(obj['detail'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Four Country Cards covering all Five Monitoring Wells
    st.markdown(
        '<div class="section-heading">Dataset Overview — Four Countries & Five Monitoring Wells</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Scope note: This benchmark evaluates five specific point monitoring wells from the public "
        "gwmodeling/challenge archive (Netherlands: 1, Germany: 1, Sweden: 2, USA: 1), not national grids."
    )

    row1 = st.columns(2)
    row2 = st.columns(2)
    card_slots = [row1[0], row1[1], row2[0], row2[1]]

    for col, country in zip(card_slots, COUNTRY_ORDER):
        cmeta = COUNTRY_METADATA[country]
        c_wells = well_df[well_df["Country"] == country]
        well_count = len(c_wells)
        well_blocks_html = []
        for _, wr in c_wells.iterrows():
            well_blocks_html.append(
                f"""
                <div class="well-block">
                    <div class="well-title">{html.escape(str(wr['Well']))} · {html.escape(str(wr['Sampling_Type']))} Sampling</div>
                    <div class="well-meta">
                        <strong>Aquifer:</strong> {html.escape(str(wr['Aquifer_Confinement']))} — {html.escape(str(wr['Geological_Formation']))}<br/>
                        <strong>Location:</strong> {html.escape(str(wr['Location_Region']))} (<span class="mono">{wr['Latitude']:.4f}, {wr['Longitude']:.4f}</span>)<br/>
                        <strong>Observed Span:</strong> <span class="mono">{html.escape(str(wr['Full_Start']))}</span> to <span class="mono">{html.escape(str(wr['Full_End']))}</span> ({int(wr['Genuine_Observed_Count']):,} measured points)<br/>
                        <strong>Test Window:</strong> {int(wr['Test_Origins'])} valid origins · {int(wr['Test_Matched_Targets'])} matched observed targets
                    </div>
                </div>
                """
            )

        with col:
            st.markdown(
                f"""
                <div class="country-card">
                    <div class="country-header">
                        <div class="country-name">{html.escape(str(cmeta['flag']))} {html.escape(country)}</div>
                        <span class="well-count-pill">{well_count} {'Well' if well_count == 1 else 'Wells'}</span>
                    </div>
                    <div class="country-sub">{html.escape(str(cmeta['coverage_note']))}</div>
                    {''.join(well_blocks_html)}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Ten Benchmarked Models Overview
    st.markdown('<div class="section-heading">Ten Benchmarked Models Across Four Model Families</div>', unsafe_allow_html=True)
    models_merged = pd.DataFrame(BENCHMARK_MODELS_OVERVIEW).merge(
        overall_df[["Model", "Rank_MAE", "MAE_m", "WIS_Cal_m", "PICP_80_Cal_Pct"]],
        on="Model",
        how="left",
    ).sort_values("Rank_MAE")
    st.dataframe(
        models_merged[["Rank_MAE", "Model", "Family", "Intervals", "MAE_m", "WIS_Cal_m", "PICP_80_Cal_Pct", "Spec"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Rank_MAE": st.column_config.NumberColumn("Rank (MAE)", format="%d"),
            "MAE_m": st.column_config.NumberColumn("Overall MAE (m)", format="%.4f"),
            "WIS_Cal_m": st.column_config.NumberColumn("Cal WIS (m)", format="%.4f"),
            "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
            "Spec": st.column_config.TextColumn("Architecture / Method Specification"),
        },
    )

    # Read-Only Data Integrity Status Drawer
    st.markdown('<div class="section-heading">Verified Research Data Status (Read-Only)</div>', unsafe_allow_html=True)
    if validation["passed"]:
        st.success(
            f"All {len(validation['checks'])} dataset and prediction-schema validation checks passed "
            f"({validation['total_models']} models, {validation['total_wells']} wells, "
            f"{validation['total_test_targets']:,} matched Test targets)."
        )
    else:
        st.error("One or more dataset validation checks failed. Inspect details below.")

    with st.expander("View loaded CSV inventory & schema validation checks"):
        st.dataframe(validation["checks"], width="stretch", hide_index=True)
        st.dataframe(
            well_df[
                [
                    "Country", "Well", "Sampling_Type", "Latitude", "Longitude",
                    "Full_Start", "Full_End", "Genuine_Observed_Count",
                    "Test_Origins", "Test_Matched_Targets",
                ]
            ],
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    render_home_page()

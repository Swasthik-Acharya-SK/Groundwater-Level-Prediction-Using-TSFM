"""Phase 2 (Portfolio Redesign) — Home Overview with responsive grid, clear hierarchy, and zero duplication."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from components.metrics import BENCHMARK_MODELS_OVERVIEW, metric_card_html
from config import (
    ACADEMIC_CONTEXT,
    COUNTRY_METADATA,
    COUNTRY_ORDER,
    HORIZONS_DAYS,
    PROJECT_DESCRIPTION,
    RESEARCH_OBJECTIVES,
)
from utils.data_loader import (
    get_well_overview_table,
    load_final_results_summary,
    validate_all_datasets,
)


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never interprets HTML as code blocks."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_home_page() -> None:
    """Render the portfolio-inspired Research Home Overview cleanly without duplicate clutter."""
    validation = validate_all_datasets()
    well_df = get_well_overview_table()
    summary_df = load_final_results_summary()
    overall_df = summary_df[summary_df["Aggregation_Scope"] == "Overall"].sort_values("Rank_MAE").copy()

    top_row = overall_df.iloc[0]
    zs_row = overall_df[overall_df["Family"] == "Zero-Shot TSFM"].sort_values("Rank_MAE").iloc[0]
    dl_rows = overall_df[overall_df["Family"] == "Local DL"]
    base_rows = overall_df[overall_df["Family"] == "Baseline"]
    tsfm_rows = overall_df[overall_df["Family"].isin(["Fine-Tuned TSFM", "Zero-Shot TSFM"])]
    nhits_row = overall_df[overall_df["Model"] == "QuantileNHiTS"].iloc[0]

    total_genuine = int(well_df["Genuine_Observed_Count"].sum())
    leads_txt = ", ".join(str(h) for h in HORIZONS_DAYS)

    # Scoped responsive CSS grid rules for Home Overview hero & multi-breakpoint cards (1920/1366/768/390)
    st.markdown(
        """
        <style>
        .gw-home-hero-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.85fr) minmax(260px, 0.95fr);
            gap: 1.25rem;
            align-items: stretch;
            margin-bottom: 1.1rem;
        }
        .gw-home-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            margin-bottom: 0.45rem;
        }
        .gw-home-three-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
        }
        .gw-home-country-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 1rem;
        }
        .hero-badge .status-dot {
            flex-shrink: 0;
        }
        @media (max-width: 1120px) {
            .gw-home-hero-grid {
                grid-template-columns: 1fr;
            }
            .gw-home-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .gw-home-three-grid {
                grid-template-columns: 1fr;
            }
            .gw-home-country-grid {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 640px) {
            .gw-home-kpi-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. Portfolio-Inspired Hero Section + 2. Core Research KPI Strip
    st.markdown(
        _html_block(
            f"""
            <div class="gw-home-hero-grid">
                <div class="hero-card reveal" style="height:100%;margin-bottom:0;">
                    <div class="hero-badge">
                        <span class="status-dot"></span>
                        <span>{html.escape(ACADEMIC_CONTEXT)}</span>
                    </div>
                    <h1 class="hero-title" style="margin-bottom:0.75rem;">
                        Groundwater Level Prediction Using
                        <span class="hero-gradient">Time Series Foundation Models</span>:
                        Accuracy and Prediction-Interval Calibration for Daily Forecasts from One Week to One Year
                    </h1>
                    <p class="hero-desc" style="margin-bottom:0.95rem;">
                        {html.escape(PROJECT_DESCRIPTION)}
                    </p>
                    <div style="display:flex;flex-wrap:wrap;gap:0.55rem;">
                        <span class="well-count-pill">222 Rolling Origins</span>
                        <span class="well-count-pill">Leads: {html.escape(leads_txt)} d</span>
                        <span class="well-count-pill">Causal Zero-Leakage CQR</span>
                    </div>
                </div>
                <div class="glass-panel reveal" style="border-radius:16px;padding:1.25rem 1.2rem;height:100%;display:flex;flex-direction:column;justify-content:space-between;align-items:center;text-align:center;overflow:hidden;">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;letter-spacing:0.08em;text-transform:uppercase;color:#67e8f9;font-weight:600;">
                        Benchmark Leader Telemetry
                    </div>
                    <div class="hero-orb" style="width:154px;height:154px;margin:0.85rem auto;">
                        <div class="orb-ring"></div>
                        <div class="orb-ring two"></div>
                        <div class="orb-core" style="width:42px;height:42px;"></div>
                    </div>
                    <div style="width:100%;">
                        <div style="font-size:1.05rem;font-weight:700;color:#ffffff;margin-bottom:0.2rem;">
                            {html.escape(str(top_row['Model']))}
                        </div>
                        <div class="mono" style="font-size:0.8rem;color:#93c5fd;margin-bottom:0.55rem;">
                            MAE {top_row['MAE_m']:.4f} m · KGE {top_row['Well_or_MeanWell_KGE']:.4f} · Cal WIS {top_row['WIS_Cal_m']:.4f} m
                        </div>
                        <div style="display:flex;justify-content:center;gap:0.45rem;flex-wrap:wrap;">
                            <span class="well-count-pill">{int(top_row['Beats_Best_Baseline_WellHorizon_Count'])}/25 Baseline Wins</span>
                            <span class="well-count-pill">PICP80 {top_row['PICP_80_Cal_Pct']:.2f}%</span>
                        </div>
                    </div>
                </div>
            </div>
            <div class="gw-home-kpi-grid">
                {metric_card_html("Monitoring Network", f"{validation['total_wells']} Wells / 4 Countries", f"{total_genuine:,} genuine observations (m)")}
                {metric_card_html("Benchmarked Models", f"{validation['total_models']} Models", f"{validation['total_probabilistic_models']} probabilistic + 3 naive baselines")}
                {metric_card_html("Matched Test Targets", f"{validation['total_test_targets']:,} Targets", f"222 valid origins · leads [{leads_txt}] d")}
                {metric_card_html("#1 Ranked Model (MAE)", str(top_row["Model"]), f"MAE {top_row['MAE_m']:.4f} m · Cal PICP80 {top_row['PICP_80_Cal_Pct']:.2f}%")}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 3. Verified Research Findings
    st.markdown('<div class="section-heading">Key Verified Research Findings</div>', unsafe_allow_html=True)
    st.markdown(
        _html_block(
            f"""
            <div class="gw-home-three-grid">
                <div class="highlight-card reveal">
                    <div class="objective-id">Finding 1 · Overall Leader</div>
                    <div class="objective-title">{html.escape(str(top_row['Model']))} Ranks #1</div>
                    <div class="objective-text">
                        Leads all 10 models on every aggregate metric: <b>MAE = {top_row['MAE_m']:.4f} m</b>,
                        <b>RMSE = {top_row['RMSE_m']:.4f} m</b>, <b>MASE = {top_row['MASE']:.4f}</b>, and
                        <b>Calibrated WIS = {top_row['WIS_Cal_m']:.4f} m</b>, winning
                        <b>{int(top_row['Beats_Best_Baseline_WellHorizon_Count'])}/25</b> well × horizon comparisons.
                    </div>
                </div>
                <div class="highlight-card reveal">
                    <div class="objective-id">Finding 2 · Zero-Shot Transfer</div>
                    <div class="objective-title">Pretrained TSFMs Beat Local DL & Baselines</div>
                    <div class="objective-text">
                        Without groundwater-specific training, <b>{html.escape(str(zs_row['Model']))}</b> achieves
                        <b>MAE = {zs_row['MAE_m']:.4f} m</b> (#2 overall), and all 4 TSFMs
                        (<b>{tsfm_rows['MAE_m'].min():.4f}–{tsfm_rows['MAE_m'].max():.4f} m</b>) beat local DL
                        (<b>{dl_rows['MAE_m'].min():.4f}–{dl_rows['MAE_m'].max():.4f} m</b>) and baselines
                        (<b>{base_rows['MAE_m'].min():.4f}–{base_rows['MAE_m'].max():.4f} m</b>).
                    </div>
                </div>
                <div class="highlight-card reveal">
                    <div class="objective-id">Finding 3 · Conformal Calibration</div>
                    <div class="objective-title">Horizon-Wise CQR Restores 80% Coverage</div>
                    <div class="objective-text">
                        Pre-test CQR moves all 4 TSFMs from raw undercoverage
                        (<b>{tsfm_rows['PICP_80_Raw_Pct'].min():.2f}%–{tsfm_rows['PICP_80_Raw_Pct'].max():.2f}%</b>) to
                        <b>{tsfm_rows['PICP_80_Cal_Pct'].min():.2f}%–{tsfm_rows['PICP_80_Cal_Pct'].max():.2f}%</b>
                        Test coverage with <b>0.00e+00 m</b> Q50 drift, while exposing undercoverage on
                        <b>QuantileNHiTS ({nhits_row['PICP_80_Cal_Pct']:.2f}%)</b>.
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 4. Research Objectives
    st.markdown('<div class="section-heading">Research Objectives</div>', unsafe_allow_html=True)
    obj_cards = "".join(
        _html_block(
            f"""
            <div class="objective-card reveal">
                <div class="objective-id">{html.escape(obj['id'])}</div>
                <div class="objective-title">{html.escape(obj['title'])}</div>
                <div class="objective-text">{html.escape(obj['detail'])}</div>
            </div>
            """
        )
        for obj in RESEARCH_OBJECTIVES
    )
    st.markdown(f'<div class="gw-home-three-grid">{obj_cards}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-line"></div>', unsafe_allow_html=True)

    # 5. Study Network — Four Countries & Five Monitoring Wells
    st.markdown(
        '<div class="section-heading">Study Network — Four Countries & Five Monitoring Wells</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Point-level sites from the public gwmodeling/challenge dataset "
        "(Netherlands: 1, Germany: 1, Sweden: 2, USA: 1; not nationwide groundwater averages)."
    )

    country_cards_html = []
    for country in COUNTRY_ORDER:
        cmeta = COUNTRY_METADATA[country]
        c_wells = well_df[well_df["Country"] == country]
        well_count = len(c_wells)
        well_blocks_html = []
        for _, wr in c_wells.iterrows():
            well_blocks_html.append(
                _html_block(
                    f"""
                    <div class="well-block">
                        <div class="well-title">{html.escape(str(wr['Well']))} · {html.escape(str(wr['Sampling_Type']))} Sampling</div>
                        <div class="well-meta">
                            <strong>Aquifer:</strong> {html.escape(str(wr['Aquifer_Confinement']))} — {html.escape(str(wr['Geological_Formation']))}<br/>
                            <strong>Location:</strong> {html.escape(str(wr['Location_Region']))} (<span class="mono">{wr['Latitude']:.4f}, {wr['Longitude']:.4f}</span>)<br/>
                            <strong>Genuine Span:</strong> <span class="mono">{html.escape(str(wr['Full_Start']))}</span> to <span class="mono">{html.escape(str(wr['Full_End']))}</span> ({int(wr['Genuine_Observed_Count']):,} obs · {int(wr['Test_Matched_Targets'])} Test targets)
                        </div>
                    </div>
                    """
                )
            )
        country_cards_html.append(
            _html_block(
                f"""
                <div class="country-card reveal">
                    <div class="country-header">
                        <div class="country-name">{html.escape(str(cmeta['flag']))} {html.escape(country)}</div>
                        <span class="well-count-pill">{well_count} {'Well' if well_count == 1 else 'Wells'}</span>
                    </div>
                    <div class="country-sub">{html.escape(str(cmeta['coverage_note']))}</div>
                    {''.join(well_blocks_html)}
                </div>
                """
            )
        )

    st.markdown(f'<div class="gw-home-country-grid">{"".join(country_cards_html)}</div>', unsafe_allow_html=True)

    # 6. Benchmarked Models Performance Summary Table
    st.markdown('<div class="section-heading">Model Performance Overview (All 10 Models · n = 1,105 Targets)</div>', unsafe_allow_html=True)
    models_merged = (
        pd.DataFrame(BENCHMARK_MODELS_OVERVIEW)
        .merge(
            overall_df[
                [
                    "Model", "Rank_MAE", "MAE_m", "RMSE_m", "MASE",
                    "Well_or_MeanWell_KGE", "WIS_Cal_m", "PICP_80_Cal_Pct",
                ]
            ],
            on="Model",
            how="left",
        )
        .sort_values("Rank_MAE")
    )
    st.dataframe(
        models_merged[
            [
                "Rank_MAE", "Model", "Family", "Intervals",
                "MAE_m", "RMSE_m", "MASE", "Well_or_MeanWell_KGE",
                "WIS_Cal_m", "PICP_80_Cal_Pct", "Spec",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "Rank_MAE": st.column_config.NumberColumn("Rank", format="%d"),
            "MAE_m": st.column_config.NumberColumn("MAE (m)", format="%.4f"),
            "RMSE_m": st.column_config.NumberColumn("RMSE (m)", format="%.4f"),
            "MASE": st.column_config.NumberColumn("MASE", format="%.4f"),
            "Well_or_MeanWell_KGE": st.column_config.NumberColumn("Mean KGE", format="%.4f"),
            "WIS_Cal_m": st.column_config.NumberColumn("Cal WIS (m)", format="%.4f"),
            "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
            "Spec": st.column_config.TextColumn("Architecture / Method Specification"),
        },
    )

    # 7. Read-Only Research Data Integrity Audit
    st.markdown('<div class="section-heading">Read-Only Data Integrity Status</div>', unsafe_allow_html=True)
    if validation["passed"]:
        st.success(
            f"All {len(validation['checks'])} schema and benchmark integrity checks passed across "
            f"{validation['total_models']} models, {validation['total_wells']} monitoring wells, and "
            f"{validation['total_test_targets']:,} genuine Test observations."
        )
    else:
        st.error("Dataset integrity check failed; inspect diagnostic checks below.")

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

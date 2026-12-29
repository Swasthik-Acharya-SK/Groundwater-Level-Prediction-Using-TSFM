"""Phase 5 (Portfolio Redesign) — Evaluation & Conformal Calibration Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import (
    plot_horizon_curves,
    plot_overall_metric_bar,
    plot_raw_vs_cal_picp80,
    plot_raw_vs_cal_wis,
)
from components.metrics import (
    FAMILY_COLORS,
    METRIC_GLOSSARY,
    PRIMARY_MODEL,
    metric_card_html,
    render_chart_caption,
    render_page_header,
)
from config import ALL_WELLS
from utils.data_loader import load_final_results_summary


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_evaluation_dashboard() -> None:
    """Render the responsive Evaluation & CQR Calibration dashboard from authoritative Test metrics."""
    render_page_header(
        badge="Phase 6 · Full Test Benchmark & CQR Calibration",
        title="Evaluation & Prediction-Interval Calibration Dashboard",
        subtitle=(
            "Authoritative Test-period evaluation across all 10 models (222 valid Test origins · "
            "1,105 matched genuine observations) sourced directly from Final_Results_Summary.csv."
        ),
    )

    st.markdown(
        _html_block(
            """
            <style>
            .gw-ev-kpi-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.9rem;
                margin-bottom: 1rem;
            }
            .gw-ev-kpi-grid .kpi-value {
                font-size: 1.12rem;
                word-break: break-word;
            }
            .gw-ev-panel-head {
                font-size: 0.96rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.14rem;
            }
            .gw-ev-panel-sub {
                font-size: 0.78rem;
                color: #94a3b8;
                margin-bottom: 0.55rem;
            }
            @media (max-width: 1120px) {
                .gw-ev-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
                    flex-direction: column !important;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    width: 100% !important;
                    flex: 1 1 100% !important;
                }
            }
            @media (max-width: 640px) {
                .gw-ev-kpi-grid {
                    grid-template-columns: 1fr;
                }
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )

    df = load_final_results_summary()
    overall_df = df[df["Aggregation_Scope"] == "Overall"].sort_values("Rank_MAE").copy()
    horizon_df = df[df["Aggregation_Scope"] == "Horizon_Wise"].copy()
    well_df = df[df["Aggregation_Scope"] == "Well_Wise"].copy()
    prob_overall = overall_df[overall_df["Is_Probabilistic"].astype(bool)].copy()

    best_overall = overall_df.iloc[0]
    best_zs = overall_df[overall_df["Family"] == "Zero-Shot TSFM"].sort_values("Rank_MAE").iloc[0]

    # Section 1 — Benchmark KPI Summary Strip
    st.markdown(
        _html_block(
            f"""
            <div class="gw-ev-kpi-grid">
                {metric_card_html("#1 Overall Model", str(best_overall["Model"]), f"MAE = {best_overall['MAE_m']:.4f} m · RMSE = {best_overall['RMSE_m']:.4f} m")}
                {metric_card_html("#1 Zero-Shot TSFM", str(best_zs["Model"]), f"MAE = {best_zs['MAE_m']:.4f} m · MASE = {best_zs['MASE']:.4f}")}
                {metric_card_html("Best Mean-Well KGE", f"{best_overall['Well_or_MeanWell_KGE']:.4f}", f"{best_overall['Model']} (beats baselines {int(best_overall['Beats_Best_Baseline_WellHorizon_Count'])}/25 pairs)")}
                {metric_card_html("Best Calibrated WIS / PICP80", f"{best_overall['WIS_Cal_m']:.4f} m", f"PICP80: {best_overall['PICP_80_Raw_Pct']:.2f}% -> {best_overall['PICP_80_Cal_Pct']:.2f}%")}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Technical Metric Guide (MAE, RMSE, MASE, KGE, WIS, PICP80)"):
        for k, v in METRIC_GLOSSARY.items():
            st.markdown(f"- **{k}:** {v}")

    # Section 2 — Multi-Scope Interactive Evaluation Views
    st.markdown(
        '<div class="section-heading reveal">Multi-Scope Test Performance & Calibration Analysis</div>',
        unsafe_allow_html=True,
    )
    tab_ov, tab_hz, tab_wl, tab_cal = st.tabs(
        [
            "1. Overall Leaderboard (10 Models)",
            "2. Horizon-Wise (7–365d)",
            "3. Well-Wise Performance (5 Wells)",
            "4. Interval Calibration (WIS & PICP80)",
        ]
    )

    with tab_ov:
        st.markdown(
            '<div class="section-heading reveal">Aggregate Point & Skill Metrics Across All 10 Models</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.plotly_chart(
                plot_overall_metric_bar(overall_df, "MAE_m", "Overall MAE (m, Lower Is Better)", "MAE (m)", ascending=True),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                plot_overall_metric_bar(overall_df, "Well_or_MeanWell_KGE", "Mean-Well KGE (Higher Is Better)", "Mean-Well KGE", ascending=False),
                width="stretch",
            )

        c3, c4 = st.columns(2, gap="medium")
        with c3:
            st.plotly_chart(
                plot_overall_metric_bar(overall_df, "RMSE_m", "Overall RMSE (m, Lower Is Better)", "RMSE (m)", ascending=True),
                width="stretch",
            )
        with c4:
            st.plotly_chart(
                plot_overall_metric_bar(overall_df, "MASE", "Overall MASE (Training-Only Scaling, < 1 Beats Naive)", "MASE", ascending=True),
                width="stretch",
            )

        render_chart_caption(
            "Leaderboard takeaway: All 4 foundation models (teal/blue) achieve lower MAE (0.2664–0.3296 m) and MASE (0.6768–0.8407) "
            "than all 3 locally trained deep-learning models (purple, 0.3342–0.3720 m) and naive baselines (slate, 0.3617–0.4519 m)."
        )

        st.markdown(
            '<div class="section-heading reveal">Overall 10-Model Leaderboard Table (n = 1,105 Targets per Model)</div>',
            unsafe_allow_html=True,
        )
        ov_cols = [
            "Rank_MAE", "Model", "Family", "Samples", "MAE_m", "RMSE_m", "MASE",
            "Well_or_MeanWell_KGE", "WIS_Raw_m", "WIS_Cal_m",
            "PICP_80_Raw_Pct", "PICP_80_Cal_Pct", "Calibration_Status_80",
        ]
        with st.container(border=True):
            st.markdown(
                '<div class="gw-ev-panel-head">Authoritative Overall Benchmark Metrics</div>'
                '<div class="gw-ev-panel-sub">Deterministic baselines list NaN/N/A on probabilistic interval metrics.</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                overall_df[ov_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank_MAE": st.column_config.NumberColumn("Rank (MAE)", format="%d"),
                    "MAE_m": st.column_config.NumberColumn("MAE (m)", format="%.4f"),
                    "RMSE_m": st.column_config.NumberColumn("RMSE (m)", format="%.4f"),
                    "MASE": st.column_config.NumberColumn("MASE", format="%.4f"),
                    "Well_or_MeanWell_KGE": st.column_config.NumberColumn("Mean-Well KGE", format="%.4f"),
                    "WIS_Raw_m": st.column_config.NumberColumn("WIS Raw (m)", format="%.4f"),
                    "WIS_Cal_m": st.column_config.NumberColumn("WIS Cal (m)", format="%.4f"),
                    "PICP_80_Raw_Pct": st.column_config.NumberColumn("Raw PICP80 (%)", format="%.2f%%"),
                    "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
                },
            )

    with tab_hz:
        horizon_df["Horizon_Days"] = horizon_df["Horizon_Days"].astype(int)
        st.markdown(
            '<div class="section-heading reveal">Forecast Error Evolution Across 7 to 365 Days</div>',
            unsafe_allow_html=True,
        )
        hc1, hc2 = st.columns(2, gap="medium")
        with hc1:
            st.plotly_chart(
                plot_horizon_curves(horizon_df, "MAE_m", "MAE (m)", "Horizon-Wise MAE (7 to 365 Days)"),
                width="stretch",
            )
        with hc2:
            st.plotly_chart(
                plot_horizon_curves(horizon_df, "RMSE_m", "RMSE (m)", "Horizon-Wise RMSE (7 to 365 Days)"),
                width="stretch",
            )

        hc3, hc4 = st.columns(2, gap="medium")
        with hc3:
            st.plotly_chart(
                plot_horizon_curves(horizon_df, "MASE", "MASE", "Horizon-Wise MASE (7 to 365 Days)"),
                width="stretch",
            )
        with hc4:
            st.plotly_chart(
                plot_horizon_curves(horizon_df, "Well_or_MeanWell_KGE", "Mean-Well KGE", "Horizon-Wise Mean-Well KGE (7 to 365 Days)"),
                width="stretch",
            )

        render_chart_caption(
            "Lead-time insight: Short-term Persistence is competitive at 7d (0.1016 m MAE) but degrades steeply by 90–180d (0.6495–0.8314 m), "
            "whereas Chronos-2 Global LoRA maintains the lowest MAE across all 5 lead times (0.0707 m at 7d to 0.3660 m at 365d)."
        )

        with st.container(border=True):
            sel_h = st.selectbox(
                "Filter table by horizon (days)",
                options=["ALL", 7, 30, 90, 180, 365],
                key="eval_h_filter",
                help="Show all 5 horizons or inspect a single lead time across all 10 models.",
            )
            htab = horizon_df if sel_h == "ALL" else horizon_df[horizon_df["Horizon_Days"] == int(sel_h)]
            st.dataframe(
                htab[
                    [
                        "Horizon_Days", "Model", "Family", "Samples",
                        "MAE_m", "RMSE_m", "MASE", "Well_or_MeanWell_KGE",
                        "WIS_Raw_m", "WIS_Cal_m", "PICP_80_Raw_Pct", "PICP_80_Cal_Pct",
                        "Calibration_Status_80",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Horizon_Days": st.column_config.NumberColumn("Horizon (d)", format="%d"),
                    "MAE_m": st.column_config.NumberColumn("MAE (m)", format="%.4f"),
                    "RMSE_m": st.column_config.NumberColumn("RMSE (m)", format="%.4f"),
                    "MASE": st.column_config.NumberColumn("MASE", format="%.4f"),
                    "Well_or_MeanWell_KGE": st.column_config.NumberColumn("Mean-Well KGE", format="%.4f"),
                    "WIS_Raw_m": st.column_config.NumberColumn("WIS Raw (m)", format="%.4f"),
                    "WIS_Cal_m": st.column_config.NumberColumn("WIS Cal (m)", format="%.4f"),
                    "PICP_80_Raw_Pct": st.column_config.NumberColumn("Raw PICP80 (%)", format="%.2f%%"),
                    "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
                },
            )

    with tab_wl:
        st.markdown(
            '<div class="section-heading reveal">Hydrogeological Regime Comparison Across All 5 Monitoring Wells</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            wc1, wc2 = st.columns(2, gap="medium")
            with wc1:
                sel_well = st.selectbox(
                    "Select Well to Inspect (or All 5 Wells)",
                    options=["ALL"] + list(ALL_WELLS),
                    key="eval_w_filter",
                    help="Compare all 5 monitoring wells together or isolate one aquifer well.",
                )
            with wc2:
                metric_pick = st.selectbox(
                    "Well Comparison Chart Metric",
                    options=["MAE_m", "RMSE_m", "MASE", "Well_or_MeanWell_KGE", "WIS_Cal_m", "PICP_80_Cal_Pct"],
                    index=0,
                    key="eval_w_metric",
                    help="Choose which accuracy or probabilistic metric to plot across wells.",
                )

        wtab = well_df if sel_well == "ALL" else well_df[well_df["Well"] == sel_well]
        chart_df = wtab[wtab[metric_pick].notna()].copy()
        if sel_well == "ALL":
            st.plotly_chart(_plot_well_grouped(chart_df, metric_pick), width="stretch")
        else:
            asc = metric_pick in ("MAE_m", "RMSE_m", "MASE", "WIS_Cal_m")
            st.plotly_chart(
                plot_overall_metric_bar(chart_df, metric_pick, f"{sel_well} — {metric_pick} Across Models", metric_pick, ascending=asc),
                width="stretch",
            )

        render_chart_caption(
            "Aquifer heterogeneity insight: Local DL (QuantileLSTM) performs strongly on daily Germany (0.1377 m MAE) and USA (0.4250 m), "
            "but degrades sharply on weekly Sweden_1 (0.3512 m), whereas Chronos-2 Global LoRA stays strong across both daily and weekly regimes."
        )

        with st.container(border=True):
            st.dataframe(
                wtab[
                    [
                        "Well", "Model", "Family", "Samples",
                        "MAE_m", "RMSE_m", "MASE", "Well_or_MeanWell_KGE",
                        "WIS_Raw_m", "WIS_Cal_m", "PICP_80_Raw_Pct", "PICP_80_Cal_Pct",
                        "Calibration_Status_80",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "MAE_m": st.column_config.NumberColumn("MAE (m)", format="%.4f"),
                    "RMSE_m": st.column_config.NumberColumn("RMSE (m)", format="%.4f"),
                    "MASE": st.column_config.NumberColumn("MASE", format="%.4f"),
                    "Well_or_MeanWell_KGE": st.column_config.NumberColumn("Well KGE", format="%.4f"),
                    "WIS_Raw_m": st.column_config.NumberColumn("WIS Raw (m)", format="%.4f"),
                    "WIS_Cal_m": st.column_config.NumberColumn("WIS Cal (m)", format="%.4f"),
                    "PICP_80_Raw_Pct": st.column_config.NumberColumn("Raw PICP80 (%)", format="%.2f%%"),
                    "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
                },
            )

    with tab_cal:
        st.markdown(
            _html_block(
                """
                <div class="highlight-card reveal" style="margin-bottom:1.1rem;">
                    <div class="objective-id">Step 9B / 9C Conformal Calibration Findings</div>
                    <div class="objective-title">Nominal 80% Coverage vs. Observed Empirical Coverage (Horizon-Wise CQR)</div>
                    <div class="objective-text">
                        • <b>Nominal Target (80%):</b> A calibrated <code>[Q10, Q90]</code> interval should contain ~80% of unseen Test targets.<br/>
                        • <b>Raw vs. Calibrated TSFMs:</b> Before calibration, all 7 probabilistic models undercover (<b>59.46%–76.92%</b>).
                        Applying frozen pre-test <code>Horizon_Wise</code> CQR brings <b>all 4 TSFMs (80.63%–81.45%)</b> inside their
                        <code>L=3</code> origin-block 95% confidence intervals while lowering <code>WIS</code> in <b>6/7</b> probabilistic models
                        and keeping <code>Q50</code> point accuracy invariant (<code>0.00e+00 m</code> diff).<br/>
                        • <b>Honest Limitations:</b> Marginal calibration across the 5-well pool does not guarantee conditional coverage in every stratum —
                        <b>QuantileNHiTS remains UNDERCOVERING at 70.59%</b>, and local DL models uncover on weekly <code>Sweden_1</code> (<b>48.98%–52.65%</b>).
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        cc1, cc2 = st.columns(2, gap="medium")
        with cc1:
            st.plotly_chart(plot_raw_vs_cal_picp80(prob_overall), width="stretch")
        with cc2:
            st.plotly_chart(plot_raw_vs_cal_wis(prob_overall), width="stretch")

        render_chart_caption(
            "Calibration chart note: Error bars on Calibrated PICP80 show L=3 origin-block bootstrap 95% confidence intervals (B=2,000). "
            "Chronos-2 Global LoRA achieves both the lowest calibrated WIS (0.2028 m) and near-nominal 80% coverage (81.36%)."
        )

        st.markdown(
            '<div class="section-heading reveal">Raw vs. Calibrated Uncertainty Summary (7 Probabilistic Models)</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.dataframe(
                prob_overall[
                    [
                        "Rank_WIS", "Model", "WIS_Raw_m", "WIS_Cal_m", "Delta_WIS_Pct",
                        "PICP_80_Raw_Pct", "PICP_80_Cal_Pct", "Delta_PICP_80_pp",
                        "PICP_80_Cal_BlockCI95_Lo_Pct", "PICP_80_Cal_BlockCI95_Hi_Pct",
                        "Nominal_80_Inside_BlockCI95", "Mean_Width_80_Raw_m", "Mean_Width_80_Cal_m",
                        "Calibration_Status_80",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank_WIS": st.column_config.NumberColumn("Rank (WIS)", format="%d"),
                    "WIS_Raw_m": st.column_config.NumberColumn("WIS Raw (m)", format="%.4f"),
                    "WIS_Cal_m": st.column_config.NumberColumn("WIS Cal (m)", format="%.4f"),
                    "Delta_WIS_Pct": st.column_config.NumberColumn("WIS Change (%)", format="%+.2f%%"),
                    "PICP_80_Raw_Pct": st.column_config.NumberColumn("Raw PICP80 (%)", format="%.2f%%"),
                    "PICP_80_Cal_Pct": st.column_config.NumberColumn("Cal PICP80 (%)", format="%.2f%%"),
                    "Delta_PICP_80_pp": st.column_config.NumberColumn("Cov Gain (pp)", format="%+.2f"),
                    "PICP_80_Cal_BlockCI95_Lo_Pct": st.column_config.NumberColumn("CI95 Lo (%)", format="%.2f%%"),
                    "PICP_80_Cal_BlockCI95_Hi_Pct": st.column_config.NumberColumn("CI95 Hi (%)", format="%.2f%%"),
                    "Mean_Width_80_Raw_m": st.column_config.NumberColumn("Width Raw (m)", format="%.4f"),
                    "Mean_Width_80_Cal_m": st.column_config.NumberColumn("Width Cal (m)", format="%.4f"),
                },
            )


def _plot_well_grouped(well_df: pd.DataFrame, metric_col: str) -> go.Figure:
    """Plot dark-themed grouped bar chart comparing models across all 5 wells."""
    fig = go.Figure()
    for model, g in well_df.groupby("Model", sort=False):
        fam = str(g["Family"].iloc[0])
        is_primary = model == PRIMARY_MODEL
        fig.add_trace(
            go.Bar(
                name=model,
                x=g["Well"],
                y=g[metric_col],
                marker_color=FAMILY_COLORS.get(fam, "#64748b"),
                opacity=1.0 if is_primary else 0.80,
            )
        )
    fig.update_layout(
        title=dict(text=f"Well-Wise {metric_col} Across All 5 Monitoring Wells", font=dict(size=14, color="#ffffff")),
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color="#cbd5e1"),
        xaxis_title="Monitoring Well",
        yaxis_title=metric_col,
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(11, 22, 40, 0.80)",
        plot_bgcolor="rgba(7, 16, 31, 0.82)",
        height=515,
        margin=dict(l=60, r=24, t=60, b=138),
        xaxis=dict(showgrid=True, gridcolor="rgba(96, 165, 250, 0.12)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(96, 165, 250, 0.12)", zeroline=False),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="left",
            x=0,
            font=dict(color="#cbd5e1", size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor="#0b1628", bordercolor="#3b82f6", font=dict(color="#f8fafc", size=12)),
    )
    return fig


if __name__ == "__main__":
    render_evaluation_dashboard()
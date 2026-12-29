"""Phase 6 (Polished Phase 7) — Evaluation & Conformal Calibration Dashboard."""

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


def render_evaluation_dashboard() -> None:
    render_page_header(
        badge="Phase 6 · Full Test Benchmark & CQR Calibration",
        title="Evaluation & Prediction-Interval Calibration Dashboard",
        subtitle=(
            "Authoritative Test-period evaluation across all 10 models (222 valid Test origins · "
            "1,105 matched genuine observations) sourced directly from Final_Results_Summary.csv."
        ),
    )

    df = load_final_results_summary()
    overall_df = df[df["Aggregation_Scope"] == "Overall"].sort_values("Rank_MAE").copy()
    horizon_df = df[df["Aggregation_Scope"] == "Horizon_Wise"].copy()
    well_df = df[df["Aggregation_Scope"] == "Well_Wise"].copy()
    prob_overall = overall_df[overall_df["Is_Probabilistic"].astype(bool)].copy()

    best_overall = overall_df.iloc[0]
    best_zs = overall_df[overall_df["Family"] == "Zero-Shot TSFM"].sort_values("Rank_MAE").iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            metric_card_html("#1 Overall Model", str(best_overall["Model"]), f"MAE = {best_overall['MAE_m']:.4f} m · RMSE = {best_overall['RMSE_m']:.4f} m"),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            metric_card_html("#1 Zero-Shot TSFM", str(best_zs["Model"]), f"MAE = {best_zs['MAE_m']:.4f} m · MASE = {best_zs['MASE']:.4f}"),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            metric_card_html("Best Mean-Well KGE", f"{best_overall['Well_or_MeanWell_KGE']:.4f}", f"{best_overall['Model']} (beats baselines {int(best_overall['Beats_Best_Baseline_WellHorizon_Count'])}/25 pairs)"),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            metric_card_html("Best Calibrated WIS / PICP80", f"{best_overall['WIS_Cal_m']:.4f} m", f"PICP80: {best_overall['PICP_80_Raw_Pct']:.2f}% -> {best_overall['PICP_80_Cal_Pct']:.2f}%"),
            unsafe_allow_html=True,
        )

    with st.expander("Technical Metric Guide (MAE, RMSE, MASE, KGE, WIS, PICP80)"):
        for k, v in METRIC_GLOSSARY.items():
            st.markdown(f"- **{k}:** {v}")

    tab_ov, tab_hz, tab_wl, tab_cal = st.tabs(
        [
            "1. Overall Leaderboard (10 Models)",
            "2. Horizon-Wise (7–365d)",
            "3. Well-Wise Performance (5 Wells)",
            "4. Interval Calibration (WIS & PICP80)",
        ]
    )

    with tab_ov:
        c1, c2 = st.columns(2)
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

        c3, c4 = st.columns(2)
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

        st.markdown("**Overall 10-Model Leaderboard Table (`n = 1,105` Targets per Model)**")
        ov_cols = [
            "Rank_MAE", "Model", "Family", "Samples", "MAE_m", "RMSE_m", "MASE",
            "Well_or_MeanWell_KGE", "WIS_Raw_m", "WIS_Cal_m",
            "PICP_80_Raw_Pct", "PICP_80_Cal_Pct", "Calibration_Status_80",
        ]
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
        hc1, hc2 = st.columns(2)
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

        hc3, hc4 = st.columns(2)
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
        wc1, wc2 = st.columns(2)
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
        st.info(
            "**Nominal 80% Coverage vs. Observed Empirical Coverage (Horizon-Wise CQR):**\n"
            "- **Nominal target (`80%`):** A calibrated `[Q10, Q90]` interval should contain ~80% of unseen Test targets.\n"
            "- **Raw vs. Calibrated TSFMs:** Before calibration, all 7 probabilistic models undercover (`59.46%–76.92%`). "
            "Applying frozen pre-test `Horizon_Wise` CQR brings **all 4 TSFMs** (`80.63%–81.45%`) inside their `L=3` origin-block 95% confidence intervals "
            "while lowering `WIS` in `6/7` probabilistic models and keeping `Q50` point accuracy completely unchanged (`0.00e+00 m` diff).\n"
            "- **Honest Limitations:** Marginal calibration across the 5-well pool does **not** guarantee conditional coverage in every stratum — "
            "**`QuantileNHiTS` remains `UNDERCOVERING` at `70.59%`**, and local DL models uncover on weekly `Sweden_1` (`48.98%–52.65%`)."
        )

        cc1, cc2 = st.columns(2)
        with cc1:
            st.plotly_chart(plot_raw_vs_cal_picp80(prob_overall), width="stretch")
        with cc2:
            st.plotly_chart(plot_raw_vs_cal_wis(prob_overall), width="stretch")

        render_chart_caption(
            "Calibration chart note: Error bars on Calibrated PICP80 show L=3 origin-block bootstrap 95% confidence intervals (B=2,000). "
            "Chronos-2 Global LoRA achieves both the lowest calibrated WIS (0.2028 m) and near-nominal 80% coverage (81.36%)."
        )

        st.markdown("**Raw vs. Calibrated Uncertainty Summary (7 Probabilistic Models)**")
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
                opacity=1.0 if is_primary else 0.78,
            )
        )
    fig.update_layout(
        title=dict(text=f"Well-Wise {metric_col} Across All 5 Monitoring Wells", font=dict(size=14, color="#0f172a")),
        font=dict(family="DM Sans, -apple-system, sans-serif", size=12, color="#0f172a"),
        xaxis_title="Monitoring Well",
        yaxis_title=metric_col,
        barmode="group",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=455,
        margin=dict(l=60, r=25, t=60, b=55),
    )
    return fig


if __name__ == "__main__":
    render_evaluation_dashboard()

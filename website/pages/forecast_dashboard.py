"""Phase 4 (Polished Phase 7) — Forecast Dashboard highlighting Chronos-2 Global LoRA."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import plot_forecast_fan
from components.metrics import (
    METRIC_GLOSSARY,
    PRIMARY_MODEL,
    metric_card_html,
    render_chart_caption,
    render_page_header,
)
from config import COUNTRY_METADATA, COUNTRY_ORDER, HORIZONS_DAYS
from utils.data_loader import (
    diagnose_missing_target,
    get_excluded_test_origins,
    get_model_origin_trajectory,
    get_sample_predictions,
    get_valid_test_origins,
    get_well_overview_table,
    load_well_observations,
)


def render_forecast_dashboard() -> None:
    render_page_header(
        badge="Phase 4 · Origin-Level Forecast Inspection",
        title="Groundwater Forecast Dashboard",
        subtitle=(
            f"Inspect causal historical context, multi-horizon predictions, genuine observed targets, and Raw vs. "
            f"Horizon-Wise CQR calibrated intervals for the #1 benchmarked model ({PRIMARY_MODEL})."
        ),
    )

    well_df = get_well_overview_table()

    # Selection Controls inside clean bordered container (Priority default: USA)
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.1, 0.9])
        with c1:
            default_country_idx = COUNTRY_ORDER.index("USA")
            country = st.selectbox(
                "Country",
                options=list(COUNTRY_ORDER),
                index=default_country_idx,
                key="shared_country",
                help="Select one of the 4 benchmark countries.",
            )
        with c2:
            country_wells = list(COUNTRY_METADATA[country]["wells"])
            well = st.selectbox(
                "Monitoring Well",
                options=country_wells,
                key="shared_well",
                help="Monitoring borehole within the chosen country.",
            )
        with c3:
            valid_origins = get_valid_test_origins(well)
            origin_date = st.selectbox(
                "Valid Test Origin Date",
                options=valid_origins,
                index=0,
                key="shared_origin",
                help="Rolling evaluation origins spaced ~30 days apart satisfying MIN_CTX >= 365 d and MAX_GAP <= 30 d.",
            )
        with c4:
            horizon = st.selectbox(
                "Forecast Horizon (Days)",
                options=list(HORIZONS_DAYS),
                index=1,
                key="shared_horizon",
                help="Exact lead time evaluated after the forecast origin: 7, 30, 90, 180, or 365 days.",
            )

        toggle_col1, toggle_col2 = st.columns([1.45, 2.55])
        with toggle_col1:
            interval_mode = st.radio(
                "Prediction Interval Mode",
                options=["Calibrated (Horizon-Wise CQR)", "Raw (Uncalibrated)"],
                horizontal=True,
                key="shared_interval_mode",
                help="Toggle between raw model quantiles and pre-test Horizon-Wise CQR calibrated intervals (point prediction Q50 remains invariant).",
            )
        use_calibrated = interval_mode.startswith("Calibrated")

        well_meta = well_df[well_df["Well"] == well].iloc[0]
        sampling_type = str(well_meta["Sampling_Type"])
        nominal_target_date = (pd.Timestamp(origin_date) + pd.Timedelta(days=int(horizon))).strftime("%Y-%m-%d")

        with toggle_col2:
            excluded_df = get_excluded_test_origins(well)
            if not excluded_df.empty:
                st.info(
                    f"**Origin Schedule Note:** `{well}` has **{len(valid_origins)}** valid Test origins "
                    f"(`{len(excluded_df)}` earlier candidate origins excluded because contiguous context after the 379-d gap was < 365 d)."
                )
            elif sampling_type == "Weekly":
                st.info(
                    f"**Weekly Matching Rule:** `{well}` targets match the nearest genuine observation "
                    f"within **±3 days** of Target_Date (`{nominal_target_date}`)."
                )
            else:
                st.caption(
                    f"Active Selection: **{well}** ({sampling_type}) · Origin **`{origin_date}`** · "
                    f"Nominal Target Date (`Origin + {horizon}d`): **`{nominal_target_date}`**"
                )

    sample_df = get_sample_predictions(well=well, origin_date=origin_date, horizon=horizon)
    traj_df = get_model_origin_trajectory(well=well, origin_date=origin_date, model=PRIMARY_MODEL)
    obs_df = load_well_observations(well, observed_only=False)

    if sample_df.empty:
        reason = diagnose_missing_target(well=well, origin_date=origin_date, horizon=horizon)
        st.warning(
            f"**Missing Genuine Observation — ({well}, Origin {origin_date}, Horizon {horizon}d):** {reason}\n\n"
            "Try selecting another horizon (such as `7` or `180` days) or another `Origin_Date` above. "
            "No fabricated target is substituted."
        )
        if not traj_df.empty:
            fig_only_ctx = plot_forecast_fan(
                obs_df=obs_df,
                traj_df=traj_df,
                well=well,
                sampling_type=sampling_type,
                origin_date=origin_date,
                selected_horizon=horizon,
                use_calibrated=use_calibrated,
            )
            st.plotly_chart(fig_only_ctx, width="stretch")
            render_chart_caption(
                f"Figure note: Available valid horizons for {well} from origin {origin_date} are plotted above; "
                f"horizon {horizon}d ({nominal_target_date}) has no genuine observed measurement and is omitted from evaluation."
            )
        return

    lora_rows = sample_df[sample_df["Model"] == PRIMARY_MODEL]
    if lora_rows.empty:
        st.error(f"Missing {PRIMARY_MODEL} row for ({well}, {origin_date}, {horizon}d).")
        return

    r = lora_rows.iloc[0]
    q10_col = "Q10_Cal" if use_calibrated else "Q10"
    q20_col = "Q20_Cal" if use_calibrated else "Q20"
    q40_col = "Q40_Cal" if use_calibrated else "Q40"
    q50_col = "Q50_Cal" if use_calibrated else "Q50"
    q60_col = "Q60_Cal" if use_calibrated else "Q60"
    q80_col = "Q80_Cal" if use_calibrated else "Q80"
    q90_col = "Q90_Cal" if use_calibrated else "Q90"
    iw80_col = "IW_80_Cal" if use_calibrated else "IW_80_Raw"
    cov80_col = "Covered_80_Cal" if use_calibrated else "Covered_80_Raw"

    # Chronos-2 Global LoRA Highlight KPIs
    st.markdown('<div class="section-heading">Chronos-2 Global LoRA Forecast Result</div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            metric_card_html(
                "Target / Matched Actual Date",
                str(r["Matched_Actual_Date"]),
                f"Target: {r['Target_Date']} (offset {int(r['Match_Offset_Days']):+d}d)",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            metric_card_html(
                "Chronos-2 LoRA Prediction",
                f"{float(r['Prediction']):.4f} m",
                f"Q50 = {float(r[q50_col]):.4f} m (CQR point-invariant)",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            metric_card_html(
                "Genuine Observed Actual",
                f"{float(r['Actual']):.4f} m",
                f"observed == {bool(r['Target_Is_Observed'])} (meters)",
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            metric_card_html(
                "Absolute / Signed Error",
                f"{float(r['Abs_Error']):.4f} m",
                f"Signed (Pred - Actual): {float(r['Error']):+.4f} m",
            ),
            unsafe_allow_html=True,
        )
    with m5:
        covered_bool = bool(r[cov80_col])
        mode_short = "Calibrated" if use_calibrated else "Raw"
        st.markdown(
            metric_card_html(
                f"{mode_short} 80% Interval",
                f"[{float(r[q10_col]):.3f}, {float(r[q90_col]):.3f}] m",
                f"Width {float(r[iw80_col]):.4f} m · Covered: {'Yes' if covered_bool else 'No'}",
            ),
            unsafe_allow_html=True,
        )

    # Interactive Forecast Fan Chart
    fig = plot_forecast_fan(
        obs_df=obs_df,
        traj_df=traj_df,
        well=well,
        sampling_type=sampling_type,
        origin_date=origin_date,
        selected_horizon=horizon,
        use_calibrated=use_calibrated,
    )
    st.plotly_chart(fig, width="stretch")
    render_chart_caption(
        f"Figure note: Dark charcoal shows the 365-day genuine historical window leading up to Origin {origin_date} (dashed black line). "
        f"The teal curve connects {PRIMARY_MODEL} forecasts across [7, 30, 90, 180, 365]d with shaded {'Horizon-Wise CQR calibrated' if use_calibrated else 'raw uncalibrated'} "
        f"80% [Q10–Q90] and 60% [Q20–Q80] bands. Blue diamond = selected {horizon}d prediction; red star = genuine observation on {r['Matched_Actual_Date']}."
    )

    # Quantile Breakdown Q10..Q90 + All-Horizon Table for this Origin
    q_col_left, q_col_right = st.columns([1.05, 1.35])
    with q_col_left:
        st.markdown("**Raw vs. Calibrated Quantile Intervals (`Q10–Q90`, meters)**")
        q_table = pd.DataFrame(
            [
                {"Level": "80% PI (Q10–Q90)", "Raw_Interval_m": f"[{r['Q10']:.4f}, {r['Q90']:.4f}]", "Calibrated_Interval_m": f"[{r['Q10_Cal']:.4f}, {r['Q90_Cal']:.4f}]", "Width_Raw_m": f"{r['IW_80_Raw']:.4f}", "Width_Cal_m": f"{r['IW_80_Cal']:.4f}", "Covered_Cal": "Yes" if bool(r["Covered_80_Cal"]) else "No"},
                {"Level": "60% PI (Q20–Q80)", "Raw_Interval_m": f"[{r['Q20']:.4f}, {r['Q80']:.4f}]", "Calibrated_Interval_m": f"[{r['Q20_Cal']:.4f}, {r['Q80_Cal']:.4f}]", "Width_Raw_m": f"{r['IW_60_Raw']:.4f}", "Width_Cal_m": f"{r['IW_60_Cal']:.4f}", "Covered_Cal": "Yes" if bool(r["Covered_60_Cal"]) else "No"},
                {"Level": "40% PI (Q30–Q70)", "Raw_Interval_m": f"[{r['Q30']:.4f}, {r['Q70']:.4f}]", "Calibrated_Interval_m": f"[{r['Q30_Cal']:.4f}, {r['Q70_Cal']:.4f}]", "Width_Raw_m": f"{r['IW_40_Raw']:.4f}", "Width_Cal_m": f"{r['IW_40_Cal']:.4f}", "Covered_Cal": "Yes" if bool(r["Covered_40_Cal"]) else "No"},
                {"Level": "Median Q50 / Q40–Q60", "Raw_Interval_m": f"Q50={r['Q50']:.4f} [{r['Q40']:.3f},{r['Q60']:.3f}]", "Calibrated_Interval_m": f"Q50={r['Q50_Cal']:.4f} [{r[q40_col]:.3f},{r[q60_col]:.3f}]", "Width_Raw_m": "—", "Width_Cal_m": f"adj80={r['q_adj_80_m']:+.4f}", "Covered_Cal": "Point Invariant"},
            ]
        )
        st.dataframe(q_table, width="stretch", hide_index=True)

    with q_col_right:
        st.markdown(f"**All Valid Horizons from {well} @ {origin_date} ({PRIMARY_MODEL})**")
        disp_cols = [
            "Horizon", "Target_Date", "Matched_Actual_Date", "Match_Offset_Days",
            "Actual", "Prediction", "Abs_Error", q10_col, q90_col, iw80_col, cov80_col,
        ]
        t_disp = traj_df[disp_cols].copy().rename(
            columns={
                "Horizon": "Horizon_d",
                q10_col: "Q10_m",
                q90_col: "Q90_m",
                iw80_col: "Width_80_m",
                cov80_col: "Covered_80",
            }
        )
        st.dataframe(
            t_disp,
            width="stretch",
            hide_index=True,
            column_config={
                "Horizon_d": st.column_config.NumberColumn("Lead (d)", format="%d"),
                "Match_Offset_Days": st.column_config.NumberColumn("Offset (d)", format="%+d"),
                "Actual": st.column_config.NumberColumn("Actual (m)", format="%.4f"),
                "Prediction": st.column_config.NumberColumn("Pred (m)", format="%.4f"),
                "Abs_Error": st.column_config.NumberColumn("Abs Err (m)", format="%.4f"),
                "Q10_m": st.column_config.NumberColumn("Q10 (m)", format="%.4f"),
                "Q90_m": st.column_config.NumberColumn("Q90 (m)", format="%.4f"),
                "Width_80_m": st.column_config.NumberColumn("80% Width (m)", format="%.4f"),
            },
        )

    with st.expander("Metric Definitions & Conformal Calibration Reference"):
        for k, v in METRIC_GLOSSARY.items():
            st.markdown(f"- **{k}:** {v}")
        st.markdown(
            "- **Raw vs. Calibrated Distinction:** Raw intervals reflect unadjusted model quantile outputs; "
            "Calibrated intervals apply frozen Step 9B `Horizon_Wise` CQR shift corrections fitted strictly on "
            "494 pre-test `Conformal_Calibration` targets without touching Test data or changing `Q50`."
        )


if __name__ == "__main__":
    render_forecast_dashboard()

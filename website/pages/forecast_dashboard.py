"""Phase 4 (Portfolio Redesign) — Origin-Level Groundwater Forecast Dashboard."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.charts import plot_forecast_fan
from components.metrics import (
    METRIC_GLOSSARY,
    MODEL_DISPLAY_ORDER,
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


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def _polish_forecast_figure(
    fig: go.Figure,
    selected_model: str,
    well: str,
    origin_date: str,
    interval_label: str,
    is_probabilistic: bool,
) -> go.Figure:
    """Enhance forecast chart typography, legend spacing, hover readability, and model labelling."""
    if not is_probabilistic:
        fig.data = tuple(tr for tr in fig.data if "PI [" not in (tr.name or ""))
        band_txt = "Deterministic Point Forecast · Intervals N/A"
    else:
        band_txt = interval_label

    if selected_model != PRIMARY_MODEL:
        for tr in fig.data:
            if tr.name and PRIMARY_MODEL in tr.name:
                tr.name = tr.name.replace(PRIMARY_MODEL, selected_model)

    fig.update_layout(
        title=dict(
            text=f"{well} · Origin {origin_date} · {selected_model} ({band_txt})",
            font=dict(size=14.5, color="#ffffff"),
            x=0.01,
        ),
        height=505,
        margin=dict(l=64, r=26, t=68, b=126),
        hoverlabel=dict(
            bgcolor="#0b1628",
            bordercolor="#3b82f6",
            font=dict(color="#f8fafc", family="Inter, -apple-system, sans-serif", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="left",
            x=0,
            font=dict(size=11.5, color="#cbd5e1"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        title_font=dict(size=12, color="#cbd5e1"),
        tickfont=dict(size=11, color="#94a3b8"),
        gridcolor="rgba(96, 165, 250, 0.12)",
    )
    fig.update_yaxes(
        title_font=dict(size=12, color="#cbd5e1"),
        tickfont=dict(size=11, color="#94a3b8"),
        gridcolor="rgba(96, 165, 250, 0.12)",
    )
    fig.add_annotation(
        x=origin_date,
        y=1.03,
        yref="paper",
        text=f"Forecast Origin ({origin_date})",
        showarrow=False,
        font=dict(size=11, color="#e2e8f0", family="JetBrains Mono, monospace"),
        bgcolor="rgba(15, 30, 55, 0.90)",
        bordercolor="rgba(96, 165, 250, 0.45)",
        borderwidth=1,
        borderpad=4,
    )
    return fig


def render_forecast_dashboard() -> None:
    """Render the responsive origin-level groundwater forecast dashboard using precomputed Test results."""
    render_page_header(
        badge="Phase 4 · Causal Rolling-Origin Forecast Laboratory",
        title="Groundwater Forecast Dashboard",
        subtitle=(
            "Inspect precomputed causal historical windows, genuine observed targets (observed == True), "
            f"multi-horizon trajectories across [7, 30, 90, 180, 365] d, and Raw vs. Horizon-Wise CQR calibrated intervals "
            f"(defaulting to #1 ranked {PRIMARY_MODEL})."
        ),
    )

    # Scoped responsive rules so 5-filter row, KPI strip, and lower tables adapt cleanly across 1920/1366/768/390px
    st.markdown(
        _html_block(
            """
            <style>
            .gw-fd-kpi-grid {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0.85rem;
                margin-bottom: 1rem;
            }
            .gw-fd-kpi-grid .kpi-value {
                font-size: 1.06rem;
                word-break: break-word;
            }
            .gw-fd-chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
                margin: 0.35rem 0 0.75rem 0;
            }
            .gw-fd-panel-head {
                font-size: 0.96rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.15rem;
            }
            .gw-fd-panel-sub {
                font-size: 0.78rem;
                color: #94a3b8;
                margin-bottom: 0.55rem;
            }
            .gw-fd-context-box {
                background: rgba(7, 16, 31, 0.76);
                border: 1px solid rgba(96, 165, 250, 0.22);
                border-radius: 10px;
                padding: 0.68rem 0.9rem;
                font-size: 0.82rem;
                color: #cbd5e1;
                line-height: 1.5;
            }
            @media (max-width: 1240px) {
                .gw-fd-kpi-grid {
                    grid-template-columns: repeat(3, minmax(0, 1fr));
                }
            }
            @media (max-width: 1120px) {
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap !important;
                    gap: 0.75rem !important;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    flex: 1 1 220px !important;
                    min-width: 210px !important;
                }
            }
            @media (max-width: 860px) {
                .gw-fd-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
            }
            @media (max-width: 640px) {
                .gw-fd-kpi-grid {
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

    # 1. Unified Forecast Selection Panel
    with st.container(border=True):
        st.markdown(
            '<div class="gw-fd-panel-head">Forecast Evaluation Filters (Precomputed Test Origins)</div>'
            '<div class="gw-fd-panel-sub">Select a benchmark site, valid Test rolling origin (~30-day schedule), horizon, model, and interval mode. For user CSV uploads, use Custom Groundwater Prediction.</div>',
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4, c5 = st.columns([0.95, 0.95, 1.35, 1.1, 0.85])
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
            selected_model = st.selectbox(
                "Forecasting Model",
                options=MODEL_DISPLAY_ORDER,
                index=0,
                key="shared_forecast_model",
                help=f"Defaults to #1 benchmarked {PRIMARY_MODEL}; switch to compare any precomputed TSFM, DL, or baseline model.",
            )
        with c4:
            valid_origins = get_valid_test_origins(well)
            default_origin_idx = next(
                (
                    i
                    for i, od in enumerate(valid_origins)
                    if len(get_model_origin_trajectory(well, od, selected_model)) == len(HORIZONS_DAYS)
                ),
                0,
            )
            if "shared_origin" in st.session_state and st.session_state["shared_origin"] not in valid_origins:
                del st.session_state["shared_origin"]
            origin_date = st.selectbox(
                "Valid Test Origin Date",
                options=valid_origins,
                index=default_origin_idx,
                key="shared_origin",
                help="Precomputed rolling evaluation origins satisfying MIN_CTX >= 365 d and MAX_GAP <= 30 d.",
            )
        with c5:
            horizon = st.selectbox(
                "Horizon (Days)",
                options=list(HORIZONS_DAYS),
                index=1,
                key="shared_horizon",
                help="Evaluated forecast lead time: 7, 30, 90, 180, or 365 days.",
            )

        toggle_col1, toggle_col2 = st.columns([1.45, 2.55])
        with toggle_col1:
            interval_mode = st.radio(
                "Prediction Interval Mode",
                options=["Calibrated (Horizon-Wise CQR)", "Raw (Uncalibrated)"],
                horizontal=True,
                key="shared_interval_mode",
                help="Toggle between raw model quantiles and Step 9B/9C frozen Horizon-Wise CQR intervals (Q50 remains invariant).",
            )
        use_calibrated = interval_mode.startswith("Calibrated")

        well_meta = well_df[well_df["Well"] == well].iloc[0]
        sampling_type = str(well_meta["Sampling_Type"])
        nominal_target_date = (pd.Timestamp(origin_date) + pd.Timedelta(days=int(horizon))).strftime("%Y-%m-%d")

        with toggle_col2:
            excluded_df = get_excluded_test_origins(well)
            notes = [
                f"<strong>Active Archive Slice:</strong> <span class='mono'>{html.escape(well)}</span> ({html.escape(sampling_type)}) · Origin <span class='mono'>{html.escape(origin_date)}</span> · Nominal Target <span class='mono'>{html.escape(nominal_target_date)}</span> (+{int(horizon)}d)",
            ]
            if not excluded_df.empty:
                notes.append(
                    f"<strong>Origin Schedule Rule:</strong> <span class='mono'>{len(valid_origins)}</span> valid Test origins "
                    f"(<span class='mono'>{len(excluded_df)}</span> earlier candidates excluded: post-379d-gap contiguous context &lt; 365d)."
                )
            elif sampling_type == "Weekly":
                notes.append(
                    f"<strong>Weekly Matching Rule:</strong> Nearest genuine observation matched within <span class='mono'>±3</span> calendar days of <span class='mono'>{html.escape(nominal_target_date)}</span>."
                )
            elif well == "USA":
                notes.append(
                    "<strong>USA Missing-Target Transparency:</strong> Across 49 Test origins (245 nominal horizon slots), <strong>240</strong> have genuine observed targets and <strong>5</strong> origin-horizon slots are excluded cleanly without substitution."
                )
            st.markdown(
                f'<div class="gw-fd-context-box">{"<br/>".join(notes)}</div>',
                unsafe_allow_html=True,
            )

    sample_df = get_sample_predictions(well=well, origin_date=origin_date, horizon=horizon)
    traj_df = get_model_origin_trajectory(well=well, origin_date=origin_date, model=selected_model)
    obs_df = load_well_observations(well, observed_only=False)

    if sample_df.empty:
        reason = diagnose_missing_target(well=well, origin_date=origin_date, horizon=horizon)
        st.warning(
            f"**Missing Genuine Observation — ({well}, Origin {origin_date}, Horizon {horizon}d):** {reason}\n\n"
            "Select another forecast horizon (`7`, `30`, `90`, `180`, or `365` days) or another `Valid Test Origin Date` above. "
            "Interpolated or missing dates are never substituted as measured ground truth."
        )
        if not traj_df.empty:
            is_prob_partial = bool(traj_df["Is_Probabilistic"].iloc[0])
            fig_only_ctx = plot_forecast_fan(
                obs_df=obs_df,
                traj_df=traj_df,
                well=well,
                sampling_type=sampling_type,
                origin_date=origin_date,
                selected_horizon=horizon,
                use_calibrated=use_calibrated,
            )
            fig_only_ctx = _polish_forecast_figure(
                fig_only_ctx,
                selected_model=selected_model,
                well=well,
                origin_date=origin_date,
                interval_label="Calibrated Horizon-Wise CQR" if use_calibrated else "Raw Uncalibrated",
                is_probabilistic=is_prob_partial,
            )
            st.plotly_chart(fig_only_ctx, width="stretch")
            render_chart_caption(
                f"Figure note: Available valid horizons for {well} from origin {origin_date} are plotted above ({selected_model}); "
                f"horizon {horizon}d ({nominal_target_date}) has no genuine observed measurement and is omitted from evaluation."
            )
            st.markdown(
                f'<div class="section-heading">Available Valid Horizons · {html.escape(well)} @ {html.escape(origin_date)}</div>',
                unsafe_allow_html=True,
            )
            if is_prob_partial:
                pq10 = "Q10_Cal" if use_calibrated else "Q10"
                pq90 = "Q90_Cal" if use_calibrated else "Q90"
                piw80 = "IW_80_Cal" if use_calibrated else "IW_80_Raw"
                pcov80 = "Covered_80_Cal" if use_calibrated else "Covered_80_Raw"
                p_disp = traj_df[
                    ["Horizon", "Target_Date", "Matched_Actual_Date", "Match_Offset_Days", "Actual", "Prediction", "Abs_Error", pq10, pq90, piw80, pcov80]
                ].rename(
                    columns={"Horizon": "Horizon_d", pq10: "Q10_m", pq90: "Q90_m", piw80: "Width_80_m", pcov80: "Covered_80"}
                )
            else:
                p_disp = traj_df[
                    ["Horizon", "Target_Date", "Matched_Actual_Date", "Match_Offset_Days", "Actual", "Prediction", "Abs_Error"]
                ].rename(columns={"Horizon": "Horizon_d"})
            st.dataframe(p_disp, width="stretch", hide_index=True)

        with st.expander("Metric Definitions & Conformal Calibration Reference"):
            for k, v in METRIC_GLOSSARY.items():
                st.markdown(f"- **{k}:** {v}")
        return

    model_rows = sample_df[sample_df["Model"] == selected_model]
    if model_rows.empty:
        st.error(f"Missing {selected_model} record for ({well}, {origin_date}, {horizon}d).")
        return

    r = model_rows.iloc[0]
    is_prob = bool(r["Is_Probabilistic"])

    q10_col = "Q10_Cal" if use_calibrated else "Q10"
    q20_col = "Q20_Cal" if use_calibrated else "Q20"
    q30_col = "Q30_Cal" if use_calibrated else "Q30"
    q40_col = "Q40_Cal" if use_calibrated else "Q40"
    q50_col = "Q50_Cal" if use_calibrated else "Q50"
    q60_col = "Q60_Cal" if use_calibrated else "Q60"
    q70_col = "Q70_Cal" if use_calibrated else "Q70"
    q80_col = "Q80_Cal" if use_calibrated else "Q80"
    q90_col = "Q90_Cal" if use_calibrated else "Q90"
    iw80_col = "IW_80_Cal" if use_calibrated else "IW_80_Raw"
    cov80_col = "Covered_80_Cal" if use_calibrated else "Covered_80_Raw"

    # 2. Active Forecast KPI Strip (5 Aligned Glass Cards)
    st.markdown(
        f'<div class="section-heading">{html.escape(selected_model)} Forecast Result · {html.escape(well)} ({int(horizon)}d Lead)</div>',
        unsafe_allow_html=True,
    )

    if is_prob:
        covered_bool = bool(r[cov80_col])
        mode_short = "Calibrated CQR" if use_calibrated else "Raw"
        interval_val = f"[{float(r[q10_col]):.3f}, {float(r[q90_col]):.3f}] m"
        interval_sub = f"Width {float(r[iw80_col]):.4f} m · Covered: {'Yes' if covered_bool else 'No'}"
        pred_sub = f"Q50 = {float(r[q50_col]):.4f} m (CQR point-invariant)"
    else:
        mode_short = "Deterministic"
        interval_val = "N/A (Point Only)"
        interval_sub = "Baseline produces deterministic point forecast"
        pred_sub = f"{r['Model_Family']} point estimate (no quantiles)"

    st.markdown(
        _html_block(
            f"""
            <div class="gw-fd-kpi-grid">
                {metric_card_html("Matched Observed Date", str(r["Matched_Actual_Date"]), f"Nominal Target: {r['Target_Date']} (offset {int(r['Match_Offset_Days']):+d}d)")}
                {metric_card_html(f"{selected_model}", f"{float(r['Prediction']):.4f} m", pred_sub)}
                {metric_card_html("Genuine Observed Actual", f"{float(r['Actual']):.4f} m", f"observed == {bool(r['Target_Is_Observed'])} (measured head)")}
                {metric_card_html("Absolute / Signed Error", f"{float(r['Abs_Error']):.4f} m", f"Signed (Pred - Actual): {float(r['Error']):+.4f} m")}
                {metric_card_html(f"{mode_short} 80% Interval", interval_val, interval_sub)}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 3. Interactive Multi-Horizon Forecast Trajectory Chart
    interval_label = "Calibrated Horizon-Wise CQR" if use_calibrated else "Raw Uncalibrated"
    st.markdown(
        '<div class="section-heading">Historical Context & Multi-Horizon Forecast Trajectory</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        _html_block(
            f"""
            <div class="gw-fd-chip-row">
                <span class="well-count-pill">365d Causal Context ≤ {html.escape(origin_date)}</span>
                <span class="well-count-pill">Horizon Trajectory: {len(traj_df)}/5 Genuine Targets</span>
                <span class="well-count-pill">{'CQR Shifted 80% & 60% Bands (Q50 Fixed)' if (is_prob and use_calibrated) else ('Raw Q10–Q90 Bands' if is_prob else 'Deterministic Point Trajectory')}</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    fig = plot_forecast_fan(
        obs_df=obs_df,
        traj_df=traj_df,
        well=well,
        sampling_type=sampling_type,
        origin_date=origin_date,
        selected_horizon=horizon,
        use_calibrated=use_calibrated,
    )
    fig = _polish_forecast_figure(
        fig,
        selected_model=selected_model,
        well=well,
        origin_date=origin_date,
        interval_label=interval_label,
        is_probabilistic=is_prob,
    )
    st.plotly_chart(fig, width="stretch")

    render_chart_caption(
        f"Figure note: Gray traces show genuine observed measurements (observed == True; never interpolated) before and after "
        f"Origin {origin_date} (dashed marker). Cyan connects {selected_model} forecasts across valid horizons at this origin; "
        + (
            f"shaded bands show {'Horizon-Wise CQR calibrated' if use_calibrated else 'raw uncalibrated'} 80% [Q10–Q90] and 60% [Q20–Q80] intervals. "
            if is_prob
            else "interval ribbons are omitted because deterministic baselines output point predictions only. "
        )
        + f"Blue diamond = selected {horizon}d prediction; red star = genuine observation on {r['Matched_Actual_Date']}."
    )

    missing_h = [h for h in HORIZONS_DAYS if h not in set(traj_df["Horizon"].astype(int).tolist())]
    if missing_h:
        diag_msgs = [f"`{mh}d`: {diagnose_missing_target(well=well, origin_date=origin_date, horizon=mh)}" for mh in missing_h]
        st.info(
            f"**Incomplete Origin Horizon Set ({well} @ {origin_date}):** "
            f"{len(traj_df)}/5 horizons have genuine measured targets. Excluded slot(s): " + " | ".join(diag_msgs)
        )

    # 4. Quantile Intervals & Horizon-Wise Forecast Summary Tables (Full-width stacked for zero column truncation)
    st.markdown(
        '<div class="section-heading">Prediction-Interval Breakdown & All-Horizon Summary</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<div class="gw-fd-panel-head">Raw vs. Calibrated Quantile Intervals (Q10–Q90)</div>'
            f'<div class="gw-fd-panel-sub">Interval bounds, widths, conformal shift, and coverage for {html.escape(well)} @ {html.escape(origin_date)} ({int(horizon)}d · {html.escape(selected_model)})</div>',
            unsafe_allow_html=True,
        )
        if is_prob:
            q_table = pd.DataFrame(
                [
                    {
                        "Level": "80% PI (Q10–Q90)",
                        "Raw_Interval_m": f"[{r['Q10']:.4f}, {r['Q90']:.4f}]",
                        "Calibrated_Interval_m": f"[{r['Q10_Cal']:.4f}, {r['Q90_Cal']:.4f}]",
                        "Width_Raw_m": f"{r['IW_80_Raw']:.4f}",
                        "Width_Cal_m": f"{r['IW_80_Cal']:.4f}",
                        "Covered_Cal": "Yes" if bool(r["Covered_80_Cal"]) else "No",
                    },
                    {
                        "Level": "60% PI (Q20–Q80)",
                        "Raw_Interval_m": f"[{r['Q20']:.4f}, {r['Q80']:.4f}]",
                        "Calibrated_Interval_m": f"[{r['Q20_Cal']:.4f}, {r['Q80_Cal']:.4f}]",
                        "Width_Raw_m": f"{r['IW_60_Raw']:.4f}",
                        "Width_Cal_m": f"{r['IW_60_Cal']:.4f}",
                        "Covered_Cal": "Yes" if bool(r["Covered_60_Cal"]) else "No",
                    },
                    {
                        "Level": "40% PI (Q30–Q70)",
                        "Raw_Interval_m": f"[{r['Q30']:.4f}, {r['Q70']:.4f}]",
                        "Calibrated_Interval_m": f"[{r['Q30_Cal']:.4f}, {r['Q70_Cal']:.4f}]",
                        "Width_Raw_m": f"{r['IW_40_Raw']:.4f}",
                        "Width_Cal_m": f"{r['IW_40_Cal']:.4f}",
                        "Covered_Cal": "Yes" if bool(r["Covered_40_Cal"]) else "No",
                    },
                    {
                        "Level": "Median Q50 / Q40–Q60",
                        "Raw_Interval_m": f"Q50={r['Q50']:.4f} [{r['Q40']:.3f}, {r['Q60']:.3f}]",
                        "Calibrated_Interval_m": f"Q50={r['Q50_Cal']:.4f} [{r[q40_col]:.3f}, {r[q60_col]:.3f}]",
                        "Width_Raw_m": "—",
                        "Width_Cal_m": f"adj80={r['q_adj_80_m']:+.4f}",
                        "Covered_Cal": "Point Invariant",
                    },
                ]
            )
            st.dataframe(
                q_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Raw_Interval_m": st.column_config.TextColumn("Raw Interval (m)"),
                    "Calibrated_Interval_m": st.column_config.TextColumn("CQR Calibrated (m)"),
                    "Width_Raw_m": st.column_config.TextColumn("Raw Width (m)"),
                    "Width_Cal_m": st.column_config.TextColumn("Cal Width / Shift"),
                    "Covered_Cal": st.column_config.TextColumn("Cal Covered"),
                },
            )
        else:
            st.info(
                f"`{selected_model}` is a deterministic baseline (`Is_Probabilistic == False`). "
                "Prediction intervals (`Q10–Q90`) and Horizon-Wise CQR calibration are marked `N/A`."
            )

    with st.container(border=True):
        st.markdown(
            f'<div class="gw-fd-panel-head">All Valid Horizons · {html.escape(well)} @ {html.escape(origin_date)}</div>'
            f'<div class="gw-fd-panel-sub">Model: {html.escape(selected_model)} · {"Calibrated CQR quantiles" if (is_prob and use_calibrated) else ("Raw quantiles" if is_prob else "Deterministic point predictions")}</div>',
            unsafe_allow_html=True,
        )
        if is_prob:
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
            t_disp["Selected"] = t_disp["Horizon_d"].apply(lambda h: "Active" if int(h) == int(horizon) else "")
            st.dataframe(
                t_disp[
                    [
                        "Selected", "Horizon_d", "Target_Date", "Matched_Actual_Date",
                        "Match_Offset_Days", "Actual", "Prediction", "Abs_Error",
                        "Q10_m", "Q90_m", "Width_80_m", "Covered_80",
                    ]
                ],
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
                    "Covered_80": st.column_config.CheckboxColumn("Covered 80%"),
                },
            )
        else:
            disp_cols = [
                "Horizon", "Target_Date", "Matched_Actual_Date", "Match_Offset_Days",
                "Actual", "Prediction", "Error", "Abs_Error",
            ]
            t_disp = traj_df[disp_cols].copy().rename(columns={"Horizon": "Horizon_d"})
            t_disp["Selected"] = t_disp["Horizon_d"].apply(lambda h: "Active" if int(h) == int(horizon) else "")
            st.dataframe(
                t_disp[
                    [
                        "Selected", "Horizon_d", "Target_Date", "Matched_Actual_Date",
                        "Match_Offset_Days", "Actual", "Prediction", "Error", "Abs_Error",
                    ]
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Horizon_d": st.column_config.NumberColumn("Lead (d)", format="%d"),
                    "Match_Offset_Days": st.column_config.NumberColumn("Offset (d)", format="%+d"),
                    "Actual": st.column_config.NumberColumn("Actual (m)", format="%.4f"),
                    "Prediction": st.column_config.NumberColumn("Pred (m)", format="%.4f"),
                    "Error": st.column_config.NumberColumn("Error (m)", format="%+.4f"),
                    "Abs_Error": st.column_config.NumberColumn("Abs Err (m)", format="%.4f"),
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

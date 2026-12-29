"""Interactive Plotly chart builders for observations, forecasts, model comparisons, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from components.metrics import FAMILY_COLORS, PRIMARY_MODEL

_CHART_FONT = dict(family="Inter, -apple-system, sans-serif", size=12, color="#cbd5e1")
_GRID_COLOR = "rgba(96, 165, 250, 0.12)"


def _apply_common_layout(fig: go.Figure, title: str, height: int, margin: dict) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#ffffff")),
        font=_CHART_FONT,
        template="plotly_dark",
        paper_bgcolor="rgba(11, 22, 40, 0.78)",
        plot_bgcolor="rgba(7, 16, 31, 0.80)",
        height=height,
        margin=margin,
        xaxis=dict(showgrid=True, gridcolor=_GRID_COLOR, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor=_GRID_COLOR, zeroline=False),
        legend=dict(font=dict(color="#cbd5e1", size=11), bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plot_genuine_observations(
    obs_df: pd.DataFrame,
    well: str,
    sampling_type: str,
    cal_end: str,
    first_test_date: str,
) -> go.Figure:
    """
    Plot groundwater levels strictly from genuine observed == True records.
    Daily wells are drawn as a continuous line; weekly wells emphasize discrete markers.
    """
    genuine = obs_df[obs_df["observed"].astype(bool)].sort_values("Date").copy()
    cal_df = genuine[genuine["period"] == "calibration"]
    eval_df = genuine[genuine["period"] != "calibration"]

    fig = go.Figure()

    if sampling_type == "Weekly":
        fig.add_trace(
            go.Scatter(
                x=cal_df["Date"],
                y=cal_df["head"],
                mode="lines+markers",
                name="Calibration (Weekly Genuine Obs)",
                line=dict(color="#60a5fa", width=1.2, dash="dot"),
                marker=dict(size=4.5, color="#60a5fa"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=eval_df["Date"],
                y=eval_df["head"],
                mode="lines+markers",
                name="Post-Calibration / Test (Weekly Genuine Obs)",
                line=dict(color="#22d3ee", width=1.2, dash="dot"),
                marker=dict(size=4.5, color="#22d3ee"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=cal_df["Date"],
                y=cal_df["head"],
                mode="lines",
                name="Calibration (Daily Genuine Obs)",
                line=dict(color="#60a5fa", width=1.5),
                connectgaps=False,
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=eval_df["Date"],
                y=eval_df["head"],
                mode="lines",
                name="Post-Calibration / Test (Daily Genuine Obs)",
                line=dict(color="#22d3ee", width=1.6),
                connectgaps=False,
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )

    fig.add_vline(x=cal_end, line_width=1.4, line_dash="dash", line_color="#94a3b8")
    fig.add_vline(x=first_test_date, line_width=1.4, line_dash="dot", line_color="#f87171")

    _apply_common_layout(
        fig,
        title=f"{well} — Genuine Measured Hydraulic Head ({sampling_type}, observed == True)",
        height=460,
        margin=dict(l=60, r=25, t=60, b=85),
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Hydraulic Head (m)",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return fig


def plot_forecast_fan(
    obs_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    well: str,
    sampling_type: str,
    origin_date: str,
    selected_horizon: int,
    use_calibrated: bool,
) -> go.Figure:
    """
    Plot 365-day historical context + multi-horizon Chronos-2 Global LoRA predictions
    and Raw or Calibrated Q10-Q90 / Q20-Q80 intervals for the selected Test origin.
    """
    origin_ts = pd.Timestamp(origin_date)
    ctx_start = origin_ts - pd.Timedelta(days=365)
    fcst_end = origin_ts + pd.Timedelta(days=372)

    genuine = obs_df[obs_df["observed"].astype(bool)].copy()
    ctx_obs = genuine[(genuine["Date"] >= ctx_start) & (genuine["Date"] <= origin_ts)]
    fut_obs = genuine[(genuine["Date"] > origin_ts) & (genuine["Date"] <= fcst_end)]

    q10_col = "Q10_Cal" if use_calibrated else "Q10"
    q20_col = "Q20_Cal" if use_calibrated else "Q20"
    q80_col = "Q80_Cal" if use_calibrated else "Q80"
    q90_col = "Q90_Cal" if use_calibrated else "Q90"
    band_label = "Calibrated (Horizon-Wise CQR)" if use_calibrated else "Raw Uncalibrated"

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ctx_obs["Date"],
            y=ctx_obs["head"],
            mode="lines+markers" if sampling_type == "Weekly" else "lines",
            name="Historical Context (Genuine Obs <= Origin)",
            line=dict(color="#94a3b8", width=1.65),
            marker=dict(size=4.5, color="#94a3b8"),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Observed Head: %{y:.3f} m<extra></extra>",
        )
    )

    if not fut_obs.empty:
        fig.add_trace(
            go.Scatter(
                x=fut_obs["Date"],
                y=fut_obs["head"],
                mode="markers" if sampling_type == "Weekly" else "lines",
                name="Genuine Future Observations",
                line=dict(color="#64748b", width=1.3),
                marker=dict(size=5, color="#94a3b8", symbol="circle-open"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Observed Head: %{y:.3f} m<extra></extra>",
            )
        )

    if not traj_df.empty:
        x_fcst = pd.to_datetime(traj_df["Target_Date"])

        fig.add_trace(
            go.Scatter(
                x=list(x_fcst) + list(x_fcst[::-1]),
                y=list(traj_df[q90_col]) + list(traj_df[q10_col][::-1]),
                fill="toself",
                fillcolor="rgba(34, 211, 238, 0.16)",
                line=dict(color="rgba(34, 211, 238, 0)"),
                name=f"80% PI [Q10–Q90] ({band_label})",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(x_fcst) + list(x_fcst[::-1]),
                y=list(traj_df[q80_col]) + list(traj_df[q20_col][::-1]),
                fill="toself",
                fillcolor="rgba(34, 211, 238, 0.28)",
                line=dict(color="rgba(34, 211, 238, 0)"),
                name=f"60% PI [Q20–Q80] ({band_label})",
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=x_fcst,
                y=traj_df["Prediction"],
                mode="lines+markers",
                name=f"{PRIMARY_MODEL} Prediction",
                line=dict(color="#22d3ee", width=2.3),
                marker=dict(size=7.5, color="#22d3ee"),
                customdata=traj_df[["Horizon", "Actual", "Error"]],
                hovertemplate=(
                    "Target: %{x|%Y-%m-%d} (H=%{customdata[0]}d)<br>"
                    "Predicted: %{y:.4f} m<br>"
                    "Matched Actual: %{customdata[1]:.4f} m<br>"
                    "Error (Pred - Actual): %{customdata[2]:+.4f} m<extra></extra>"
                ),
            )
        )

        sel = traj_df[traj_df["Horizon"] == int(selected_horizon)]
        if not sel.empty:
            srow = sel.iloc[0]
            sel_target = pd.Timestamp(srow["Target_Date"])
            sel_matched = pd.Timestamp(srow["Matched_Actual_Date"])
            fig.add_trace(
                go.Scatter(
                    x=[sel_target],
                    y=[float(srow["Prediction"])],
                    mode="markers",
                    name=f"Selected Horizon Prediction ({selected_horizon}d)",
                    marker=dict(size=13, color="#60a5fa", symbol="diamond"),
                    hovertemplate=f"Predicted ({selected_horizon}d): %{{y:.4f}} m<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[sel_matched],
                    y=[float(srow["Actual"])],
                    mode="markers",
                    name=f"Matched Actual ({srow['Matched_Actual_Date']}, offset {int(srow['Match_Offset_Days']):+d}d)",
                    marker=dict(size=12, color="#f87171", symbol="star"),
                    hovertemplate=f"Matched Actual ({srow['Matched_Actual_Date']}): %{{y:.4f}} m<extra></extra>",
                )
            )

    fig.add_vline(x=origin_date, line_width=1.6, line_dash="dash", line_color="#cbd5e1")

    _apply_common_layout(
        fig,
        title=f"{well} · Origin {origin_date} · {PRIMARY_MODEL} ({band_label})",
        height=510,
        margin=dict(l=60, r=25, t=60, b=110),
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Hydraulic Head (m)",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return fig


def plot_10model_sample_comparison(
    sample_df: pd.DataFrame,
    well: str,
    origin_date: str,
    horizon: int,
    use_calibrated: bool,
) -> go.Figure:
    """Compare all 10 models on one (Well, Origin_Date, Horizon) sample with available PIs."""
    df = sample_df.sort_values("Abs_Error", ascending=True).copy()
    actual_val = float(df["Actual"].iloc[0])

    q10_col = "Q10_Cal" if use_calibrated else "Q10"
    q90_col = "Q90_Cal" if use_calibrated else "Q90"

    fig = go.Figure()

    for fam, color in FAMILY_COLORS.items():
        sub = df[df["Model_Family"] == fam]
        if sub.empty:
            continue
        err_plus = []
        err_minus = []
        for _, r in sub.iterrows():
            if bool(r["Is_Probabilistic"]) and pd.notna(r[q90_col]) and pd.notna(r[q10_col]):
                err_plus.append(max(0.0, float(r[q90_col]) - float(r["Prediction"])))
                err_minus.append(max(0.0, float(r["Prediction"]) - float(r[q10_col])))
            else:
                err_plus.append(None)
                err_minus.append(None)

        fig.add_trace(
            go.Scatter(
                x=sub["Prediction"],
                y=sub["Model"],
                mode="markers",
                name=fam,
                marker=dict(size=10.5, color=color),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    color=color,
                    thickness=1.6,
                    width=5,
                ),
                customdata=sub[["Error", "Abs_Error"]],
                hovertemplate=(
                    "%{y}<br>Predicted: %{x:.4f} m<br>"
                    "Signed Error: %{customdata[0]:+.4f} m<br>"
                    "Abs Error: %{customdata[1]:.4f} m<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=actual_val,
        line_width=2,
        line_dash="dash",
        line_color="#f87171",
        annotation_text=f"Genuine Actual = {actual_val:.4f} m",
        annotation_position="top right",
    )

    mode_txt = "Calibrated 80% PI" if use_calibrated else "Raw 80% PI"
    _apply_common_layout(
        fig,
        title=f"All 10 Models — {well} | Origin {origin_date} | Horizon {horizon}d ({mode_txt})",
        height=505,
        margin=dict(l=185, r=35, t=60, b=95),
    )
    fig.update_layout(
        xaxis_title="Predicted Hydraulic Head (m) · Bars Show [Q10, Q90] for Probabilistic Models Only",
        yaxis_title="Model (Ordered by Sample Absolute Error)",
        yaxis=dict(autorange="reversed", showgrid=True, gridcolor=_GRID_COLOR),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return fig


def plot_overall_metric_bar(
    overall_df: pd.DataFrame,
    metric_col: str,
    title: str,
    xaxis_title: str,
    ascending: bool = True,
) -> go.Figure:
    """Horizontal bar chart comparing all 10 models on an Overall metric."""
    df = overall_df.sort_values(metric_col, ascending=ascending).copy()
    colors = [FAMILY_COLORS.get(str(f), "#475569") for f in df["Family"]]

    fig = go.Figure(
        go.Bar(
            x=df[metric_col],
            y=df["Model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in df[metric_col]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    _apply_common_layout(
        fig,
        title=title,
        height=420,
        margin=dict(l=185, r=82, t=55, b=45),
    )
    fig.update_layout(
        xaxis_title=xaxis_title,
        yaxis=dict(autorange="reversed", showgrid=False),
    )
    return fig


def plot_horizon_curves(horizon_df: pd.DataFrame, metric_col: str, yaxis_title: str, title: str) -> go.Figure:
    """Line chart of Horizon-Wise metric performance across [7, 30, 90, 180, 365] days."""
    fig = go.Figure()
    for model, g in horizon_df.groupby("Model", sort=False):
        g_s = g.sort_values("Horizon_Days")
        fam = str(g_s["Family"].iloc[0])
        is_primary = model == PRIMARY_MODEL
        fig.add_trace(
            go.Scatter(
                x=g_s["Horizon_Days"].astype(int),
                y=g_s[metric_col],
                mode="lines+markers",
                name=model,
                line=dict(
                    color=FAMILY_COLORS.get(fam, "#64748b"),
                    width=3.2 if is_primary else 1.7,
                    dash="solid" if fam != "Baseline" else "dash",
                ),
                marker=dict(size=8 if is_primary else 5),
                hovertemplate=f"{model}<br>Lead: %{{x}} d<br>{yaxis_title}: %{{y:.4f}}<extra></extra>",
            )
        )
    _apply_common_layout(
        fig,
        title=title,
        height=435,
        margin=dict(l=60, r=25, t=55, b=45),
    )
    fig.update_layout(
        xaxis=dict(title="Forecast Horizon (Days)", tickvals=[7, 30, 90, 180, 365], showgrid=True, gridcolor=_GRID_COLOR),
        yaxis_title=yaxis_title,
        hovermode="x unified",
    )
    return fig


def plot_raw_vs_cal_picp80(prob_df: pd.DataFrame) -> go.Figure:
    """Compare Raw vs Calibrated PICP80 with nominal 80% line and 95% block bootstrap CI."""
    df = prob_df.sort_values("Rank_WIS").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Raw PICP80 (%)",
            x=df["Model"],
            y=df["PICP_80_Raw_Pct"],
            marker_color="#64748b",
            text=[f"{v:.1f}%" for v in df["PICP_80_Raw_Pct"]],
            textposition="outside",
            hovertemplate="%{x}<br>Raw PICP80: %{y:.2f}%<extra></extra>",
        )
    )
    err_hi = df["PICP_80_Cal_BlockCI95_Hi_Pct"] - df["PICP_80_Cal_Pct"]
    err_lo = df["PICP_80_Cal_Pct"] - df["PICP_80_Cal_BlockCI95_Lo_Pct"]
    fig.add_trace(
        go.Bar(
            name="Calibrated PICP80 (% ± 95% Block CI)",
            x=df["Model"],
            y=df["PICP_80_Cal_Pct"],
            marker_color="#22d3ee",
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, thickness=1.5, color="#e2e8f0"),
            text=[f"{v:.1f}%" for v in df["PICP_80_Cal_Pct"]],
            textposition="outside",
            hovertemplate="%{x}<br>Calibrated PICP80: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=80.0,
        line_width=2,
        line_dash="dash",
        line_color="#f87171",
        annotation_text="Nominal 80% Target",
        annotation_position="top left",
    )
    _apply_common_layout(
        fig,
        title="Raw vs. Horizon-Wise CQR Calibrated PICP80 (7 Probabilistic Models)",
        height=485,
        margin=dict(l=60, r=25, t=60, b=110),
    )
    fig.update_layout(
        yaxis_title="Empirical 80% Coverage (%)",
        yaxis=dict(range=[0, 104], showgrid=True, gridcolor=_GRID_COLOR),
        barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig


def plot_raw_vs_cal_wis(prob_df: pd.DataFrame) -> go.Figure:
    """Compare Raw vs Calibrated Weighted Interval Score (WIS) across probabilistic models."""
    df = prob_df.sort_values("Rank_WIS").copy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="WIS Raw (m)",
            x=df["Model"],
            y=df["WIS_Raw_m"],
            marker_color="#64748b",
            text=[f"{v:.4f}" for v in df["WIS_Raw_m"]],
            textposition="outside",
            hovertemplate="%{x}<br>Raw WIS: %{y:.4f} m<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="WIS Calibrated (m)",
            x=df["Model"],
            y=df["WIS_Cal_m"],
            marker_color="#60a5fa",
            text=[f"{v:.4f}" for v in df["WIS_Cal_m"]],
            textposition="outside",
            hovertemplate="%{x}<br>Calibrated WIS: %{y:.4f} m<extra></extra>",
        )
    )
    _apply_common_layout(
        fig,
        title="Raw vs. Calibrated Weighted Interval Score (WIS, Lower Is Better)",
        height=470,
        margin=dict(l=60, r=25, t=60, b=110),
    )
    fig.update_layout(
        yaxis_title="Weighted Interval Score (m)",
        barmode="group",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
    )
    return fig


def plot_uploaded_groundwater_series(
    genuine_df: pd.DataFrame,
    filename: str,
    frequency: str | None,
    unit: str,
    convention: str,
) -> go.Figure:
    """
    Plot strictly genuine uploaded groundwater measurements without silent interpolation.
    Daily uploads render as a line with connectgaps=False; Weekly/Monthly render markers + thin connecting segments.
    """
    fig = go.Figure()
    if genuine_df.empty:
        return _apply_common_layout(
            fig,
            title=f"{filename} — No Valid Genuine Measurements to Display",
            height=380,
            margin=dict(l=60, r=25, t=60, b=45),
        )

    ordered = genuine_df.sort_values("date").copy()
    is_discrete_cadence = frequency in ("Weekly", "Monthly")

    fig.add_trace(
        go.Scatter(
            x=ordered["date"],
            y=ordered["value"],
            mode="lines+markers" if is_discrete_cadence else "lines",
            name=f"Genuine Uploaded Measurements ({frequency or 'Unconfirmed'})",
            line=dict(color="#60a5fa" if not is_discrete_cadence else "#22d3ee", width=1.7),
            marker=dict(size=5 if is_discrete_cadence else 3, color="#22d3ee"),
            connectgaps=False,
            hovertemplate=f"Date: %{{x|%Y-%m-%d}}<br>Value: %{{y:.4f}} {unit}<extra></extra>",
        )
    )

    conv_short = "Depth to Water BGS" if "Depth to Water" in convention else "Hydraulic Head"
    freq_label = frequency if frequency else "Unconfirmed Cadence"
    _apply_common_layout(
        fig,
        title=f"{filename} — Uploaded Genuine Measurements ({freq_label})",
        height=445,
        margin=dict(l=60, r=25, t=60, b=80),
    )
    fig.update_layout(
        xaxis_title="Observation Date",
        yaxis_title=f"{conv_short} ({unit})",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return fig


def plot_custom_forecast_timeline(
    aligned_df: pd.DataFrame,
    forecast_result: object,
    show_history: bool = True,
    show_backtest: bool = True,
    show_future: bool = True,
    recent_context_only: bool = False,
) -> go.Figure:
    """
    Build Stage F4 interactive Plotly forecast chart with strict separation between:
    - Genuine historical observations (`connectgaps=False` so missing gaps are visibly broken)
    - Single-origin causal held-out backtest actuals vs. Q50 + native Q10–Q90 band
    - Future Chronos-2 Zero-Shot Q50 predictions + native Q10–Q90 / Q20–Q80 bands
    """
    fig = go.Figure()
    unit = str(getattr(forecast_result, "unit", "m"))
    convention = str(getattr(forecast_result, "convention", "Hydraulic Head"))
    freq = str(getattr(forecast_result, "frequency", "Daily"))
    horizon_steps = int(getattr(forecast_result, "horizon_steps", 0))
    horizon_unit = str(getattr(forecast_result, "horizon_unit", "step"))
    model_name = str(getattr(forecast_result, "model_name", "Chronos-2 Zero-Shot"))

    conv_short = "Depth to Water BGS" if "Depth to Water" in convention else "Hydraulic Head"
    is_discrete = freq in ("Weekly", "Monthly")

    bt_df: pd.DataFrame = getattr(forecast_result, "backtest_df", pd.DataFrame())
    fut_df: pd.DataFrame = getattr(forecast_result, "future_df", pd.DataFrame())
    bt_metrics = getattr(forecast_result, "backtest_metrics", None)
    bt_origin = getattr(bt_metrics, "origin_date", None) if bt_metrics is not None else None
    fut_origin = str(getattr(forecast_result, "future_origin_date", ""))

    grid = aligned_df.sort_values("period_date").copy()
    grid["period_date"] = pd.to_datetime(grid["period_date"])
    if recent_context_only and not grid.empty:
        tail_cap = max(horizon_steps * 3, 180 if freq == "Daily" else (52 if freq == "Weekly" else 24))
        grid = grid.tail(tail_cap).reset_index(drop=True)

    # 1. Historical Genuine Observations (missing gaps remain NaN -> connectgaps=False)
    if show_history and not grid.empty:
        if show_backtest and bt_origin and not bt_df.empty:
            hist_slice = grid[grid["period_date"] <= pd.Timestamp(bt_origin)]
            hist_name = "Historical Context <= Backtest Origin (Genuine)"
        else:
            hist_slice = grid
            hist_name = "Historical Observations (Genuine, Gaps Preserved)"

        if not hist_slice.empty:
            fig.add_trace(
                go.Scatter(
                    x=hist_slice["period_date"],
                    y=hist_slice["value"],
                    mode="lines+markers" if is_discrete else "lines",
                    name=hist_name,
                    line=dict(color="#94a3b8", width=1.65),
                    marker=dict(size=4.5, color="#94a3b8"),
                    connectgaps=False,
                    hovertemplate=f"Historical Date: %{{x|%Y-%m-%d}}<br>Genuine Measured: %{{y:.4f}} {unit}<extra></extra>",
                )
            )

    # 2. Single-Origin Causal Held-Out Backtest (Actuals + Q50 + Native Q10-Q90)
    if show_backtest and not bt_df.empty:
        bt_dates = pd.to_datetime(bt_df["Target_Date"])

        # Native Raw Backtest Q10-Q90 Band (Warm muted amber)
        fig.add_trace(
            go.Scatter(
                x=bt_dates,
                y=bt_df["Q90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bt_dates,
                y=bt_df["Q10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(251, 191, 36, 0.16)",
                name="Backtest Native 80% Interval (Q10–Q90)",
                hovertemplate=f"Backtest Date: %{{x|%Y-%m-%d}}<br>Q10 Lower: %{{y:.4f}} {unit}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bt_dates,
                y=bt_df["Prediction_Q50"],
                mode="lines+markers" if is_discrete else "lines",
                name="Backtest Predicted Q50",
                line=dict(color="#fbbf24", width=2.0, dash="dash"),
                marker=dict(size=5, color="#fbbf24"),
                hovertemplate=f"Backtest Date: %{{x|%Y-%m-%d}}<br>Predicted Q50: %{{y:.4f}} {unit}<extra></extra>",
            )
        )

        # Genuine Held-Out Actuals (never interpolated/missing targets)
        bt_obs = bt_df[bt_df["Target_Is_Observed"].astype(bool)].copy()
        if not bt_obs.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(bt_obs["Target_Date"]),
                    y=bt_obs["Actual"],
                    mode="markers",
                    name="Held-Out Actuals (Genuine Observed)",
                    marker=dict(size=7 if is_discrete else 5.5, symbol="diamond", color="#34d399"),
                    hovertemplate=f"Held-Out Actual: %{{x|%Y-%m-%d}}<br>Actual: %{{y:.4f}} {unit}<extra></extra>",
                )
            )

        if bt_origin:
            fig.add_vline(x=bt_origin, line_width=1.4, line_dash="dot", line_color="#fbbf24")

    # 3. Future Forecast Trajectory (Predicted Q50 + Native Q10-Q90 & Q20-Q80)
    if show_future and not fut_df.empty:
        fut_dates = pd.to_datetime(fut_df["Forecast_Date"])

        fig.add_trace(
            go.Scatter(
                x=fut_dates,
                y=fut_df["Q90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fut_dates,
                y=fut_df["Q10"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(96, 165, 250, 0.16)",
                name="Future Native 80% Interval (Q10–Q90, Uncalibrated)",
                hovertemplate=f"Forecast Date: %{{x|%Y-%m-%d}}<br>Q10 Lower: %{{y:.4f}} {unit}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fut_dates,
                y=fut_df["Q80"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fut_dates,
                y=fut_df["Q20"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(34, 211, 238, 0.24)",
                name="Future Native 60% Interval (Q20–Q80, Uncalibrated)",
                hovertemplate=f"Forecast Date: %{{x|%Y-%m-%d}}<br>Q20 Lower: %{{y:.4f}} {unit}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fut_dates,
                y=fut_df["Prediction_Q50"],
                mode="lines+markers" if (is_discrete or horizon_steps <= 30) else "lines",
                name=f"Future Forecast Q50 ({model_name})",
                line=dict(color="#22d3ee", width=2.4),
                marker=dict(size=6, color="#60a5fa"),
                hovertemplate=f"FUTURE FORECAST: %{{x|%Y-%m-%d}}<br>Predicted Q50: %{{y:.4f}} {unit}<extra></extra>",
            )
        )
        if fut_origin:
            fig.add_vline(x=fut_origin, line_width=1.6, line_dash="dash", line_color="#60a5fa")

    _apply_common_layout(
        fig,
        title=f"{model_name} · {freq} +{horizon_steps}-{horizon_unit} Groundwater Forecast & Causal Holdout",
        height=540,
        margin=dict(l=60, r=25, t=64, b=115),
    )
    fig.update_layout(
        xaxis_title="Calendar Date",
        yaxis_title=f"{conv_short} ({unit})",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return fig


def plot_custom_backtest_residuals(
    backtest_df: pd.DataFrame,
    unit: str,
) -> go.Figure:
    """Plot signed errors (Predicted Q50 - Genuine Actual) across held-out steps, excluding missing gaps."""
    fig = go.Figure()
    obs_bt = backtest_df[backtest_df["Target_Is_Observed"].astype(bool)].copy()
    if obs_bt.empty:
        return _apply_common_layout(
            fig,
            title="Held-Out Backtest Residuals — Zero Genuine Targets Available",
            height=300,
            margin=dict(l=55, r=25, t=55, b=45),
        )

    errs = obs_bt["Error"].to_numpy(dtype=float)
    colors = ["#22d3ee" if abs(e) == np.min(np.abs(errs)) else "#60a5fa" for e in errs]
    fig.add_trace(
        go.Bar(
            x=pd.to_datetime(obs_bt["Target_Date"]),
            y=errs,
            marker_color=colors,
            name="Signed Error (Q50 - Actual)",
            hovertemplate=f"Target Date: %{{x|%Y-%m-%d}}<br>Error (Q50 - Actual): %{{y:+.4f}} {unit}<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_width=1.2, line_color="#94a3b8")
    _apply_common_layout(
        fig,
        title="Held-Out Causal Backtest Errors (Genuine Targets Only)",
        height=310,
        margin=dict(l=55, r=25, t=55, b=45),
    )
    fig.update_layout(xaxis_title="Held-Out Target Date", yaxis_title=f"Signed Error ({unit})")
    return fig

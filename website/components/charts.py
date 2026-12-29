"""Interactive Plotly chart builders for observations, forecasts, model comparisons, and metrics."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from components.metrics import FAMILY_COLORS, PRIMARY_MODEL

_CHART_FONT = dict(family="DM Sans, -apple-system, sans-serif", size=12, color="#0f172a")


def _apply_common_layout(fig: go.Figure, title: str, height: int, margin: dict) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0f172a")),
        font=_CHART_FONT,
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        height=height,
        margin=margin,
        xaxis=dict(showgrid=True, gridcolor="#f1f5f9", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#f1f5f9", zeroline=False),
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
                line=dict(color="#1d4ed8", width=1.2, dash="dot"),
                marker=dict(size=4.5, color="#1d4ed8"),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=eval_df["Date"],
                y=eval_df["head"],
                mode="lines+markers",
                name="Post-Calibration / Test (Weekly Genuine Obs)",
                line=dict(color="#0f766e", width=1.2, dash="dot"),
                marker=dict(size=4.5, color="#0f766e"),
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
                line=dict(color="#1d4ed8", width=1.45),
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
                line=dict(color="#0f766e", width=1.55),
                connectgaps=False,
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Measured Head: %{y:.3f} m<extra></extra>",
            )
        )

    fig.add_vline(x=cal_end, line_width=1.4, line_dash="dash", line_color="#64748b")
    fig.add_vline(x=first_test_date, line_width=1.4, line_dash="dot", line_color="#dc2626")

    _apply_common_layout(
        fig,
        title=f"{well} — Genuine Measured Hydraulic Head ({sampling_type}, observed == True)",
        height=430,
        margin=dict(l=60, r=25, t=65, b=45),
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Hydraulic Head (m)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
            line=dict(color="#334155", width=1.65),
            marker=dict(size=4.5, color="#334155"),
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
                line=dict(color="#94a3b8", width=1.3),
                marker=dict(size=5, color="#64748b", symbol="circle-open"),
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
                fillcolor="rgba(15, 118, 110, 0.16)",
                line=dict(color="rgba(15, 118, 110, 0)"),
                name=f"80% PI [Q10–Q90] ({band_label})",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=list(x_fcst) + list(x_fcst[::-1]),
                y=list(traj_df[q80_col]) + list(traj_df[q20_col][::-1]),
                fill="toself",
                fillcolor="rgba(15, 118, 110, 0.28)",
                line=dict(color="rgba(15, 118, 110, 0)"),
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
                line=dict(color="#0f766e", width=2.2),
                marker=dict(size=7.5, color="#0f766e"),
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
                    marker=dict(size=13, color="#1d4ed8", symbol="diamond"),
                    hovertemplate=f"Predicted ({selected_horizon}d): %{{y:.4f}} m<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[sel_matched],
                    y=[float(srow["Actual"])],
                    mode="markers",
                    name=f"Matched Actual ({srow['Matched_Actual_Date']}, offset {int(srow['Match_Offset_Days']):+d}d)",
                    marker=dict(size=12, color="#dc2626", symbol="star"),
                    hovertemplate=f"Matched Actual ({srow['Matched_Actual_Date']}): %{{y:.4f}} m<extra></extra>",
                )
            )

    fig.add_vline(x=origin_date, line_width=1.6, line_dash="dash", line_color="#0f172a")

    _apply_common_layout(
        fig,
        title=f"{well} · Origin {origin_date} · {PRIMARY_MODEL} ({band_label})",
        height=460,
        margin=dict(l=60, r=25, t=70, b=45),
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Hydraulic Head (m)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
        line_color="#dc2626",
        annotation_text=f"Genuine Actual = {actual_val:.4f} m",
        annotation_position="top right",
    )

    mode_txt = "Calibrated 80% PI" if use_calibrated else "Raw 80% PI"
    _apply_common_layout(
        fig,
        title=f"All 10 Models — {well} | Origin {origin_date} | Horizon {horizon}d ({mode_txt})",
        height=475,
        margin=dict(l=185, r=35, t=70, b=55),
    )
    fig.update_layout(
        xaxis_title="Predicted Hydraulic Head (m) · Bars Show [Q10, Q90] for Probabilistic Models Only",
        yaxis_title="Model (Ordered by Sample Absolute Error)",
        yaxis=dict(autorange="reversed", showgrid=True, gridcolor="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    _apply_common_layout(
        fig,
        title=title,
        height=420,
        margin=dict(l=185, r=55, t=55, b=45),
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
        xaxis=dict(title="Forecast Horizon (Days)", tickvals=[7, 30, 90, 180, 365], showgrid=True, gridcolor="#f1f5f9"),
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
            marker_color="#94a3b8",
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
            marker_color="#0f766e",
            error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, thickness=1.5),
            text=[f"{v:.1f}%" for v in df["PICP_80_Cal_Pct"]],
            textposition="outside",
            hovertemplate="%{x}<br>Calibrated PICP80: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=80.0,
        line_width=2,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="Nominal 80% Target",
        annotation_position="top left",
    )
    _apply_common_layout(
        fig,
        title="Raw vs. Horizon-Wise CQR Calibrated PICP80 (7 Probabilistic Models)",
        height=450,
        margin=dict(l=60, r=25, t=65, b=70),
    )
    fig.update_layout(
        yaxis_title="Empirical 80% Coverage (%)",
        yaxis=dict(range=[0, 102], showgrid=True, gridcolor="#f1f5f9"),
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
            marker_color="#94a3b8",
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
            marker_color="#1d4ed8",
            text=[f"{v:.4f}" for v in df["WIS_Cal_m"]],
            textposition="outside",
            hovertemplate="%{x}<br>Calibrated WIS: %{y:.4f} m<extra></extra>",
        )
    )
    _apply_common_layout(
        fig,
        title="Raw vs. Calibrated Weighted Interval Score (WIS, Lower Is Better)",
        height=435,
        margin=dict(l=60, r=25, t=65, b=70),
    )
    fig.update_layout(
        yaxis_title="Weighted Interval Score (m)",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig

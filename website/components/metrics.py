"""Formatting helpers, model metadata, metric glossary, and dark-navy glass card renderers."""

from __future__ import annotations

import html
from typing import Dict, List

import pandas as pd
import streamlit as st

PRIMARY_MODEL: str = "Chronos-2 Global LoRA"

MODEL_DISPLAY_ORDER: List[str] = [
    "Chronos-2 Global LoRA",
    "Chronos-2 Zero-Shot",
    "TimesFM 2.5 (200M)",
    "Moirai 1.1-R Base",
    "QuantileLSTM",
    "QuantileNHiTS",
    "QuantileTFT",
    "Day-of-Year Climatology",
    "Seasonal Naive",
    "Persistence",
]

FAMILY_COLORS: Dict[str, str] = {
    "Fine-Tuned TSFM": "#22d3ee",
    "Zero-Shot TSFM": "#60a5fa",
    "Local DL": "#a78bfa",
    "Baseline": "#94a3b8",
}

CALIBRATION_STATUS_STYLES: Dict[str, tuple[str, str, str]] = {
    "NEAR_NOMINAL": ("#6ee7b7", "rgba(16, 185, 129, 0.14)", "rgba(52, 211, 153, 0.35)"),
    "OVERCOVERING": ("#fcd34d", "rgba(245, 158, 11, 0.14)", "rgba(251, 191, 36, 0.35)"),
    "UNDERCOVERING": ("#fca5a5", "rgba(239, 68, 68, 0.14)", "rgba(248, 113, 113, 0.35)"),
    "N/A": ("#cbd5e1", "rgba(148, 163, 184, 0.12)", "rgba(148, 163, 184, 0.28)"),
}

METRIC_GLOSSARY: Dict[str, str] = {
    "MAE (m)": "Mean Absolute Error in meters; lower is better and directly interpretable in hydraulic head units.",
    "RMSE (m)": "Root Mean Squared Error in meters; penalizes large misses more heavily than MAE.",
    "MASE": "Mean Absolute Scaled Error using training-only naive scaling; values < 1.0 outperform training-set seasonal/naive persistence.",
    "KGE": "Kling-Gupta Efficiency combining correlation, variability ratio, and bias ratio; 1.0 is optimal (0.0 indicates poor skill).",
    "WIS (m)": "Weighted Interval Score across Q10..Q90 (proper probabilistic scoring rule combining sharpness and coverage penalty); lower is better.",
    "PICP80 (%)": "Empirical 80% Prediction Interval Coverage Probability (% of observed Test targets inside [Q10, Q90]); nominal target is 80.0%.",
}

BENCHMARK_MODELS_OVERVIEW: List[Dict[str, str]] = [
    {"Model": "Chronos-2 Global LoRA", "Family": "Fine-Tuned TSFM", "Intervals": "Yes (Q10–Q90)", "Spec": "amazon/chronos-2 · LoRA r=8, alpha=16 (1.00% trainable)"},
    {"Model": "Chronos-2 Zero-Shot", "Family": "Zero-Shot TSFM", "Intervals": "Yes (Q10–Q90)", "Spec": "amazon/chronos-2 · Direct multi-step quantile head"},
    {"Model": "TimesFM 2.5 (200M)", "Family": "Zero-Shot TSFM", "Intervals": "Yes (Q10–Q90)", "Spec": "google/timesfm-2.5-200m-pytorch · Continuous quantile head"},
    {"Model": "Moirai 1.1-R Base", "Family": "Zero-Shot TSFM", "Intervals": "Yes (Q10–Q90)", "Spec": "Salesforce/moirai-1.1-R-base · Masked mixture distribution"},
    {"Model": "QuantileLSTM", "Family": "Local DL", "Intervals": "Yes (Q10–Q90)", "Spec": "Pure PyTorch LSTM + NonCrossingQuantileProjection"},
    {"Model": "QuantileNHiTS", "Family": "Local DL", "Intervals": "Yes (Q10–Q90)", "Spec": "Pure PyTorch N-HiTS + MaskedPinballLoss"},
    {"Model": "QuantileTFT", "Family": "Local DL", "Intervals": "Yes (Q10–Q90)", "Spec": "Pure PyTorch Temporal Fusion Transformer + MaskedPinballLoss"},
    {"Model": "Day-of-Year Climatology", "Family": "Baseline", "Intervals": "No (Point Only)", "Spec": "Historical DOY mean across genuine observed training records"},
    {"Model": "Seasonal Naive", "Family": "Baseline", "Intervals": "No (Point Only)", "Spec": "Causal 365-day seasonal lag from genuine historical records"},
    {"Model": "Persistence", "Family": "Baseline", "Intervals": "No (Point Only)", "Spec": "Latest genuine observed head <= forecast origin"},
]


def fmt_num(val: object, decimals: int = 4, suffix: str = "") -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.{decimals}f}{suffix}"


def status_badge_html(status: object) -> str:
    label = "N/A" if status is None or pd.isna(status) else str(status)
    fg, bg, border = CALIBRATION_STATUS_STYLES.get(label, CALIBRATION_STATUS_STYLES["N/A"])
    return (
        f'<span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;font-weight:600;'
        f'color:{fg};background:{bg};border:1px solid {border};border-radius:999px;'
        f'padding:0.15rem 0.55rem;">{html.escape(label)}</span>'
    )


def metric_card_html(label: str, value: str, sub: str = "") -> str:
    return (
        '<div class="kpi-card reveal">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        "</div>"
    )


def render_page_header(badge: str, title: str, subtitle: str) -> None:
    """Render a consistent portfolio-inspired dark glass banner across all six dashboard pages."""
    st.markdown(
        f"""
        <div class="page-header-card reveal">
            <div class="hero-badge"><span class="status-dot"></span>{html.escape(badge)}</div>
            <h1 class="page-header-title">{html.escape(title)}</h1>
            <p class="page-header-desc">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chart_caption(text: str) -> None:
    """Render a high-contrast explanatory caption below an interactive chart."""
    st.markdown(
        f'<div class="chart-caption-box">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )

"""Main Streamlit entry point for the Groundwater TSFM research demonstration website."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_WEBSITE_ROOT = Path(__file__).resolve().parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from components.intro import render_cinematic_intro  # noqa: E402
from components.styles import inject_dashboard_css, inject_portfolio_effects  # noqa: E402
from config import ACADEMIC_CONTEXT  # noqa: E402
from pages.country_dashboard import render_country_dashboard  # noqa: E402
from pages.custom_prediction import render_custom_prediction  # noqa: E402
from pages.evaluation_dashboard import render_evaluation_dashboard  # noqa: E402
from pages.forecast_dashboard import render_forecast_dashboard  # noqa: E402
from pages.home import render_home_page  # noqa: E402
from pages.model_comparison import render_model_comparison  # noqa: E402
from utils.data_loader import validate_all_datasets  # noqa: E402


st.set_page_config(
    page_title="Groundwater TSFM Research Dashboard",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    if "gw_intro_completed" not in st.session_state:
        st.session_state["gw_intro_completed"] = False

    if not st.session_state["gw_intro_completed"]:
        if render_cinematic_intro():
            return

    inject_dashboard_css()
    inject_portfolio_effects()

    home_page = st.Page(render_home_page, title="Home Overview", icon="🏠", default=True)
    country_page = st.Page(render_country_dashboard, title="Country & Well Map", icon="🗺️")
    forecast_page = st.Page(render_forecast_dashboard, title="Forecast Dashboard", icon="📈")
    comparison_page = st.Page(render_model_comparison, title="10-Model Comparison", icon="⚖️")
    evaluation_page = st.Page(render_evaluation_dashboard, title="Evaluation Dashboard", icon="📊")
    custom_page = st.Page(render_custom_prediction, title="Custom Groundwater Prediction", icon="📤")

    nav = st.navigation(
        [home_page, country_page, forecast_page, comparison_page, evaluation_page, custom_page]
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand-card">
                <div class="sidebar-brand-title">💧 Groundwater TSFM</div>
                <div class="sidebar-brand-sub">{ACADEMIC_CONTEXT}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        validation = validate_all_datasets()
        if validation["passed"]:
            pill_bg, pill_fg, pill_bd, pill_txt = (
                "rgba(16, 185, 129, 0.14)",
                "#6ee7b7",
                "rgba(52, 211, 153, 0.35)",
                "DATA INTEGRITY: 6/6 PASS",
            )
        else:
            pill_bg, pill_fg, pill_bd, pill_txt = (
                "rgba(239, 68, 68, 0.16)",
                "#fca5a5",
                "rgba(248, 113, 113, 0.38)",
                "DATA INTEGRITY: CHECK FAILED",
            )
        st.markdown(
            f'<span class="sidebar-status-pill" style="background:{pill_bg};color:{pill_fg};border:1px solid {pill_bd};">{pill_txt}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sidebar-proto-box">
                <strong>Benchmark Scope (Read-Only)</strong><br/>
                • <b>Wells:</b> 5 sites across 4 countries<br/>
                • <b>Models:</b> 10 (4 TSFMs, 3 DL, 3 Baselines)<br/>
                • <b>Test Set:</b> 222 origins · 1,105 targets<br/>
                • <b>Horizons:</b> 7, 30, 90, 180, 365 days<br/>
                • <b>Calibration:</b> Pre-test Horizon-Wise CQR
            </div>
            """,
            unsafe_allow_html=True,
        )

    nav.run()


if __name__ == "__main__":
    main()

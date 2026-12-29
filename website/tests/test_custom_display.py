"""Stage F4 automated verification tests: interactive Plotly visualizers, layer controls, and edge displays."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WEBSITE_ROOT = Path(__file__).resolve().parent.parent
if str(_WEBSITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WEBSITE_ROOT))

from components.charts import plot_custom_backtest_residuals, plot_custom_forecast_timeline
from utils.custom_inference import BacktestMetrics, CustomForecastResult, run_custom_chronos_forecast
from utils.custom_upload import parse_and_diagnose_upload
from utils.custom_validation import validate_custom_upload


def test_stage_f4_charts_all_frequencies_and_toggles() -> None:
    # 1. Daily series with missing gap + real inference -> verify traces under layer combinations
    d_dates = pd.date_range("2022-01-01", periods=160, freq="D")
    d_df = pd.DataFrame({"Date": d_dates.strftime("%Y-%m-%d"), "head": 12.0 + np.sin(np.linspace(0, 6, 160))})
    d_df = d_df.drop(index=[50, 51, 52]).reset_index(drop=True)
    parsed_d = parse_and_diagnose_upload(
        raw_df=d_df,
        filename="daily_160.csv",
        file_size_bytes=512,
        date_column="Date",
        measurement_column="head",
        unit="m",
        confirmed_frequency="Daily",
    )
    val_d = validate_custom_upload(parsed_d, horizon_steps=14)
    fc_d = run_custom_chronos_forecast(val_d, horizon_steps=14, prefer_gpu=False)
    assert fc_d.ok

    # Full chart: history + backtest + future
    fig_all = plot_custom_forecast_timeline(
        val_d.aligned_df,
        fc_d,
        show_history=True,
        show_backtest=True,
        show_future=True,
        recent_context_only=False,
    )
    trace_names = [t.name for t in fig_all.data if t.name]
    assert any("Historical Context" in n for n in trace_names)
    assert any("Backtest Predicted Q50" in n for n in trace_names)
    assert any("Held-Out Actuals" in n for n in trace_names)
    assert any("Future Forecast Q50" in n for n in trace_names)
    # History trace must preserve gaps without connecting across missing days
    assert fig_all.data[0].connectgaps is False

    # Future-only toggle
    fig_fut_only = plot_custom_forecast_timeline(
        val_d.aligned_df,
        fc_d,
        show_history=False,
        show_backtest=False,
        show_future=True,
    )
    assert all("Future" in (t.name or "Future") for t in fig_fut_only.data)

    # Backtest residual bar chart
    res_fig = plot_custom_backtest_residuals(fc_d.backtest_df, unit="m")
    assert len(res_fig.data) == 1

    # 2. Weekly & Monthly visualizers
    w_dates = pd.date_range("2022-01-04", periods=70, freq="7D")
    w_df = pd.DataFrame({"Date": w_dates.strftime("%Y-%m-%d"), "head": np.linspace(5.0, 6.2, 70)})
    val_w = validate_custom_upload(
        parse_and_diagnose_upload(w_df, "weekly.csv", 256, "Date", "head", unit="cm", confirmed_frequency="Weekly"),
        horizon_steps=8,
    )
    fc_w = run_custom_chronos_forecast(val_w, horizon_steps=8, prefer_gpu=False)
    assert fc_w.ok
    fig_w = plot_custom_forecast_timeline(val_w.aligned_df, fc_w)
    assert "Weekly" in fig_w.layout.title.text
    assert "(cm)" in fig_w.layout.yaxis.title.text

    m_dates = pd.date_range("2020-01-01", periods=36, freq="MS")
    m_df = pd.DataFrame({"Date": m_dates.strftime("%Y-%m-%d"), "head": np.linspace(18.0, 20.0, 36)})
    val_m = validate_custom_upload(
        parse_and_diagnose_upload(
            m_df,
            "monthly.csv",
            256,
            "Date",
            "head",
            unit="ft",
            convention="Depth to Water Below Ground Surface (higher = deeper water table)",
            confirmed_frequency="Monthly",
        ),
        horizon_steps=6,
    )
    fc_m = run_custom_chronos_forecast(val_m, horizon_steps=6, prefer_gpu=False)
    assert fc_m.ok
    fig_m = plot_custom_forecast_timeline(val_m.aligned_df, fc_m, recent_context_only=True)
    assert "Monthly" in fig_m.layout.title.text
    assert "Depth to Water BGS (ft)" == fig_m.layout.yaxis.title.text

    # 3. Graceful N/A backtest residual chart
    empty_res_fig = plot_custom_backtest_residuals(pd.DataFrame(columns=["Target_Is_Observed", "Error", "Target_Date"]), unit="m")
    assert len(empty_res_fig.data) == 0


def test_all_six_streamlit_pages_render_cleanly() -> None:
    """Verify app.py and all 6 page renderers (5 original + new Custom Prediction) load with zero exceptions."""
    from streamlit.testing.v1 import AppTest

    root = str(_WEBSITE_ROOT.resolve())
    at_app = AppTest.from_file(str(_WEBSITE_ROOT / "app.py"), default_timeout=20).run()
    assert not at_app.exception, f"app.py failed: {at_app.exception}"

    pages = (
        ("home", "render_home_page"),
        ("country_dashboard", "render_country_dashboard"),
        ("forecast_dashboard", "render_forecast_dashboard"),
        ("model_comparison", "render_model_comparison"),
        ("evaluation_dashboard", "render_evaluation_dashboard"),
        ("custom_prediction", "render_custom_prediction"),
    )
    for mod, fn in pages:
        code = f"import sys\nsys.path.insert(0, r'{root}')\nfrom pages.{mod} import {fn}\n{fn}()\n"
        at = AppTest.from_string(code, default_timeout=20).run()
        assert not at.exception, f"{mod}.{fn} failed: {at.exception}"

    # Verify torch is NEVER imported when rendering existing pages/app startup
    assert "torch" not in sys.modules


if __name__ == "__main__":
    test_stage_f4_charts_all_frequencies_and_toggles()
    test_all_six_streamlit_pages_render_cleanly()
    print("[PASS] All Stage F4 interactive chart, display, and 6-page Streamlit AppTest checks passed.")

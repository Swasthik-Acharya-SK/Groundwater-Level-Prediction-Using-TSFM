"""Phase F1 — Custom Groundwater Prediction: CSV upload, column mapping, metadata & frequency detection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    plot_custom_backtest_residuals,
    plot_custom_forecast_timeline,
    plot_uploaded_groundwater_series,
)
from components.metrics import fmt_num, metric_card_html, render_chart_caption, render_page_header
from utils.custom_exports import (
    build_export_filenames,
    build_forecast_csv_bytes,
    build_forecast_summary_json_bytes,
    build_validation_report_csv_bytes,
    build_validation_report_json_bytes,
)
from utils.custom_inference import (
    MODEL_DISPLAY_NAME,
    detect_inference_environment,
    run_custom_chronos_forecast,
)
from utils.custom_upload import (
    MEASUREMENT_CONVENTIONS,
    MEASUREMENT_UNITS,
    SUPPORTED_FREQUENCIES,
    infer_default_columns,
    parse_and_diagnose_upload,
    read_uploaded_csv_bytes,
)
from utils.custom_validation import (
    DUPLICATE_POLICIES,
    FREQUENCY_SPECS,
    validate_custom_upload,
)


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_custom_prediction() -> None:
    """Render the Stage F1–F5 Custom Groundwater Prediction CSV upload, validation, Chronos-2 workflow, and exports."""
    render_page_header(
        badge="Phase F1–F5 · Custom Upload, Validation, Chronos-2 Forecast & Exports",
        title="Custom Groundwater Prediction",
        subtitle=(
            "Upload your own Daily, Weekly, or Monthly groundwater time-series CSV, enforce strict duplicate/gap "
            "and historical-context validation, evaluate a single-origin causal holdout, generate native "
            "probabilistic Chronos-2 Zero-Shot forecasts (Q10–Q90), and export structured reports."
        ),
    )

    # Scoped responsive rules & portfolio workflow presentation for Custom Prediction across 1920/1366/768/390px
    st.markdown(
        _html_block(
            """
            <style>
            .gw-cp-steps-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.85rem;
                margin-bottom: 1rem;
            }
            .gw-cp-kpi-grid {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0.85rem;
                margin-bottom: 1rem;
            }
            .gw-cp-kpi-grid .kpi-value {
                font-size: 1.06rem;
                word-break: break-word;
            }
            .gw-cp-panel-head {
                font-size: 0.96rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.14rem;
            }
            .gw-cp-panel-sub {
                font-size: 0.78rem;
                color: #94a3b8;
                margin-bottom: 0.55rem;
            }
            @media (max-width: 1240px) {
                .gw-cp-kpi-grid {
                    grid-template-columns: repeat(3, minmax(0, 1fr));
                }
            }
            @media (max-width: 1120px) {
                .gw-cp-steps-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap !important;
                    gap: 0.75rem !important;
                }
                [data-testid="stMain"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    flex: 1 1 215px !important;
                    min-width: 210px !important;
                }
            }
            @media (max-width: 860px) {
                .gw-cp-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
            }
            @media (max-width: 640px) {
                .gw-cp-steps-grid,
                .gw-cp-kpi-grid {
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
            <div class="gw-cp-steps-grid">
                <div class="objective-card reveal">
                    <div class="objective-id">Stage F1 · Ingest</div>
                    <div class="objective-title">CSV Upload & Cadence</div>
                    <div class="objective-text">Map date/value columns, units, and confirm Daily, Weekly, or Monthly frequency.</div>
                </div>
                <div class="objective-card reveal">
                    <div class="objective-id">Stage F2 · Audit</div>
                    <div class="objective-title">Validation & Gap Safety</div>
                    <div class="objective-text">Enforce duplicate policies and preserve missing calendar gaps cleanly as NaN.</div>
                </div>
                <div class="objective-card reveal">
                    <div class="objective-id">Stage F3–F4 · Inference</div>
                    <div class="objective-title">Chronos-2 Zero-Shot</div>
                    <div class="objective-text">Generate native Q10–Q90 forecasts plus single-origin causal holdout metrics.</div>
                </div>
                <div class="objective-card reveal">
                    <div class="objective-id">Stage F5 · Export</div>
                    <div class="objective-title">Audited Reports</div>
                    <div class="objective-text">Download synchronized Forecast CSV, Summary JSON, and Validation reports.</div>
                </div>
            </div>
            <div class="highlight-card reveal" style="margin-bottom:1.1rem;">
                <div class="objective-id">Supported Inference Scope (Honest Capability Boundary)</div>
                <div class="objective-text">
                    Only <b>Chronos-2 Zero-Shot</b> (<code>amazon/chronos-2</code>) is supported for custom user-series inference across
                    <b>Daily</b>, <b>Weekly</b>, and <b>Monthly</b> cadences with native raw quantiles (uncalibrated <code>Q10–Q90</code>).
                    The other 9 benchmark models are not claimed to support arbitrary uploaded CSV files, and original benchmark
                    evaluation results remain strictly isolated and unmodified.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 1. File Uploader Container
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Upload Historical Groundwater CSV",
            type=["csv"],
            key="custom_csv_uploader",
            help=(
                "Provide a CSV containing at least a date column and a numeric groundwater level column "
                "(Daily, Weekly, or Monthly observations)."
            ),
        )

        if uploaded_file is None:
            st.markdown(
                """
                **Expected CSV Format Checklist:**
                - At least **2 columns**: a parseable date column (e.g. `YYYY-MM-DD`) and a numeric water-level column.
                - One regular sampling cadence: **Daily**, **Weekly**, or **Monthly** (never assumed interchangeable).
                - Missing measurements left blank / `NaN` (gaps are preserved transparently without silent interpolation).
                """
            )
            st.session_state.pop("custom_upload_parse_result", None)
            st.session_state.pop("custom_forecast_payload", None)
            st.session_state.pop("custom_last_file_sig", None)
            st.session_state.pop("custom_freq_sync_key", None)
            return

        file_bytes = uploaded_file.getvalue()
        raw_df, read_errors = read_uploaded_csv_bytes(file_bytes, uploaded_file.name)
        if read_errors or raw_df is None:
            for err in read_errors:
                st.error(err)
            st.session_state.pop("custom_upload_parse_result", None)
            st.session_state.pop("custom_forecast_payload", None)
            return

        st.caption(
            f"Loaded **{uploaded_file.name}** · **{len(raw_df):,}** rows × **{len(raw_df.columns)}** columns "
            f"({len(file_bytes) / 1024.0:.1f} KB)"
        )

    # 2. Schema Mapping, Unit & Convention Configuration
    cols = [str(c) for c in raw_df.columns]
    default_date_col, default_meas_col = infer_default_columns(raw_df)

    # Reset widget keys cleanly when a new CSV is uploaded (including size changes)
    file_sig = f"{uploaded_file.name}::{len(file_bytes)}"
    if st.session_state.get("custom_last_file_sig") != file_sig:
        st.session_state["custom_last_file_sig"] = file_sig
        st.session_state.pop("custom_date_col", None)
        st.session_state.pop("custom_meas_col", None)
        st.session_state.pop("custom_forecast_payload", None)
    if st.session_state.get("custom_date_col") not in cols:
        st.session_state.pop("custom_date_col", None)
    if st.session_state.get("custom_meas_col") not in cols:
        st.session_state.pop("custom_meas_col", None)

    with st.container(border=True):
        st.markdown("#### Step 1 · Column Mapping, Measurement Metadata & Frequency Confirmation")
        c1, c2, c3, c4 = st.columns([1.05, 1.05, 0.7, 1.45])

        with c1:
            date_col = st.selectbox(
                "Date Column",
                options=cols,
                index=cols.index(default_date_col),
                key="custom_date_col",
                help="Column containing observation dates (e.g., 2020-01-15).",
            )
        with c2:
            meas_col = st.selectbox(
                "Groundwater Measurement Column",
                options=cols,
                index=cols.index(default_meas_col),
                key="custom_meas_col",
                help="Numeric column measuring hydraulic head or depth to water.",
            )
        with c3:
            unit = st.selectbox(
                "Units",
                options=list(MEASUREMENT_UNITS),
                index=0,
                key="custom_unit",
                help="Preserve original units cleanly (`m`, `cm`, or `ft`) without hidden unit conversion.",
            )
        with c4:
            convention = st.selectbox(
                "Measurement Convention",
                options=list(MEASUREMENT_CONVENTIONS.keys()),
                index=0,
                key="custom_convention",
                help="Clarifies whether increasing numbers mean rising water elevation or deeper depth below surface.",
            )

        # Preliminary cadence detection on selected date column so user can review before confirming
        pre_result = parse_and_diagnose_upload(
            raw_df=raw_df,
            filename=uploaded_file.name,
            file_size_bytes=len(file_bytes),
            date_column=date_col,
            measurement_column=meas_col,
            unit=unit,
            convention=convention,
            confirmed_frequency=None,
        )
        freq_info = pre_result.detected_frequency_info

        f_col1, f_col2 = st.columns([1.15, 2.25])
        with f_col1:
            freq_options = list(SUPPORTED_FREQUENCIES)
            det_freq = freq_info.detected_frequency
            default_freq_idx = freq_options.index(det_freq) if det_freq in freq_options else 0
            if st.session_state.get("custom_freq_sync_key") != f"{file_sig}::{date_col}":
                st.session_state["custom_freq_sync_key"] = f"{file_sig}::{date_col}"
                st.session_state.pop("custom_confirmed_freq", None)

            confirmed_freq = st.selectbox(
                "Confirmed Sampling Frequency",
                options=freq_options,
                index=default_freq_idx,
                key=f"custom_confirmed_freq_{file_sig}_{date_col}",
                help=(
                    "Daily, Weekly, and Monthly inputs are handled separately and are not interchangeable. "
                    "Confirm that your selection matches the detected sampling cadence."
                ),
            )
        with f_col2:
            if det_freq is not None:
                st.info(
                    f"**Detected Cadence: `{det_freq}`** (`{freq_info.confidence}` confidence) — "
                    f"{freq_info.rationale}"
                )
            else:
                st.warning(
                    f"**Cadence Diagnosis: `Irregular / Ambiguous`** — {freq_info.rationale}"
                )

    # Full Parse & Quality Diagnostic Result with Confirmed Frequency
    parse_result = parse_and_diagnose_upload(
        raw_df=raw_df,
        filename=uploaded_file.name,
        file_size_bytes=len(file_bytes),
        date_column=date_col,
        measurement_column=meas_col,
        unit=unit,
        convention=convention,
        confirmed_frequency=confirmed_freq,
    )
    st.session_state["custom_upload_parse_result"] = parse_result

    # Hard Parse Errors vs Warnings
    for err in parse_result.errors:
        st.error(f"**Parse Error:** {err}")
    for warn in parse_result.warnings:
        st.warning(f"**Data Diagnostic Notice:** {warn}")

    if not parse_result.is_parse_valid:
        st.stop()

    # 3. KPI Summary Strip (Responsive CSS Grid)
    span_txt = (
        f"{parse_result.date_start} -> {parse_result.date_end}"
        if parse_result.date_start and parse_result.date_end
        else "N/A"
    )
    rng_txt = (
        f"{parse_result.value_min:.3f} to {parse_result.value_max:.3f} {parse_result.unit}"
        if parse_result.value_min is not None and parse_result.value_max is not None
        else "N/A"
    )
    mean_txt = (
        f"mean {parse_result.value_mean:.3f} ± {parse_result.value_std:.3f}"
        if parse_result.value_mean is not None and parse_result.value_std is not None
        else ""
    )
    st.markdown(
        _html_block(
            f"""
            <div class="gw-cp-kpi-grid">
                {metric_card_html("Genuine Valid Obs", f"{parse_result.valid_pair_count:,}", f"out of {parse_result.raw_row_count:,} raw rows")}
                {metric_card_html("Confirmed Cadence", str(parse_result.confirmed_frequency or "Unresolved"), span_txt)}
                {metric_card_html("Missing / Non-Numeric", f"{parse_result.missing_value_count + parse_result.non_numeric_count:,}", f"{parse_result.missing_value_count} blank · {parse_result.non_numeric_count} text")}
                {metric_card_html("Duplicate Dates", f"{parse_result.duplicate_date_count:,}", f"{parse_result.duplicate_value_conflict_count} conflicting")}
                {metric_card_html("Measured Range", rng_txt, mean_txt)}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 4. Interactive Genuine Uploaded Historical Chart
    st.markdown('<div class="section-heading reveal">Uploaded Historical Measurements (Genuine Only)</div>', unsafe_allow_html=True)
    fig = plot_uploaded_groundwater_series(
        genuine_df=parse_result.genuine_df,
        filename=parse_result.filename,
        frequency=parse_result.confirmed_frequency,
        unit=parse_result.unit,
        convention=parse_result.convention,
    )
    st.plotly_chart(fig, width="stretch")
    render_chart_caption(
        f"Displaying {parse_result.valid_pair_count:,} strictly genuine parsed measurements from "
        f"`{parse_result.filename}` (`{parse_result.measurement_column}` in `{parse_result.unit}`, "
        f"{parse_result.convention}). Missing/invalid records are never interpolated."
    )

    # 5. Detailed Quality Audit Tabs (Raw Preview, Invalid/Missing Rows, Duplicates, Cadence Breakdown)
    t_prev, t_issues, t_dups, t_cadence = st.tabs(
        [
            "Raw & Parsed Preview",
            f"Flagged Invalid / Missing ({len(parse_result.invalid_rows_df)})",
            f"Duplicate Dates ({parse_result.duplicate_date_count})",
            "Sampling Cadence Metrics",
        ]
    )

    with t_prev:
        preview_df = parse_result.parsed_df.head(200).copy()
        preview_df["date"] = pd.to_datetime(preview_df["date"]).dt.strftime("%Y-%m-%d").fillna("INVALID")
        st.dataframe(preview_df, width="stretch", hide_index=True)

    with t_issues:
        if parse_result.invalid_rows_df.empty:
            st.success("Zero invalid dates, blank missing values, non-numeric text entries, or infinite numbers detected.")
        else:
            st.dataframe(parse_result.invalid_rows_df, width="stretch", hide_index=True)

    with t_dups:
        if parse_result.duplicate_dates_df.empty:
            st.success("Zero duplicate dates detected in the uploaded series.")
        else:
            dup_show = parse_result.duplicate_dates_df.copy()
            dup_show["date"] = pd.to_datetime(dup_show["date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(dup_show, width="stretch", hide_index=True)

    with t_cadence:
        cad_rows = [
            {"Metric": "Detected Frequency", "Value": str(freq_info.detected_frequency or "Irregular / Unresolved")},
            {"Metric": "Confirmed Frequency", "Value": str(parse_result.confirmed_frequency or "Unresolved")},
            {"Metric": "Confidence", "Value": freq_info.confidence},
            {"Metric": "Median Step (days)", "Value": f"{freq_info.median_gap_days:.2f}" if freq_info.median_gap_days is not None else "N/A"},
            {"Metric": "Min / Max Step (days)", "Value": f"{freq_info.min_gap_days:.0f} / {freq_info.max_gap_days:.0f}" if freq_info.min_gap_days is not None else "N/A"},
            {"Metric": "1-Day Interval Share", "Value": f"{freq_info.daily_share * 100:.1f}%"},
            {"Metric": "6–8 Day (Weekly) Share", "Value": f"{freq_info.weekly_share * 100:.1f}%"},
            {"Metric": "Consecutive Calendar Month Share", "Value": f"{freq_info.monthly_share * 100:.1f}%"},
            {"Metric": "Sub-Daily Clock Timestamps Found", "Value": str(freq_info.subdaily_timestamp_count)},
            {"Metric": "Chronological Order on Upload", "Value": "Yes" if parse_result.is_chronological_input else "No (unordered input)"},
        ]
        st.dataframe(pd.DataFrame(cad_rows), width="stretch", hide_index=True)

    # 6. Stage F2 — Strict Data Validation, Duplicate Resolution & Context Adequacy
    st.markdown(
        '<div class="section-heading reveal">Stage F2 · Strict Validation, Duplicate Resolution & Context Adequacy</div>',
        unsafe_allow_html=True,
    )

    spec = FREQUENCY_SPECS.get(parse_result.confirmed_frequency or "Daily", FREQUENCY_SPECS["Daily"])

    with st.container(border=True):
        v1, v2 = st.columns([1.65, 1.0])
        with v1:
            policy_keys = list(DUPLICATE_POLICIES.keys())
            duplicate_policy = st.selectbox(
                "Duplicate Timestamp Policy",
                options=policy_keys,
                index=0,
                format_func=lambda k: DUPLICATE_POLICIES[k],
                key="custom_duplicate_policy",
                help=(
                    "Conflicting duplicates are rejected by default. Conflicting measurements are never silently averaged."
                ),
            )
        with v2:
            horizon_options = list(spec.allowed_horizons)
            default_hz_idx = horizon_options.index(spec.default_horizon)
            horizon_steps = st.selectbox(
                f"Target Forecast Horizon ({spec.step_unit_plural.title()})",
                options=horizon_options,
                index=default_hz_idx,
                key=f"custom_horizon_{spec.frequency}",
                help=(
                    f"Used in Stage F2 to check whether sufficient historical observations exist for a causal "
                    f"+{spec.step_unit} held-out backtest."
                ),
            )

    val_result = validate_custom_upload(
        parse_result=parse_result,
        duplicate_policy=duplicate_policy,
        horizon_steps=int(horizon_steps),
    )
    report = val_result.report
    st.session_state["custom_validation_result"] = val_result

    if report.overall_status == "PASS":
        st.success(
            f"**Stage F2 Validation PASSED:** {report.valid_observation_count:,} genuine `{report.confirmed_frequency}` "
            f"observations aligned ({report.missing_calendar_periods:,} explicit NaN gaps; "
            f"held-out +{report.selected_horizon_steps}-{report.horizon_unit} backtest = `{report.backtest_suitability}`)."
        )
    elif report.overall_status == "WARNING":
        st.warning(
            f"**Stage F2 Validation PASSED WITH WARNINGS:** {report.valid_observation_count:,} genuine "
            f"`{report.confirmed_frequency}` observations ready for inference, subject to the caveats listed below."
        )
    else:
        st.error(
            "**Stage F2 Validation FAILED (Dataset Incompatible / Blocked):** Review the failing rules below before proceeding."
        )

    # Granular Check Breakdown + Structured Validation Report
    t_checks, t_report, t_grid = st.tabs(
        [
            f"Validation Rule Checks ({len(report.checks)})",
            "Structured Validation Report",
            f"Gap-Preserved Regular Grid ({report.total_calendar_periods:,} periods)",
        ]
    )

    with t_checks:
        check_rows = [
            {"Rule": c.check_name, "Status": c.status, "Explanation": c.detail}
            for c in report.checks
        ]
        st.dataframe(pd.DataFrame(check_rows), width="stretch", hide_index=True)

        if not val_result.bin_collisions_df.empty:
            st.error(
                f"Detected {len(val_result.bin_collisions_df)} rows falling into duplicate `{report.confirmed_frequency}` calendar bins:"
            )
            col_df = val_result.bin_collisions_df.copy()
            col_df["date"] = pd.to_datetime(col_df["date"]).dt.strftime("%Y-%m-%d")
            col_df["period_date"] = pd.to_datetime(col_df["period_date"]).dt.strftime("%Y-%m-%d")
            st.dataframe(col_df[["raw_row_idx", "date", "period_date", "value"]], width="stretch", hide_index=True)

    with t_report:
        st.dataframe(pd.DataFrame(report.to_summary_rows()), width="stretch", hide_index=True)
        st.caption(
            "Validation note: Minimum observation thresholds (Daily >= 90, Weekly >= 52, Monthly >= 24) gate structural "
            "compatibility only and are NOT guarantees of forecast accuracy."
        )

    with t_grid:
        if val_result.aligned_df.empty:
            st.info("Regular calendar grid was not constructed because blocking Stage F2 checks failed.")
        else:
            grid_show = val_result.aligned_df.copy()
            grid_show["period_date"] = pd.to_datetime(grid_show["period_date"]).dt.strftime("%Y-%m-%d")
            grid_show["raw_observation_date"] = pd.to_datetime(grid_show["raw_observation_date"]).dt.strftime("%Y-%m-%d").fillna("—")
            st.dataframe(grid_show.head(300), width="stretch", hide_index=True)
            st.caption(
                f"Showing up to 300 aligned `{report.confirmed_frequency}` slots under rule: {report.grid_anchor_rule}. "
                f"Every missing slot remains `NaN` (`observed == False`, `interpolated == False`)."
            )

    st.caption(
        "Stages F1 & F2 complete: no silent interpolation or averaging was performed."
    )

    # 7. Stage F3/F4 — Chronos-2 Zero-Shot Inference & Interactive Forecast Results
    st.markdown(
        '<div class="section-heading reveal">Stage F3–F4 · Chronos-2 Zero-Shot Forecast & Causal Backtest Results</div>',
        unsafe_allow_html=True,
    )

    env_info = detect_inference_environment()
    with st.container(border=True):
        r_left, r_right = st.columns([2.2, 1.0])
        with r_left:
            st.markdown(
                f"**Selected Model:** `{MODEL_DISPLAY_NAME}` (`amazon/chronos-2`, native raw quantiles Q10–Q90; "
                "all other 9 benchmark models are not claimed to support arbitrary user uploads)."
            )
            if env_info.ready:
                st.caption(f"Execution Engine Ready: `{env_info.execution_mode}` — {env_info.reason}")
            else:
                st.error(f"Inference Engine Unavailable: {env_info.reason}")

        with r_right:
            run_disabled = (not val_result.is_valid) or (not env_info.ready)
            run_clicked = st.button(
                f"Generate +{report.selected_horizon_steps}-{report.horizon_unit} Forecast",
                type="primary",
                disabled=run_disabled,
                key="run_custom_chronos_btn",
                use_container_width=True,
            )

    forecast_sig = (
        parse_result.filename,
        parse_result.raw_row_count,
        parse_result.date_column,
        parse_result.measurement_column,
        parse_result.unit,
        parse_result.convention,
        report.confirmed_frequency,
        report.duplicate_policy,
        report.selected_horizon_steps,
    )

    if run_clicked and not run_disabled:
        with st.spinner(
            f"Running {MODEL_DISPLAY_NAME} (`amazon/chronos-2`) for +{report.selected_horizon_steps} "
            f"{report.horizon_unit}(s) + single-origin causal holdout..."
        ):
            fc_res = run_custom_chronos_forecast(
                validation_result=val_result,
                horizon_steps=int(report.selected_horizon_steps),
                prefer_gpu=True,
            )
        st.session_state["custom_forecast_payload"] = {"sig": forecast_sig, "result": fc_res}

    saved_payload = st.session_state.get("custom_forecast_payload")
    active_fc = (
        saved_payload["result"]
        if isinstance(saved_payload, dict) and saved_payload.get("sig") == forecast_sig
        else None
    )

    if active_fc is None:
        if not val_result.is_valid:
            st.info("Forecast generation is disabled until all blocking Stage F2 validation rules pass.")
        else:
            st.info(
                f"Dataset validated (`{report.confirmed_frequency}`, {report.valid_observation_count:,} genuine observations). "
                f"Click **Generate +{report.selected_horizon_steps}-{report.horizon_unit} Forecast** above to run genuine "
                f"{MODEL_DISPLAY_NAME} inference."
            )
    elif not active_fc.ok:
        st.error(f"**Forecast Execution Error:** {active_fc.error}")

    if active_fc is not None and active_fc.ok:
        _render_stage_f4_results(val_result, active_fc)

    _render_stage_f5_exports(parse_result, val_result, active_fc)


def _render_stage_f4_results(val_result, active_fc) -> None:
    """Render Stage F4 transparency banner, causal backtest KPIs, interactive chart, and tables."""
    for warn in active_fc.warnings:
        st.warning(f"**Forecast Notice:** {warn}")

    # Scientific Transparency Banner
    meta = active_fc.runtime_meta
    bt_m = active_fc.backtest_metrics
    exec_mode = str(meta.get("execution_mode", "unknown"))
    device_used = str(meta.get("device", "unknown"))
    inf_wall = meta.get("subprocess_wall_seconds") or meta.get("total_wall_seconds")
    fut_inf = meta.get("future_inference_seconds")
    peak_mb = (meta.get("memory_after_inference_mb") or {}).get("peak_working_set_mb")
    timing_bits = [f"engine `{exec_mode}`", f"device `{device_used}`"]
    if fut_inf is not None:
        timing_bits.append(f"forward pass `{fut_inf:.3f}s`")
    if inf_wall is not None:
        timing_bits.append(f"total wall `{inf_wall:.2f}s`")
    if peak_mb is not None:
        timing_bits.append(f"peak worker RAM `{peak_mb:.1f} MB`")

    st.info(
        f"**Scientific Disclosure — {active_fc.model_name} (`{active_fc.checkpoint}`):** "
        f"**{active_fc.frequency}** cadence · **+{active_fc.horizon_steps} {active_fc.horizon_unit}(s)** · "
        f"Unit: **`{active_fc.unit}`** (`{active_fc.convention}`) · "
        f"Runtime: {', '.join(timing_bits)}. "
        "Prediction intervals are **native raw quantiles (`Q10–Q90`, uncalibrated)** — CQR is not fitted to custom uploads. "
        "Held-out accuracy comes from a **single-origin causal holdout** (not multi-origin rolling evaluation), and future "
        "values are model forecasts, never actual measurements."
    )

    # Single-Origin Causal Held-Out Backtest Accuracy Dashboard
    st.markdown(
        '<div class="section-heading reveal">Single-Origin Causal Held-Out Backtest Accuracy</div>',
        unsafe_allow_html=True,
    )
    if bt_m.available:
        st.markdown(
            _html_block(
                f"""
                <div class="gw-cp-kpi-grid">
                    {metric_card_html(f"MAE ({active_fc.unit})", fmt_num(bt_m.mae, 4), f"{bt_m.matched_observed_count}/{bt_m.horizon_steps} genuine targets")}
                    {metric_card_html(f"RMSE ({active_fc.unit})", fmt_num(bt_m.rmse, 4), f"{bt_m.excluded_missing_count} missing gaps excluded")}
                    {metric_card_html("MASE (Pre-Origin Scaled)", fmt_num(bt_m.mase, 4) if bt_m.mase is not None else "N/A", bt_m.mase_scale_method)}
                    {metric_card_html(f"WIS Raw ({active_fc.unit})", fmt_num(bt_m.wis, 4), "K=3 central intervals (Q10–Q90)")}
                    {metric_card_html("80% PICP (Raw)", f"{bt_m.picp80_pct:.1f}%" if bt_m.picp80_pct is not None else "N/A", "Nominal 80% target (uncalibrated)")}
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        bt_start = str(active_fc.backtest_df["Target_Date"].iloc[0])
        bt_end = str(active_fc.backtest_df["Target_Date"].iloc[-1])
        st.caption(
            f"**Causal Holdout Audit:** Origin `{bt_m.origin_date}` ({bt_m.context_genuine_count:,} genuine pre-origin "
            f"observations across {bt_m.context_steps:,} steps) -> Evaluation window `{bt_start}` to `{bt_end}` · "
            f"**{bt_m.matched_observed_count}** matched genuine targets, **{bt_m.excluded_missing_count}** excluded missing steps. "
            f"Note: Single-origin causal holdout (not rolling-origin evaluation)."
        )
    else:
        st.warning(f"**Held-Out Backtest Metrics: N/A** — {bt_m.note}")

    # Interactive Forecast Timeline Controls
    st.markdown(
        '<div class="section-heading reveal">Interactive Forecast & Uncertainty Visualization</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        l1, l2, l3, l4 = st.columns([1.0, 1.15, 1.05, 1.1])
        with l1:
            show_hist = st.checkbox("Historical Observations", value=True, key="fc_show_history")
        with l2:
            show_bt = st.checkbox(
                "Held-Out Backtest (Actual vs Q50)",
                value=bt_m.available and not active_fc.backtest_df.empty,
                disabled=active_fc.backtest_df.empty,
                key="fc_show_backtest",
            )
        with l3:
            show_fut = st.checkbox("Future Predictions (Q50 & Q10–Q90)", value=True, key="fc_show_future")
        with l4:
            zoom_recent = st.checkbox("Focus Recent History + Forecasts", value=False, key="fc_focus_recent")

    if not (show_hist or show_bt or show_fut):
        st.info("Enable at least one chart layer above to display the timeline.")
    else:
        fc_fig = plot_custom_forecast_timeline(
            aligned_df=val_result.aligned_df,
            forecast_result=active_fc,
            show_history=show_hist,
            show_backtest=show_bt,
            show_future=show_fut,
            recent_context_only=zoom_recent,
        )
        st.plotly_chart(fc_fig, width="stretch")
        render_chart_caption(
            f"Origin `{active_fc.future_origin_date}` uses {active_fc.future_context_genuine:,} genuine `{active_fc.frequency}` "
            f"observations ({active_fc.future_context_nans:,} internal NaN gaps preserved visibly as line breaks). "
            "Future trajectory shows Chronos-2 Q50 point forecast with native uncalibrated Q10–Q90 / Q20–Q80 intervals — "
            "future values are model predictions, not actual measurements."
        )

    # Detailed Forecast Tables & Backtest Inspection
    f_start = str(active_fc.future_df["Forecast_Date"].iloc[0])
    f_end = str(active_fc.future_df["Forecast_Date"].iloc[-1])
    tab_fut, tab_bt, tab_runtime = st.tabs(
        [
            f"Future Forecast Table ({len(active_fc.future_df)} steps · {f_start} to {f_end})",
            f"Held-Out Backtest Detail ({bt_m.matched_observed_count}/{bt_m.horizon_steps} genuine)",
            "Runtime & Provenance Telemetry",
        ]
    )

    with tab_fut:
        fut_disp = active_fc.future_df[
            ["Step", "Forecast_Date", "Prediction_Q50", "Q10", "Q20", "Q80", "Q90", "IW_80", "Unit", "Frequency", "Model"]
        ].copy()
        st.dataframe(
            fut_disp.style.format(
                {
                    "Prediction_Q50": "{:.4f}",
                    "Q10": "{:.4f}",
                    "Q20": "{:.4f}",
                    "Q80": "{:.4f}",
                    "Q90": "{:.4f}",
                    "IW_80": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"All values above are **predicted future forecasts** (`{active_fc.convention}` in `{active_fc.unit}`) "
            f"originating from `{active_fc.future_origin_date}` under native uncalibrated Chronos-2 quantiles."
        )

    with tab_bt:
        if active_fc.backtest_df.empty:
            st.info(f"Held-out backtest table unavailable: {bt_m.note}")
        else:
            res_fig = plot_custom_backtest_residuals(active_fc.backtest_df, unit=active_fc.unit)
            st.plotly_chart(res_fig, width="stretch")
            bt_disp = active_fc.backtest_df[
                ["Step", "Target_Date", "Target_Is_Observed", "Actual", "Prediction_Q50", "Error", "Abs_Error", "Q10", "Q90", "Covered_80"]
            ].copy()
            st.dataframe(
                bt_disp.style.format(
                    {
                        "Actual": "{:.4f}",
                        "Prediction_Q50": "{:.4f}",
                        "Error": "{:+.4f}",
                        "Abs_Error": "{:.4f}",
                        "Q10": "{:.4f}",
                        "Q90": "{:.4f}",
                    },
                    na_rep="N/A (Gap)",
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_runtime:
        mem_load = meta.get("memory_after_load_mb") or {}
        mem_inf = meta.get("memory_after_inference_mb") or {}
        rt_rows = [
            {"Field": "Model / Checkpoint", "Value": f"{active_fc.model_name} (`{active_fc.checkpoint}`)"},
            {"Field": "Execution Mode", "Value": str(meta.get("execution_mode", "N/A"))},
            {"Field": "Device / GPU", "Value": f"{meta.get('device', 'N/A')} ({meta.get('gpu_name', 'N/A')})"},
            {"Field": "Package Versions", "Value": f"chronos=={meta.get('chronos_version', '?')} · torch=={meta.get('torch_version', '?')} · transformers=={meta.get('transformers_version', '?')}"},
            {"Field": "Model Load Time", "Value": f"{meta.get('load_seconds', 'N/A')} s"},
            {"Field": "Future Forecast Forward Pass", "Value": f"{meta.get('future_inference_seconds', 'N/A')} s"},
            {"Field": "Held-Out Backtest Forward Pass", "Value": f"{meta.get('backtest_inference_seconds', 'N/A')} s"},
            {"Field": "Total Wall Time", "Value": f"{meta.get('subprocess_wall_seconds') or meta.get('total_wall_seconds', 'N/A')} s"},
            {"Field": "Worker Peak RAM", "Value": f"{mem_inf.get('peak_working_set_mb') or mem_load.get('peak_working_set_mb', 'N/A')} MB"},
        ]
        st.dataframe(pd.DataFrame(rt_rows), width="stretch", hide_index=True)


def _render_stage_f5_exports(parse_result, val_result, active_fc) -> None:
    """Render Stage F5 download controls strictly synchronized with active valid state."""
    st.markdown(
        '<div class="section-heading reveal">Stage F5 · Download Forecast Results & Audit Reports</div>',
        unsafe_allow_html=True,
    )
    report = val_result.report
    filenames = build_export_filenames(
        filename=parse_result.filename,
        frequency=report.confirmed_frequency,
        horizon_steps=int(report.selected_horizon_steps),
    )

    with st.container(border=True):
        st.markdown("**Data Validation Report (Available for PASS, WARNING, and FAIL uploads)**")
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.download_button(
                label=f"Download Validation Report JSON ({filenames['validation_json']})",
                data=build_validation_report_json_bytes(report),
                file_name=filenames["validation_json"],
                mime="application/json",
                key="dl_custom_validation_json",
                use_container_width=True,
            )
        with v_col2:
            st.download_button(
                label=f"Download Validation Report CSV ({filenames['validation_csv']})",
                data=build_validation_report_csv_bytes(report),
                file_name=filenames["validation_csv"],
                mime="text/csv",
                key="dl_custom_validation_csv",
                use_container_width=True,
            )

        st.divider()
        st.markdown("**Forecast CSV & Summary Report (chronos-2 Zero-Shot, Uncalibrated Q10–Q90)**")

        if active_fc is not None and active_fc.ok:
            fc_bytes = build_forecast_csv_bytes(validation_result=val_result, forecast_result=active_fc)
            sum_bytes = build_forecast_summary_json_bytes(
                parse_result=parse_result,
                validation_result=val_result,
                forecast_result=active_fc,
            )
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                st.download_button(
                    label=f"Download Forecast CSV ({filenames['forecast_csv']})",
                    data=fc_bytes,
                    file_name=filenames["forecast_csv"],
                    mime="text/csv",
                    key="dl_custom_forecast_csv",
                    use_container_width=True,
                )
            with f_col2:
                st.download_button(
                    label=f"Download Forecast Summary JSON ({filenames['forecast_summary_json']})",
                    data=sum_bytes,
                    file_name=filenames["forecast_summary_json"],
                    mime="application/json",
                    key="dl_custom_forecast_summary_json",
                    use_container_width=True,
                )
            st.caption(
                f"Exports synchronized to `{parse_result.filename}` (`{active_fc.frequency}`, `+{active_fc.horizon_steps} "
                f"{active_fc.horizon_unit}(s)`, `{active_fc.unit}`). Historical rows exclude synthetic interpolations and "
                "Future rows leave `Actual_Observed` blank (`NaN`)."
            )
        else:
            st.info(
                "Forecast CSV and Forecast Summary JSON downloads unlock only after a valid forecast run completes "
                "for the current upload settings (stale downloads are automatically cleared when inputs change)."
            )

"""Phase 3 (Portfolio Redesign) — Country Overview, Interactive Folium Map, and Genuine Observations."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from components.charts import plot_genuine_observations
from components.maps import build_wells_map
from components.metrics import metric_card_html, render_chart_caption, render_page_header
from config import ALL_WELLS, COUNTRY_METADATA, COUNTRY_ORDER
from utils.data_loader import (
    get_well_overview_table,
    load_aquifer_metadata,
    load_well_metadata,
    load_well_observations,
)


def _html_block(raw: str) -> str:
    """Strip line indentation and blank lines so Markdown never parses HTML blocks as code."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def _fmt_source_meta(val: object, suffix: str = "", decimals: int | None = None) -> str:
    """Format verified source metadata honestly, labelling unavailable values as 'Not Reported in Source'."""
    if val is None or pd.isna(val):
        return "Not Reported in Source"
    txt = str(val).strip()
    lowered = txt.lower()
    if (
        not txt
        or lowered == "nan"
        or lowered.startswith("not reported")
        or lowered in {"not in table_01.tex", "n/a", "none", "unknown"}
    ):
        return "Not Reported in Source"
    if decimals is not None:
        try:
            num_txt = f"{float(txt):.{decimals}f}"
            return f"{num_txt}{suffix}"
        except (TypeError, ValueError):
            pass
    return f"{txt}{suffix}"


def _meta_row_html(label: str, value: str, mono_value: bool = False) -> str:
    val_cls = "gw-meta-val mono" if mono_value else "gw-meta-val"
    return (
        '<div class="gw-meta-row">'
        f'<div class="gw-meta-key">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        "</div>"
    )


def render_country_dashboard() -> None:
    """Render the responsive dark-navy Country & Well Map dashboard using verified observations only."""
    render_page_header(
        badge="Phase 3 · Spatial & Hydrogeological Network",
        title="Country Overview & Monitoring Well Network",
        subtitle=(
            "Explore the five benchmark monitoring wells across four countries using verified "
            "metadata coordinates, transparent source reporting, and genuine hydraulic head observations (observed == True)."
        ),
    )

    well_df = get_well_overview_table()
    wm_df = load_well_metadata()
    am_df = load_aquifer_metadata()

    if "map_selected_well" not in st.session_state or st.session_state["map_selected_well"] not in ALL_WELLS:
        st.session_state["map_selected_well"] = "USA"

    selected_well_initial = st.session_state["map_selected_well"]
    active_country_for_well = str(well_df.loc[well_df["Well"] == selected_well_initial, "Country"].iloc[0])

    # Scoped responsive layout CSS for Country & Well Map across 1920/1366/768/390px viewports
    st.markdown(
        _html_block(
            """
            <style>
            .gw-cwm-country-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.95rem;
                margin-bottom: 1rem;
            }
            .gw-cwm-kpi-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.95rem;
                margin-bottom: 1rem;
            }
            .gw-cwm-info-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 1rem;
                margin-bottom: 1rem;
                align-items: stretch;
            }
            .gw-cwm-country-active {
                border-color: rgba(34, 211, 238, 0.52) !important;
                box-shadow:
                    0 18px 44px rgba(0, 0, 0, 0.34),
                    0 0 22px rgba(34, 211, 238, 0.12) !important;
            }
            .gw-cwm-legend-item {
                display: flex;
                align-items: center;
                gap: 0.55rem;
                font-size: 0.84rem;
                color: #cbd5e1;
                line-height: 1.45;
                margin-bottom: 0.42rem;
            }
            .gw-cwm-dot {
                width: 11px;
                height: 11px;
                border-radius: 999px;
                flex-shrink: 0;
                display: inline-block;
            }
            .gw-cwm-ring {
                width: 13px;
                height: 13px;
                border-radius: 999px;
                border: 2.5px solid #f87171;
                background: rgba(34, 211, 238, 0.25);
                flex-shrink: 0;
                display: inline-block;
            }
            .gw-cwm-quick-strip {
                background: rgba(7, 16, 31, 0.72);
                border: 1px solid rgba(96, 165, 250, 0.2);
                border-radius: 10px;
                padding: 0.68rem 0.85rem;
                margin-top: 0.7rem;
                font-size: 0.81rem;
                color: #cbd5e1;
                line-height: 1.5;
            }
            .gw-meta-panel {
                border-radius: 16px;
                padding: 1.2rem 1.35rem;
                height: 100%;
                display: flex;
                flex-direction: column;
            }
            .gw-meta-title {
                font-size: 1rem;
                font-weight: 700;
                color: #ffffff;
                margin-bottom: 0.18rem;
            }
            .gw-meta-sub {
                font-size: 0.79rem;
                color: #94a3b8;
                margin-bottom: 0.8rem;
            }
            .gw-meta-list {
                display: flex;
                flex-direction: column;
                gap: 0.48rem;
            }
            .gw-meta-row {
                display: grid;
                grid-template-columns: minmax(125px, 0.44fr) minmax(0, 0.56fr);
                gap: 0.75rem;
                padding: 0.42rem 0;
                border-bottom: 1px solid rgba(96, 165, 250, 0.12);
                align-items: start;
            }
            .gw-meta-row:last-child {
                border-bottom: none;
                padding-bottom: 0;
            }
            .gw-meta-key {
                font-size: 0.8rem;
                font-weight: 600;
                color: #93c5fd;
                line-height: 1.42;
            }
            .gw-meta-val {
                font-size: 0.83rem;
                color: #e2e8f0;
                line-height: 1.45;
                word-break: break-word;
            }
            .gw-cwm-country-grid .country-header {
                gap: 0.45rem;
                flex-wrap: wrap;
            }
            .gw-cwm-country-grid .well-count-pill {
                white-space: nowrap;
                flex-shrink: 0;
            }
            @media (max-width: 1120px) {
                .gw-cwm-country-grid,
                .gw-cwm-kpi-grid {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
                .gw-cwm-info-grid {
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
            @media (max-width: 640px) {
                .gw-cwm-country-grid,
                .gw-cwm-kpi-grid,
                .gw-meta-row {
                    grid-template-columns: 1fr;
                    gap: 0.2rem;
                }
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )

    # 1. Four Country Summary Cards (CSS Grid for consistent heights & tablet/mobile wrapping)
    country_cards_html = []
    for country in COUNTRY_ORDER:
        meta = COUNTRY_METADATA[country]
        sub = well_df[well_df["Country"] == country]
        wells_txt = ", ".join(sub["Well"].tolist())
        freqs_txt = ", ".join(sorted(sub["Sampling_Type"].unique().tolist()))
        total_obs_country = int(sub["Genuine_Observed_Count"].sum())
        active_cls = "country-card reveal gw-cwm-country-active" if country == active_country_for_well else "country-card reveal"
        country_cards_html.append(
            _html_block(
                f"""
                <div class="{active_cls}" style="padding:1rem 1.1rem;display:flex;flex-direction:column;justify-content:space-between;">
                    <div>
                        <div class="country-header">
                            <div class="country-name" style="font-size:1.03rem;">{html.escape(str(meta['flag']))} {html.escape(country)}</div>
                            <span class="well-count-pill">{len(sub)} {'Well' if len(sub) == 1 else 'Wells'}</span>
                        </div>
                        <div class="country-sub" style="margin-bottom:0.55rem;">{html.escape(str(meta['coverage_note']))}</div>
                    </div>
                    <div class="well-meta">
                        <strong>Well(s):</strong> <span class="mono">{html.escape(wells_txt)}</span><br/>
                        <strong>Sampling:</strong> {html.escape(freqs_txt)}<br/>
                        <strong>Region:</strong> {html.escape(str(meta['region_summary']))}<br/>
                        <strong>Genuine Obs:</strong> <span class="mono">{total_obs_country:,}</span>
                    </div>
                </div>
                """
            )
        )
    st.markdown(f'<div class="gw-cwm-country-grid">{"".join(country_cards_html)}</div>', unsafe_allow_html=True)

    # 2. Interactive Monitoring Well Map & Synchronized Selector Panel
    st.markdown('<div class="section-heading">Interactive Monitoring Well Map & Selector</div>', unsafe_allow_html=True)
    ctrl_left, ctrl_right = st.columns([1.15, 2.25], gap="medium")

    with ctrl_left:
        with st.container(border=True):
            st.markdown('<div class="gw-meta-title" style="margin-bottom:0.5rem;">Site Selection Controls</div>', unsafe_allow_html=True)
            country_filter = st.selectbox(
                "Filter map focus by country",
                options=["All Countries"] + list(COUNTRY_ORDER),
                index=0,
                key="country_map_filter",
                help="Zoom the interactive map to a country or show all four countries.",
            )
            candidate_wells = (
                list(ALL_WELLS)
                if country_filter == "All Countries"
                else list(COUNTRY_METADATA[country_filter]["wells"])
            )
            if st.session_state["map_selected_well"] not in candidate_wells:
                st.session_state["map_selected_well"] = candidate_wells[0]

            selected_well = st.selectbox(
                "Select monitoring well (or click a marker)",
                options=candidate_wells,
                index=candidate_wells.index(st.session_state["map_selected_well"]),
                key="well_select_box",
                help="Sweden has two weekly wells (Sweden_1, Sweden_2); the other three countries have one daily well each.",
            )
            st.session_state["map_selected_well"] = selected_well

            active_preview = well_df[well_df["Well"] == selected_well].iloc[0]

            st.markdown(
                _html_block(
                    f"""
                    <div class="section-line" style="margin:0.85rem 0 0.75rem 0;"></div>
                    <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#93c5fd;margin-bottom:0.45rem;">
                        Map Marker Legend
                    </div>
                    <div class="gw-cwm-legend-item">
                        <span class="gw-cwm-dot" style="background:#22d3ee;"></span>
                        <span><strong>Daily well:</strong> <span class="mono">Netherlands, Germany, USA</span></span>
                    </div>
                    <div class="gw-cwm-legend-item">
                        <span class="gw-cwm-dot" style="background:#60a5fa;"></span>
                        <span><strong>Weekly well:</strong> <span class="mono">Sweden_1, Sweden_2</span></span>
                    </div>
                    <div class="gw-cwm-legend-item" style="margin-bottom:0;">
                        <span class="gw-cwm-ring"></span>
                        <span><strong>Red halo:</strong> Active selected well</span>
                    </div>
                    <div class="gw-cwm-quick-strip">
                        <div style="font-weight:600;color:#ffffff;margin-bottom:0.2rem;">
                            Active Site: {html.escape(selected_well)} ({html.escape(str(active_preview['Country']))})
                        </div>
                        <div>Coordinates: <span class="mono">{active_preview['Latitude']:.5f}, {active_preview['Longitude']:.5f}</span></div>
                        <div>Cadence: {html.escape(str(active_preview['Sampling_Type']))} · <span class="mono">{int(active_preview['Genuine_Observed_Count']):,}</span> genuine obs</div>
                        <div style="margin-top:0.35rem;font-size:0.75rem;color:#94a3b8;">
                            Point-level research boreholes only; markers do not represent national groundwater averages.
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    with ctrl_right:
        with st.container(border=True):
            fmap = build_wells_map(
                well_df,
                selected_country=country_filter,
                selected_well=selected_well,
            )
            map_state = st_folium(
                fmap,
                key="gw_well_map",
                height=445,
                width=None,
                returned_objects=["last_object_clicked_tooltip"],
                use_container_width=True,
            )
            clicked = (map_state or {}).get("last_object_clicked_tooltip")
            if clicked in ALL_WELLS and clicked != st.session_state["map_selected_well"]:
                st.session_state["map_selected_well"] = clicked
                st.rerun()

    # 3. Selected Well Profile KPI Strip & Standardized Hydrogeology / Audit Panels
    w_ov = well_df[well_df["Well"] == selected_well].iloc[0]
    w_m = wm_df[wm_df["Well"] == selected_well].iloc[0]
    w_a = am_df[am_df["Well"] == selected_well].iloc[0]

    st.markdown(f'<div class="section-heading">Selected Well Profile — {html.escape(selected_well)}</div>', unsafe_allow_html=True)

    st.markdown(
        _html_block(
            f"""
            <div class="gw-cwm-kpi-grid">
                {metric_card_html("Well ID / Country", f"{selected_well}", f"{w_ov['Country']} · {_fmt_source_meta(w_a['Location_Region'])}")}
                {metric_card_html("Coordinates (WGS84)", f"{w_ov['Latitude']:.5f}, {w_ov['Longitude']:.5f}", "Verified metadata borehole location")}
                {metric_card_html("Sampling Frequency", str(w_ov["Sampling_Type"]), f"{int(w_ov['Genuine_Observed_Count']):,} genuine measured points")}
                {metric_card_html("Test Evaluation Scope", f"{int(w_ov['Test_Origins'])} Origins", f"{int(w_ov['Test_Matched_Targets'])} matched observed targets")}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    hydro_rows = "".join(
        [
            _meta_row_html("Aquifer Confinement", _fmt_source_meta(w_a["Aquifer_Confinement"])),
            _meta_row_html("Geological Formation", _fmt_source_meta(w_a["Geological_Formation"])),
            _meta_row_html("Overburden / Land Cover", _fmt_source_meta(w_a["Overburden_or_Cover"])),
            _meta_row_html("Surface Elevation", _fmt_source_meta(w_a["Surface_Elevation_masl"], " masl", decimals=2), mono_value=True),
            _meta_row_html("Borehole / Screen", f"Depth: {_fmt_source_meta(w_a['Borehole_Depth_m'], ' m', decimals=1)} · Screen: {_fmt_source_meta(w_a['Screen_Depth_Desc'])}"),
            _meta_row_html("Avg Depth to Water", _fmt_source_meta(w_a["Depth_to_Groundwater_Avg_m"], " m", decimals=2), mono_value=True),
            _meta_row_html(
                "Hydraulic Properties (K / T / S)",
                "K: "
                + _fmt_source_meta(w_a["Hydraulic_Conductivity"])
                + " · T: "
                + _fmt_source_meta(w_a["Transmissivity"])
                + " · S: "
                + _fmt_source_meta(w_a["Storativity_Specific_Yield"]),
            ),
            _meta_row_html("Head Data Provider", f"{_fmt_source_meta(w_a['Head_Data_Provider'])} ({_fmt_source_meta(w_m['Unit'])})"),
            _meta_row_html("Input Covariates", _fmt_source_meta(w_a["Input_Covariates_Source"])),
            _meta_row_html("Climate Classification", _fmt_source_meta(w_a["Climate_Koppen"])),
        ]
    )

    if str(w_ov["Sampling_Type"]) == "Weekly":
        matching_rule_txt = "Weekly genuine observations matched within ±3 calendar days of target date"
    else:
        matching_rule_txt = "Exact calendar-date observed match (offset = 0 days)"

    audit_rows = "".join(
        [
            _meta_row_html("Sampling Cadence", f"{w_ov['Sampling_Type']} (Metadata: {_fmt_source_meta(w_a['Sampling_Frequency'])})"),
            _meta_row_html("Full Genuine Span", f"{w_ov['Full_Start']} to {w_ov['Full_End']} ({int(w_ov['Genuine_Observed_Count']):,} obs)", mono_value=True),
            _meta_row_html("Daily-Grid File Rows", f"{int(w_ov['Daily_Grid_Rows']):,} calendar rows (full_processed)", mono_value=True),
            _meta_row_html("Calibration Period (Raw)", f"{w_m['Cal_Start']} to {w_m['Cal_End']} ({int(w_m['Cal_Rows']):,} genuine obs)", mono_value=True),
            _meta_row_html("Test Period (Raw)", f"{w_m['First_Test_Date']} to {w_m['Last_Test_Date']} ({int(w_m['Test_Rows_Raw']):,} genuine obs)", mono_value=True),
            _meta_row_html("Cal-to-Test Boundary Gap", f"{int(w_m['Cal_End_to_First_Test_Days'])} calendar days", mono_value=True),
            _meta_row_html("Max Gap / Irregularities (Test)", f"{w_m['Test_Max_Gap_Days']} d max gap · {int(w_m['Test_Irregular_Intervals'])} irregular steps", mono_value=True),
            _meta_row_html("Target Matching Rule", matching_rule_txt),
            _meta_row_html("Source Metadata Origin", _fmt_source_meta(w_a["Metadata_Source"]), mono_value=True),
            _meta_row_html("Subsurface Geometry Notice", "Measured stratigraphy / cross-section geometry: Not Reported in Source"),
        ]
    )

    st.markdown(
        _html_block(
            f"""
            <div class="gw-cwm-info-grid">
                <div class="glass-panel gw-meta-panel reveal">
                    <div class="gw-meta-title">Hydrogeological & Aquifer Metadata</div>
                    <div class="gw-meta-sub">Verified source descriptors only · missing fields labelled "Not Reported in Source"</div>
                    <div class="gw-meta-list">{hydro_rows}</div>
                </div>
                <div class="glass-panel gw-meta-panel reveal">
                    <div class="gw-meta-title">Temporal Partition & Sampling Audit</div>
                    <div class="gw-meta-sub">Leak-free split boundaries, genuine observation counts, and matching tolerance</div>
                    <div class="gw-meta-list">{audit_rows}</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 4. Preserved Sampling & Missing-Data Explanations
    if str(w_ov["Sampling_Type"]) == "Weekly":
        st.info(
            f"**Weekly Sampling & Target-Matching Notice (`{selected_well}`):** Placed on a `7,302`-day daily calendar grid "
            "for modeling consistency, but **only the `1,044` genuine weekly observations (`observed == True`)** are plotted below; "
            "the `6,258` interpolated calendar-grid values are excluded so interpolated values are never shown as actual measurements. "
            "During rolling-origin Test evaluation, horizons are matched to genuine weekly observations using the verified `±3`-day matching tolerance."
        )
    elif selected_well == "Netherlands":
        st.warning(
            "**Boundary Data Gap (`Netherlands`):** Contains an unbridged **379-day calendar-date gap** "
            "(`378` consecutive missing daily-grid days) between calibration end (`2015-09-10`) and first post-calibration "
            "observation (`2016-09-23`)."
        )

    # 5. Historical Genuine Groundwater Level Time Series
    st.markdown(
        f'<div class="section-heading">Historical Genuine Groundwater Observations — {html.escape(selected_well)}</div>',
        unsafe_allow_html=True,
    )
    obs_df = load_well_observations(selected_well, observed_only=False)
    fig_hist = plot_genuine_observations(
        obs_df=obs_df,
        well=selected_well,
        sampling_type=str(w_ov["Sampling_Type"]),
        cal_end=str(w_m["Cal_End"]),
        first_test_date=str(w_m["First_Test_Date"]),
    )
    st.plotly_chart(fig_hist, width="stretch")
    render_chart_caption(
        f"Figure note: Genuine measured hydraulic head (m) for {selected_well} ({w_ov['Sampling_Type']} frequency, observed == True). "
        f"Blue shows calibration observations (through {w_m['Cal_End']}, dashed gray line) and cyan shows post-calibration / Test observations "
        f"(first Test observation {w_m['First_Test_Date']}, dotted red line). Missing periods remain disconnected rather than interpolated."
    )


if __name__ == "__main__":
    render_country_dashboard()

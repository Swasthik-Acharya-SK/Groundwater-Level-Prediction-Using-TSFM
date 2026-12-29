"""Phase 3 (Polished Phase 7) — Country Overview, Interactive Folium Map, and Genuine Observations."""

from __future__ import annotations

import html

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


def render_country_dashboard() -> None:
    render_page_header(
        badge="Phase 3 · Spatial & Hydrogeological Network",
        title="Country Overview & Monitoring Well Network",
        subtitle=(
            "Explore the five benchmark monitoring wells across four countries using verified "
            "metadata coordinates and genuine measured observations (observed == True)."
        ),
    )

    well_df = get_well_overview_table()
    wm_df = load_well_metadata()
    am_df = load_aquifer_metadata()

    if "map_selected_well" not in st.session_state or st.session_state["map_selected_well"] not in ALL_WELLS:
        st.session_state["map_selected_well"] = "USA"

    # 4 Country Summary Sections / Cards
    c_cols = st.columns(4)
    for col, country in zip(c_cols, COUNTRY_ORDER):
        meta = COUNTRY_METADATA[country]
        sub = well_df[well_df["Country"] == country]
        wells_txt = ", ".join(sub["Well"].tolist())
        freqs_txt = ", ".join(sorted(sub["Sampling_Type"].unique().tolist()))
        with col:
            st.markdown(
                f"""
                <div class="country-card" style="padding:0.9rem 1rem;">
                    <div class="country-header">
                        <div class="country-name" style="font-size:1.02rem;">{html.escape(str(meta['flag']))} {html.escape(country)}</div>
                        <span class="well-count-pill">{len(sub)} {'Well' if len(sub) == 1 else 'Wells'}</span>
                    </div>
                    <div class="well-meta">
                        <strong>Well(s):</strong> {html.escape(wells_txt)}<br/>
                        <strong>Sampling:</strong> {html.escape(freqs_txt)}<br/>
                        <strong>Region:</strong> {html.escape(str(meta['region_summary']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-heading">Interactive Monitoring Well Map & Selector</div>', unsafe_allow_html=True)
    ctrl_left, ctrl_right = st.columns([1.15, 2.25])

    with ctrl_left:
        with st.container(border=True):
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

            st.divider()
            st.markdown("**Map Marker Legend**")
            st.markdown(
                "- **Teal circle:** Daily well (`Netherlands`, `Germany`, `USA`)\n"
                "- **Blue circle:** Weekly well (`Sweden_1`, `Sweden_2`)\n"
                "- **Red ring:** Selected active well"
            )
            st.caption("Notice: These 5 markers represent individual research boreholes, not nationwide groundwater grids.")

    with ctrl_right:
        fmap = build_wells_map(
            well_df,
            selected_country=country_filter,
            selected_well=selected_well,
        )
        map_state = st_folium(
            fmap,
            key="gw_well_map",
            height=410,
            width=None,
            returned_objects=["last_object_clicked_tooltip"],
            use_container_width=True,
        )
        clicked = (map_state or {}).get("last_object_clicked_tooltip")
        if clicked in ALL_WELLS and clicked != st.session_state["map_selected_well"]:
            st.session_state["map_selected_well"] = clicked
            st.rerun()

    # Selected Well Details Panel
    w_ov = well_df[well_df["Well"] == selected_well].iloc[0]
    w_m = wm_df[wm_df["Well"] == selected_well].iloc[0]
    w_a = am_df[am_df["Well"] == selected_well].iloc[0]

    st.markdown(f'<div class="section-heading">Selected Well Profile — {html.escape(selected_well)}</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            metric_card_html("Well ID / Country", f"{selected_well}", f"{w_ov['Country']} · {w_a['Location_Region']}"),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            metric_card_html("Coordinates (WGS84)", f"{w_ov['Latitude']:.5f}, {w_ov['Longitude']:.5f}", "Verified metadata location"),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            metric_card_html("Sampling Frequency", str(w_ov["Sampling_Type"]), f"{int(w_ov['Genuine_Observed_Count']):,} genuine measured points"),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            metric_card_html("Test Evaluation Scope", f"{int(w_ov['Test_Origins'])} Origins", f"{int(w_ov['Test_Matched_Targets'])} matched observed targets"),
            unsafe_allow_html=True,
        )

    info_left, info_right = st.columns(2)
    with info_left:
        with st.container(border=True):
            st.markdown(
                f"""
                **Hydrogeological & Aquifer Metadata**
                - **Aquifer Confinement:** {w_a['Aquifer_Confinement']}
                - **Geological Formation:** {w_a['Geological_Formation']}
                - **Overburden / Land Cover:** {w_a['Overburden_or_Cover']}
                - **Head Data Provider:** {w_a['Head_Data_Provider']} (`{w_m['Unit']}`)
                - **Input Covariates:** {w_a['Input_Covariates_Source']}
                """
            )
    with info_right:
        with st.container(border=True):
            st.markdown(
                f"""
                **Temporal Partition & Sampling Audit**
                - **Calibration Period (Raw):** `{w_m['Cal_Start']}` to `{w_m['Cal_End']}` (`{int(w_m['Cal_Rows']):,}` genuine obs)
                - **Test Period (Raw):** `{w_m['First_Test_Date']}` to `{w_m['Last_Test_Date']}` (`{int(w_m['Test_Rows_Raw']):,}` genuine obs)
                - **Calibration-to-Test Gap:** `{int(w_m['Cal_End_to_First_Test_Days'])}` calendar days
                - **Daily-Grid Rows (`full_processed`):** `{int(w_ov['Daily_Grid_Rows']):,}` rows
                """
            )

    if str(w_ov["Sampling_Type"]) == "Weekly":
        st.info(
            f"**Weekly Sampling Notice (`{selected_well}`):** Placed on a `7,302`-day daily calendar for modeling consistency, "
            "but **only the `1,044` genuine weekly observations (`observed == True`)** are plotted below; "
            "the `6,258` interpolated calendar-grid values are excluded so interpolated values are never shown as actual measurements."
        )
    elif selected_well == "Netherlands":
        st.warning(
            "**Boundary Data Gap (`Netherlands`):** Contains an unbridged **379-day calendar-date gap** "
            "(`378` consecutive missing daily-grid days) between calibration end (`2015-09-10`) and first post-calibration "
            "observation (`2016-09-23`)."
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
        f"Figure note: Genuine measured hydraulic head (m) for {selected_well} ({w_ov['Sampling_Type']} frequency). "
        f"Blue shows the calibration period (through {w_m['Cal_End']}, dashed gray line) and teal shows post-calibration / Test observations "
        f"(first Test observation {w_m['First_Test_Date']}, dotted red line). Missing gaps remain disconnected rather than interpolated."
    )


if __name__ == "__main__":
    render_country_dashboard()

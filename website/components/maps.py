"""Interactive Folium monitoring-well map component using verified metadata coordinates."""

from __future__ import annotations

import html
from typing import Optional

import folium
import pandas as pd


def build_wells_map(
    well_df: pd.DataFrame,
    selected_country: Optional[str] = None,
    selected_well: Optional[str] = None,
) -> folium.Map:
    """
    Create an interactive dark-themed Folium map plotting only the verified benchmark wells.
    Never invents extra coordinates or national grids.
    """
    focus_df = well_df
    if selected_well and selected_well in set(well_df["Well"]):
        focus_df = well_df[well_df["Well"] == selected_well]
        zoom_start = 6
    elif selected_country and selected_country != "All Countries":
        focus_df = well_df[well_df["Country"] == selected_country]
        zoom_start = 5
    else:
        zoom_start = 3

    center_lat = float(focus_df["Latitude"].mean())
    center_lon = float(focus_df["Longitude"].mean())

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
        width="100%",
        height="100%",
    )
    m.get_root().header.add_child(
        folium.Element(
            "<style>"
            ".leaflet-container { background: #07101f !important; }"
            ".leaflet-tile-pane { filter: invert(92%) hue-rotate(180deg) brightness(92%) contrast(92%) saturate(75%); }"
            "</style>"
        )
    )

    for _, row in well_df.iterrows():
        well_id = str(row["Well"])
        country = str(row["Country"])
        freq = str(row["Sampling_Type"])
        lat = float(row["Latitude"])
        lon = float(row["Longitude"])
        is_selected = well_id == selected_well

        color = "#22d3ee" if freq == "Daily" else "#60a5fa"
        if is_selected:
            radius = 12
            fill_opacity = 0.96
            border_color = "#f87171"
            weight = 3
        else:
            radius = 8
            fill_opacity = 0.85
            border_color = color
            weight = 2

        popup_html = (
            "<div style='font-family:Inter,sans-serif;font-size:12px;min-width:225px;"
            "background:#0b1628;color:#e2e8f0;padding:8px 10px;border-radius:8px;'>"
            f"<strong style='color:#ffffff;font-size:13px;'>{html.escape(well_id)}</strong> ({html.escape(country)})<br/>"
            f"<b>Frequency:</b> {html.escape(freq)}<br/>"
            f"<b>Coords:</b> {lat:.5f}, {lon:.5f}<br/>"
            f"<b>Aquifer:</b> {html.escape(str(row['Aquifer_Confinement']))} — "
            f"{html.escape(str(row['Geological_Formation']))}<br/>"
            f"<b>Genuine Obs:</b> {int(row['Genuine_Observed_Count']):,} points"
            "</div>"
        )

        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            color=border_color,
            weight=weight,
            fill=True,
            fill_color=color,
            fill_opacity=fill_opacity,
            tooltip=well_id,
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(m)

    if len(focus_df) > 1:
        bounds = [
            [float(focus_df["Latitude"].min()), float(focus_df["Longitude"].min())],
            [float(focus_df["Latitude"].max()), float(focus_df["Longitude"].max())],
        ]
        m.fit_bounds(bounds, padding=(35, 35))

    return m

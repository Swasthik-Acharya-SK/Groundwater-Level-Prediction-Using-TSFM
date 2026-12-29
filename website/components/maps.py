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
    Create an interactive Folium map plotting only the verified benchmark wells.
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

    for _, row in well_df.iterrows():
        well_id = str(row["Well"])
        country = str(row["Country"])
        freq = str(row["Sampling_Type"])
        lat = float(row["Latitude"])
        lon = float(row["Longitude"])
        is_selected = well_id == selected_well

        color = "#0f766e" if freq == "Daily" else "#1d4ed8"
        if is_selected:
            radius = 12
            fill_opacity = 0.95
            border_color = "#dc2626"
            weight = 3
        else:
            radius = 8
            fill_opacity = 0.80
            border_color = color
            weight = 2

        popup_html = (
            f"<div style='font-family:sans-serif;font-size:12px;min-width:220px;'>"
            f"<strong>{html.escape(well_id)}</strong> ({html.escape(country)})<br/>"
            f"<b>Frequency:</b> {html.escape(freq)}<br/>"
            f"<b>Coords:</b> {lat:.5f}, {lon:.5f}<br/>"
            f"<b>Aquifer:</b> {html.escape(str(row['Aquifer_Confinement']))} — "
            f"{html.escape(str(row['Geological_Formation']))}<br/>"
            f"<b>Genuine Obs:</b> {int(row['Genuine_Observed_Count']):,} points"
            f"</div>"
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
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(m)

    if len(focus_df) > 1:
        bounds = [
            [float(focus_df["Latitude"].min()), float(focus_df["Longitude"].min())],
            [float(focus_df["Latitude"].max()), float(focus_df["Longitude"].max())],
        ]
        m.fit_bounds(bounds, padding=(35, 35))

    return m

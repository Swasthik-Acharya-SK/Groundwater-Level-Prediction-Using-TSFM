"""Shared CSS design tokens, typography, responsive layout, and card styles."""

from __future__ import annotations

import streamlit as st


def inject_dashboard_css() -> None:
    """Apply consistent scientific research dashboard styling across all 5 pages."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg: #f8fafc;
            --bg-subtle: #f1f5f9;
            --card: #ffffff;
            --border: #e2e8f0;
            --border-strong: #cbd5e1;
            --text: #0f172a;
            --text-muted: #475569;
            --accent: #1d4ed8;
            --accent-soft: #eff6ff;
            --teal: #0f766e;
            --teal-soft: #f0fdfa;
            --green: #166534;
            --green-soft: #dcfce7;
            --amber: #92400e;
            --amber-soft: #fffbeb;
            --amber-border: #fde68a;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], section[data-testid="stMain"], .main {
            background-color: var(--bg);
            color: var(--text);
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        [data-testid="stAppViewContainer"] {
            overflow-x: hidden !important;
        }

        section[data-testid="stMain"] {
            flex: 1 1 0% !important;
            min-width: 0 !important;
            max-width: 100% !important;
            overflow-x: hidden !important;
        }

        [data-testid="stMainBlockContainer"], .block-container {
            width: 100% !important;
            max-width: 1380px !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
            padding: 1.5rem 2rem 3rem 2rem !important;
            overflow-x: hidden !important;
        }

        [data-testid="stHorizontalBlock"],
        [data-testid="column"],
        [data-testid="stElementContainer"],
        [data-testid="stPlotlyChart"],
        iframe[title="streamlit_folium.st_folium"],
        iframe {
            max-width: 100% !important;
            min-width: 0 !important;
        }

        /* Compact, fixed-width desktop sidebar & responsive mobile fallback */
        @media (min-width: 769px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 268px !important;
                min-width: 252px !important;
                max-width: 280px !important;
                flex: 0 0 268px !important;
            }
            section[data-testid="stSidebar"][aria-expanded="false"] {
                width: 0 !important;
                min-width: 0 !important;
                max-width: 0 !important;
            }
            [data-testid="stSidebarResizeHandle"] {
                display: none !important;
            }
        }

        @media (min-width: 769px) and (max-width: 1100px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 236px !important;
                min-width: 224px !important;
                max-width: 248px !important;
                flex: 0 0 236px !important;
            }
        }

        @media (max-width: 900px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding: 1rem 1rem 2rem 1rem !important;
            }
            .hero-title {
                font-size: 1.25rem !important;
            }
            .page-header-title {
                font-size: 1.2rem !important;
            }
        }

        /* Sidebar branding & high-contrast navigation */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            background-color: #ffffff !important;
            color: var(--text) !important;
        }

        section[data-testid="stSidebar"] {
            border-right: 1px solid var(--border) !important;
        }

        section[data-testid="stSidebar"] button,
        [data-testid="stSidebarCollapseButton"] {
            color: #1e293b !important;
        }

        [data-testid="stSidebarNavSeparator"] {
            border-color: var(--border) !important;
        }

        [data-testid="stSidebarNav"] {
            padding-top: 0.4rem !important;
            padding-bottom: 0.4rem !important;
        }

        [data-testid="stSidebarNavLink"] {
            border-radius: 8px !important;
            margin: 0.12rem 0.5rem !important;
            padding: 0.42rem 0.65rem !important;
            color: #1e293b !important;
            background-color: transparent !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }

        [data-testid="stSidebarNavLink"] span,
        [data-testid="stSidebarNavLink"] p,
        [data-testid="stSidebarNavLink"] div {
            color: #1e293b !important;
            font-weight: 500 !important;
            font-size: 0.9rem !important;
        }

        [data-testid="stSidebarNavLink"]:hover {
            background-color: #f1f5f9 !important;
        }

        [data-testid="stSidebarNavLink"]:hover span {
            color: #0f172a !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"],
        [data-testid="stSidebarNavLink"][aria-selected="true"] {
            background-color: #eff6ff !important;
            border-left: 3px solid #1d4ed8 !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] span,
        [data-testid="stSidebarNavLink"][aria-selected="true"] span {
            color: #1d4ed8 !important;
            font-weight: 700 !important;
        }

        [data-testid="stSidebarUserContent"] p,
        [data-testid="stSidebarUserContent"] li,
        [data-testid="stSidebarUserContent"] span {
            color: var(--text) !important;
        }

        .sidebar-brand-card,
        .sidebar-brand-card * {
            color: #ffffff !important;
        }

        .sidebar-brand-card {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            border-radius: 10px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
        }

        .sidebar-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin-bottom: 0.25rem;
            color: #ffffff !important;
        }

        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #e2e8f0 !important;
            line-height: 1.38;
        }

        .sidebar-status-pill {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            margin: 0.25rem 0 0.5rem 0;
        }

        .sidebar-proto-box {
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.7rem 0.85rem;
            font-size: 0.8rem;
            color: var(--text-muted);
            line-height: 1.5;
        }

        /* Unified page header & hero banners */
        .hero-card, .page-header-card {
            background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
            border: 1px solid var(--border);
            border-left: 5px solid var(--accent);
            border-radius: 12px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }

        .page-header-card {
            padding: 1.05rem 1.4rem;
            border-left-color: var(--teal);
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #bfdbfe;
            border-radius: 999px;
            padding: 0.22rem 0.72rem;
            margin-bottom: 0.55rem;
            letter-spacing: 0.02em;
        }

        .hero-title {
            font-size: 1.52rem;
            font-weight: 700;
            line-height: 1.28;
            color: var(--text);
            margin: 0 0 0.55rem 0;
        }

        .page-header-title {
            font-size: 1.38rem;
            font-weight: 700;
            line-height: 1.25;
            color: var(--text);
            margin: 0 0 0.35rem 0;
        }

        .hero-desc, .page-header-desc {
            font-size: 0.94rem;
            line-height: 1.56;
            color: var(--text-muted);
            margin: 0;
        }

        /* KPI, Objective, Country, and Model Cards */
        .kpi-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            transition: border-color 0.15s ease;
        }

        .kpi-card:hover {
            border-color: var(--border-strong);
        }

        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.32rem;
        }

        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.32rem;
            font-weight: 600;
            color: var(--text);
            line-height: 1.22;
        }

        .kpi-sub {
            font-size: 0.79rem;
            color: var(--text-muted);
            margin-top: 0.32rem;
            line-height: 1.35;
        }

        .objective-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-top: 3px solid var(--teal);
            border-radius: 10px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        .objective-id {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--teal);
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        .objective-title {
            font-size: 1rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.45rem;
        }

        .objective-text {
            font-size: 0.875rem;
            line-height: 1.5;
            color: var(--text-muted);
        }

        .highlight-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 4px solid var(--accent);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        .country-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }

        .country-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.35rem;
        }

        .country-name {
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--text);
        }

        .well-count-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            background: var(--teal-soft);
            color: var(--teal);
            border: 1px solid #99f6e4;
            border-radius: 999px;
            padding: 0.2rem 0.62rem;
        }

        .country-sub {
            font-size: 0.83rem;
            color: var(--text-muted);
            margin-bottom: 0.75rem;
        }

        .well-block {
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-top: 0.55rem;
        }

        .well-title {
            font-weight: 700;
            font-size: 0.91rem;
            color: var(--text);
            margin-bottom: 0.25rem;
        }

        .well-meta {
            font-size: 0.815rem;
            line-height: 1.48;
            color: var(--text-muted);
        }

        .mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.79rem;
        }

        .section-heading {
            font-size: 1.14rem;
            font-weight: 700;
            color: var(--text);
            margin: 1.35rem 0 0.7rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid var(--border);
        }

        .chart-caption-box {
            background: #ffffff;
            border: 1px solid var(--border);
            border-left: 3px solid var(--border-strong);
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            font-size: 0.835rem;
            line-height: 1.48;
            color: var(--text-muted);
            margin-top: -0.25rem;
            margin-bottom: 0.9rem;
        }

        /* Clean pill tabs */
        [data-baseweb="tab-list"] {
            gap: 4px;
            background: var(--bg-subtle);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 3px;
        }

        button[data-baseweb="tab"] {
            border-radius: 7px !important;
            padding: 0.48rem 0.9rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: var(--text-muted) !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: var(--card) !important;
            color: var(--text) !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }

        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

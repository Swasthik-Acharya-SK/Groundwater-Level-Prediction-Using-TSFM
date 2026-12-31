"""Shared portfolio-inspired dark navy design system, glassmorphism cards, responsive rules, and reveal effects."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components


def inject_dashboard_css() -> None:
    """Apply the portfolio-inspired dark navy, blue, and cyan design system across all six pages."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --blue: #3b82f6;
            --blue-400: #60a5fa;
            --blue-600: #2563eb;
            --blue-700: #1d4ed8;
            --cyan: #22d3ee;
            --cyan-muted: rgba(34, 211, 238, 0.16);
            --emerald: #34d399;
            --amber: #fbbf24;
            --red: #f87171;
            --bg: #030712;
            --surface-900: #07101f;
            --surface-850: #0b1628;
            --surface-800: #101d33;
            --surface-750: #162641;
            --card: rgba(11, 22, 40, 0.74);
            --border: rgba(96, 165, 250, 0.18);
            --border-strong: rgba(96, 165, 250, 0.38);
            --text: #f1f5f9;
            --text-body: #cbd5e1;
            --text-muted: #94a3b8;
        }

        html {
            scroll-behavior: smooth;
        }

        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], section[data-testid="stMain"], .main {
            background-color: var(--bg) !important;
            color: var(--text-body);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        [data-testid="stAppViewContainer"] {
            background-color: var(--bg) !important;
            background-image:
                radial-gradient(circle at 10% 10%, rgba(59, 130, 246, 0.14), transparent 28%),
                radial-gradient(circle at 90% 25%, rgba(34, 211, 238, 0.09), transparent 25%),
                radial-gradient(circle at 50% 85%, rgba(37, 99, 235, 0.07), transparent 32%),
                linear-gradient(rgba(96, 165, 250, 0.045) 1px, transparent 1px),
                linear-gradient(90deg, rgba(96, 165, 250, 0.045) 1px, transparent 1px) !important;
            background-size: 100% 100%, 100% 100%, 100% 100%, 55px 55px, 55px 55px !important;
            background-attachment: fixed !important;
            overflow-x: hidden !important;
        }

        [data-testid="stHeader"] {
            background: rgba(3, 7, 18, 0.78) !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }

        section[data-testid="stMain"] {
            position: relative;
            z-index: 1;
            flex: 1 1 0% !important;
            min-width: 0 !important;
            max-width: 100% !important;
            animation: gwDashboardFadeIn 0.45s ease-out both;
            overflow-x: hidden !important;
            background: transparent !important;
        }

        @keyframes gwDashboardFadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        [data-testid="stElementContainer"]:has(iframe[height="0"]),
        iframe[height="0"] {
            display: none !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        [data-testid="stMainBlockContainer"], .block-container {
            width: 100% !important;
            max-width: 1380px !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
            padding: 1.45rem 2rem 3rem 2rem !important;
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

        /* Decorative grid & ambient radial glows adapted from portfolio CSS */
        .gw-bg-grid {
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            opacity: 0.22;
            background-image:
                linear-gradient(rgba(96, 165, 250, 0.06) 1px, transparent 1px),
                linear-gradient(90deg, rgba(96, 165, 250, 0.06) 1px, transparent 1px);
            background-size: 55px 55px;
            -webkit-mask-image: linear-gradient(to bottom, #000000, transparent 90%);
            mask-image: linear-gradient(to bottom, #000000, transparent 90%);
        }

        .gw-glow {
            position: fixed;
            width: 440px;
            height: 440px;
            border-radius: 50%;
            filter: blur(105px);
            opacity: 0.13;
            pointer-events: none;
            z-index: 0;
            will-change: transform;
        }

        .gw-glow-one {
            background: #2563eb;
            top: -150px;
            left: -100px;
            animation: gwGlowDriftOne 18s ease-in-out infinite alternate;
        }

        .gw-glow-two {
            background: #06b6d4;
            right: -150px;
            top: 35%;
            animation: gwGlowDriftTwo 22s ease-in-out infinite alternate;
        }

        #gw-particles {
            position: fixed;
            inset: 0;
            width: 100%;
            height: 100%;
            z-index: 0;
            pointer-events: none;
        }

        #gw-scroll-progress {
            position: fixed;
            top: 0;
            left: 0;
            height: 2.5px;
            width: 0%;
            z-index: 9999;
            pointer-events: none;
            background: linear-gradient(90deg, #3b82f6, #22d3ee, #60a5fa);
            box-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
            transition: width 0.08s linear;
        }

        @keyframes gwGlowDriftOne {
            0% { transform: translate(0px, 0px) scale(1); }
            100% { transform: translate(75px, 55px) scale(1.12); }
        }

        @keyframes gwGlowDriftTwo {
            0% { transform: translate(0px, 0px) scale(1); }
            100% { transform: translate(-70px, -60px) scale(1.14); }
        }

        /* Compact desktop sidebar & responsive collapse */
        @media (min-width: 769px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 274px !important;
                min-width: 256px !important;
                max-width: 286px !important;
                flex: 0 0 274px !important;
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

        @media (min-width: 769px) and (max-width: 1120px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 242px !important;
                min-width: 226px !important;
                max-width: 252px !important;
                flex: 0 0 242px !important;
            }
        }

        @media (max-width: 900px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding: 1rem 1rem 2.25rem 1rem !important;
            }
            .hero-title {
                font-size: 1.32rem !important;
            }
            .page-header-title {
                font-size: 1.22rem !important;
            }
            .hero-orb {
                width: 210px !important;
                height: 210px !important;
            }
        }

        /* Sidebar glass styling & readable navigation links */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {
            background: rgba(7, 16, 31, 0.94) !important;
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            color: var(--text) !important;
        }

        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(96, 165, 250, 0.14) !important;
        }

        section[data-testid="stSidebar"] button,
        [data-testid="stSidebarCollapseButton"] {
            color: #cbd5e1 !important;
        }

        [data-testid="stSidebarNavSeparator"] {
            border-color: rgba(96, 165, 250, 0.14) !important;
        }

        [data-testid="stSidebarNav"] {
            padding-top: 0.45rem !important;
            padding-bottom: 0.45rem !important;
        }

        [data-testid="stSidebarNavLink"] {
            border-radius: 10px !important;
            margin: 0.14rem 0.55rem !important;
            padding: 0.46rem 0.72rem !important;
            color: #cbd5e1 !important;
            background-color: transparent !important;
            border-left: 3px solid transparent !important;
            transition: background-color 0.2s ease, border-color 0.2s ease, color 0.2s ease;
        }

        [data-testid="stSidebarNavLink"] span,
        [data-testid="stSidebarNavLink"] p,
        [data-testid="stSidebarNavLink"] div {
            color: #cbd5e1 !important;
            font-weight: 500 !important;
            font-size: 0.89rem !important;
        }

        [data-testid="stSidebarNavLink"]:hover {
            background-color: rgba(255, 255, 255, 0.05) !important;
        }

        [data-testid="stSidebarNavLink"]:hover span {
            color: #ffffff !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"],
        [data-testid="stSidebarNavLink"][aria-selected="true"] {
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.18), rgba(34, 211, 238, 0.06)) !important;
            border-left: 3px solid var(--blue-400) !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] span,
        [data-testid="stSidebarNavLink"][aria-selected="true"] span {
            color: #ffffff !important;
            font-weight: 700 !important;
        }

        [data-testid="stSidebarUserContent"] p,
        [data-testid="stSidebarUserContent"] li,
        [data-testid="stSidebarUserContent"] span {
            color: var(--text-body) !important;
        }

        .sidebar-brand-card {
            background: linear-gradient(145deg, rgba(29, 78, 216, 0.34), rgba(11, 22, 40, 0.92));
            border: 1px solid rgba(96, 165, 250, 0.24);
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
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
            color: #93c5fd !important;
            line-height: 1.38;
        }

        .sidebar-status-pill {
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            border-radius: 999px;
            padding: 0.24rem 0.68rem;
            margin: 0.25rem 0 0.55rem 0;
        }

        .sidebar-proto-box {
            background: rgba(11, 22, 40, 0.72);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            font-size: 0.8rem;
            color: var(--text-muted);
            line-height: 1.52;
        }

        /* Shared portfolio glass card styling */
        .glass-panel,
        .hero-card,
        .page-header-card,
        .kpi-card,
        .objective-card,
        .highlight-card,
        .country-card {
            background: linear-gradient(145deg, rgba(15, 30, 55, 0.78), rgba(5, 12, 25, 0.66));
            border: 1px solid var(--border);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            box-shadow:
                0 16px 42px rgba(0, 0, 0, 0.24),
                inset 0 1px 0 rgba(255, 255, 255, 0.04);
            transition: transform 0.22s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        }

        .kpi-card:hover,
        .objective-card:hover,
        .highlight-card:hover,
        .country-card:hover {
            border-color: var(--border-strong);
            transform: translateY(-2px);
            box-shadow:
                0 22px 54px rgba(0, 0, 0, 0.34),
                0 0 28px rgba(59, 130, 246, 0.09);
        }

        /* Hero & page banners */
        .hero-card, .page-header-card {
            border-left: 4px solid var(--blue);
            border-radius: 16px;
            padding: 1.4rem 1.65rem;
            margin-bottom: 1.2rem;
        }

        .page-header-card {
            padding: 1.15rem 1.5rem;
            border-left-color: var(--cyan);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.75rem;
            font-weight: 600;
            color: #93c5fd;
            background: rgba(59, 130, 246, 0.12);
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 999px;
            padding: 0.24rem 0.78rem;
            margin-bottom: 0.65rem;
            letter-spacing: 0.02em;
        }

        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: var(--emerald);
            box-shadow: 0 0 10px var(--emerald);
            animation: gwPulseDot 2.4s ease-in-out infinite;
        }

        @keyframes gwPulseDot {
            0%, 100% { transform: scale(1); box-shadow: 0 0 10px rgba(52, 211, 153, 0.85); }
            50% { transform: scale(1.22); box-shadow: 0 0 18px rgba(52, 211, 153, 1); }
        }

        .hero-title {
            font-size: 1.62rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.24;
            color: #ffffff;
            margin: 0 0 0.6rem 0;
        }

        .hero-gradient {
            background: linear-gradient(90deg, #60a5fa 0%, #67e8f9 55%, #3b82f6 100%);
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }

        .page-header-title {
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            line-height: 1.25;
            color: #ffffff;
            margin: 0 0 0.35rem 0;
        }

        .hero-desc, .page-header-desc {
            font-size: 0.94rem;
            line-height: 1.58;
            color: var(--text-body);
            margin: 0;
        }

        /* Hero orbital graphic adapted seamlessly from portfolio .hero-orb */
        .hero-orb {
            width: 240px;
            height: 240px;
            position: relative;
            margin: 0.5rem auto;
            border-radius: 50%;
            background:
                radial-gradient(circle at 35% 30%, rgba(255, 255, 255, 0.24), transparent 8%),
                radial-gradient(circle at center, #2563eb 0%, #102a68 42%, #050b18 76%);
            box-shadow:
                0 0 36px rgba(37, 99, 235, 0.38),
                0 0 85px rgba(34, 211, 238, 0.16),
                inset -20px -24px 44px rgba(0, 0, 0, 0.68),
                inset 8px 8px 28px rgba(255, 255, 255, 0.08);
            animation: gwOrbFloat 6s ease-in-out infinite;
        }

        .hero-orb::before,
        .hero-orb::after {
            content: "";
            position: absolute;
            inset: -16px;
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 50%;
            transform: rotateX(65deg) rotateZ(15deg);
        }

        .hero-orb::after {
            inset: -30px;
            border-color: rgba(34, 211, 238, 0.18);
            transform: rotateY(65deg) rotateZ(-15deg);
        }

        .orb-ring {
            position: absolute;
            inset: 18%;
            border: 1px solid rgba(125, 211, 252, 0.34);
            border-radius: 50%;
            animation: gwOrbSpin 10s linear infinite;
            pointer-events: none;
        }

        .orb-ring.two {
            inset: 9%;
            border-color: rgba(34, 211, 238, 0.24);
            animation-duration: 14s;
            animation-direction: reverse;
        }

        .orb-core {
            position: absolute;
            width: 58px;
            height: 58px;
            left: 50%;
            top: 50%;
            transform: translate(-50%, -50%);
            border-radius: 50%;
            background: radial-gradient(circle at 35% 30%, #e0f2fe, #22d3ee 28%, #1d4ed8 65%, #07101f);
            box-shadow: 0 0 36px rgba(34, 211, 238, 0.65);
        }

        @keyframes gwOrbFloat {
            0%, 100% { transform: translateY(0) rotate(0deg); }
            50% { transform: translateY(-12px) rotate(2deg); }
        }

        @keyframes gwOrbSpin {
            from { transform: rotateX(65deg) rotateZ(0deg); }
            to { transform: rotateX(65deg) rotateZ(360deg); }
        }

        .tilt-card {
            transform-style: preserve-3d;
            will-change: transform;
            transition: transform 0.18s ease, border-color 0.28s ease, box-shadow 0.28s ease;
        }

        /* KPI, Objective, Highlight & Country Cards */
        .kpi-card {
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
        }

        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-bottom: 0.34rem;
        }

        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.3rem;
            font-weight: 600;
            color: #ffffff;
            line-height: 1.24;
        }

        .kpi-sub {
            font-size: 0.79rem;
            color: var(--text-muted);
            margin-top: 0.34rem;
            line-height: 1.38;
        }

        .objective-card {
            border-top: 3px solid var(--cyan);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            height: 100%;
        }

        .objective-id {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            color: var(--cyan);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }

        .objective-title {
            font-size: 1rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.45rem;
        }

        .objective-text {
            font-size: 0.875rem;
            line-height: 1.54;
            color: var(--text-body);
        }

        .highlight-card {
            border-left: 4px solid var(--blue);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            height: 100%;
        }

        .country-card {
            border-radius: 16px;
            padding: 1.2rem 1.3rem;
            height: 100%;
        }

        .country-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.38rem;
        }

        .country-name {
            font-size: 1.14rem;
            font-weight: 700;
            color: #ffffff;
        }

        .well-count-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            background: var(--cyan-muted);
            color: #67e8f9;
            border: 1px solid rgba(34, 211, 238, 0.32);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
        }

        .country-sub {
            font-size: 0.83rem;
            color: var(--text-muted);
            margin-bottom: 0.75rem;
        }

        .well-block {
            background: rgba(7, 16, 31, 0.72);
            border: 1px solid rgba(96, 165, 250, 0.14);
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            margin-top: 0.55rem;
        }

        .well-title {
            font-weight: 700;
            font-size: 0.91rem;
            color: #ffffff;
            margin-bottom: 0.28rem;
        }

        .well-meta {
            font-size: 0.815rem;
            line-height: 1.5;
            color: var(--text-body);
        }

        .mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.79rem;
            color: #93c5fd;
        }

        /* Section headings with portfolio vertical gradient bar */
        .section-heading {
            position: relative;
            display: flex;
            align-items: center;
            gap: 0.68rem;
            font-size: 1.18rem;
            font-weight: 700;
            color: #ffffff;
            margin: 1.45rem 0 0.78rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid rgba(96, 165, 250, 0.14);
        }

        .section-heading::before {
            content: "";
            display: inline-block;
            width: 4px;
            height: 24px;
            border-radius: 99px;
            background: linear-gradient(180deg, #60a5fa, #22d3ee);
            box-shadow: 0 0 14px rgba(59, 130, 246, 0.45);
            flex-shrink: 0;
        }

        .section-line {
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(96, 165, 250, 0.25), transparent);
            margin: 1rem 0;
        }

        .chart-caption-box {
            background: rgba(11, 22, 40, 0.72);
            border: 1px solid var(--border);
            border-left: 3px solid var(--cyan);
            border-radius: 10px;
            padding: 0.65rem 0.95rem;
            font-size: 0.835rem;
            line-height: 1.5;
            color: var(--text-body);
            margin-top: -0.2rem;
            margin-bottom: 0.95rem;
        }

        /* Native Streamlit bordered containers, buttons, tabs, alerts & expanders */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(15, 30, 55, 0.62), rgba(7, 16, 31, 0.68)) !important;
            border: 1px solid rgba(96, 165, 250, 0.18) !important;
            border-radius: 14px !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }

        [data-testid="stButton"] button[kind="primary"],
        [data-testid="stDownloadButton"] button {
            background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
            color: #ffffff !important;
            border: 1px solid rgba(96, 165, 250, 0.35) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.25) !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        }

        [data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
        [data-testid="stDownloadButton"] button:hover:not(:disabled) {
            transform: translateY(-1px) !important;
            box-shadow: 0 12px 30px rgba(37, 99, 235, 0.38) !important;
        }

        [data-testid="stBaseButton-secondary"] {
            background: rgba(16, 29, 51, 0.85) !important;
            border: 1px solid rgba(96, 165, 250, 0.22) !important;
            color: #e2e8f0 !important;
            border-radius: 10px !important;
        }

        [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"] {
            background-color: rgba(7, 16, 31, 0.88) !important;
            border-color: rgba(96, 165, 250, 0.24) !important;
            color: #f1f5f9 !important;
            border-radius: 10px !important;
        }

        [data-testid="stExpander"] details {
            background: rgba(11, 22, 40, 0.72) !important;
            border: 1px solid rgba(96, 165, 250, 0.18) !important;
            border-radius: 12px !important;
        }

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #f1f5f9 !important;
            font-weight: 600 !important;
        }

        [data-testid="stAlert"] {
            background: rgba(11, 22, 40, 0.84) !important;
            border-radius: 12px !important;
            border: 1px solid rgba(96, 165, 250, 0.24) !important;
            color: #e2e8f0 !important;
        }

        /* Dark navy pill tabs matching portfolio glass pills */
        [data-baseweb="tab-list"] {
            gap: 4px;
            background: rgba(7, 16, 31, 0.85);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 4px;
        }

        button[data-baseweb="tab"] {
            border-radius: 8px !important;
            padding: 0.48rem 0.95rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: var(--text-muted) !important;
        }

        button[data-baseweb="tab"]:hover {
            color: #ffffff !important;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.35), rgba(34, 211, 238, 0.14)) !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            border: 1px solid rgba(96, 165, 250, 0.28) !important;
        }

        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Custom scrollbar from portfolio */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: #030712;
        }

        ::-webkit-scrollbar-thumb {
            background: #1d4ed8;
            border-radius: 10px;
        }

        /* Portfolio progressive scroll-reveal (defaults visible unless gw-reveal-ready active) */
        html.gw-reveal-ready .reveal {
            opacity: 0;
            transform: translateY(28px);
            transition: opacity 0.78s cubic-bezier(0.22, 1, 0.36, 1), transform 0.78s cubic-bezier(0.22, 1, 0.36, 1);
            will-change: opacity, transform;
        }

        html.gw-reveal-ready .reveal.visible {
            opacity: 1;
            transform: translateY(0);
        }

        html.gw-reveal-ready .reveal[data-reveal-delay="1"] { transition-delay: 70ms; }
        html.gw-reveal-ready .reveal[data-reveal-delay="2"] { transition-delay: 140ms; }
        html.gw-reveal-ready .reveal[data-reveal-delay="3"] { transition-delay: 210ms; }

        /* Accessibility focus & reduced motion */
        a:focus-visible,
        button:focus-visible,
        input:focus-visible,
        select:focus-visible,
        textarea:focus-visible {
            outline: 2px solid #60a5fa !important;
            outline-offset: 3px !important;
        }

        @media (prefers-reduced-motion: reduce) {
            *,
            *::before,
            *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }
            html.gw-reveal-ready .reveal,
            .reveal {
                opacity: 1 !important;
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_portfolio_effects() -> None:
    """
    Mount portfolio-matched moving particle field, glowing orb/backdrop, 3D card tilt,
    top scroll progress bar, and genuine scroll-triggered upward fade-in reveals.
    Executes via zero-height component iframe targeting same-origin parent document cleanly.
    """
    components.html(
        """
        <script>
        (() => {
            let win = window;
            let pDoc = document;
            try {
                if (window.parent && window.parent !== window && window.parent.document) {
                    win = window.parent;
                    pDoc = window.parent.document;
                }
            } catch (err) {
                return;
            }
            if (!pDoc || !pDoc.documentElement) return;
            if (pDoc.body) {
                pDoc.body.classList.remove("gw-intro-exiting");
            }

            const reduced = win.matchMedia && win.matchMedia("(prefers-reduced-motion: reduce)").matches;
            const rootEl = pDoc.documentElement;
            if (!reduced) {
                rootEl.classList.add("gw-reveal-ready");
            } else {
                rootEl.classList.remove("gw-reveal-ready");
            }

            // 1. Mount ambient grid, breathing glows, moving particle canvas, and scroll bar
            const appView = pDoc.querySelector('[data-testid="stAppViewContainer"]') || pDoc.body;
            if (appView && !pDoc.getElementById("gw-ambient-backdrop")) {
                const wrap = pDoc.createElement("div");
                wrap.id = "gw-ambient-backdrop";
                wrap.innerHTML =
                    '<div class="gw-bg-grid"></div>' +
                    '<div class="gw-glow gw-glow-one"></div>' +
                    '<div class="gw-glow gw-glow-two"></div>' +
                    '<canvas id="gw-particles"></canvas>' +
                    '<div id="gw-scroll-progress"></div>';
                appView.prepend(wrap);
            }

            // 2. Portfolio moving particle field animation (matches Swasthik-Acharya-portfolio)
            if (!reduced && !win.__gwParticlesStarted) {
                const canvas = pDoc.getElementById("gw-particles");
                if (canvas && canvas.getContext) {
                    win.__gwParticlesStarted = true;
                    const ctx = canvas.getContext("2d");
                    let particles = [];

                    const resizeParticles = () => {
                        canvas.width = win.innerWidth || 1366;
                        canvas.height = win.innerHeight || 900;
                    };

                    const initParticles = () => {
                        particles = [];
                        const count = Math.min(72, Math.max(24, Math.floor((canvas.width || 1200) / 18)));
                        for (let i = 0; i < count; i++) {
                            particles.push({
                                x: Math.random() * canvas.width,
                                y: Math.random() * canvas.height,
                                size: Math.random() * 1.9 + 0.5,
                                speedX: (Math.random() - 0.5) * 0.35,
                                speedY: (Math.random() - 0.5) * 0.35,
                                opacity: Math.random() * 0.5 + 0.14,
                            });
                        }
                    };

                    const drawParticles = () => {
                        if (!pDoc.body.contains(canvas)) {
                            win.__gwParticlesStarted = false;
                            return;
                        }
                        ctx.clearRect(0, 0, canvas.width, canvas.height);
                        for (let i = 0; i < particles.length; i++) {
                            const p = particles[i];
                            p.x += p.speedX;
                            p.y += p.speedY;
                            if (p.x < 0) p.x = canvas.width;
                            if (p.x > canvas.width) p.x = 0;
                            if (p.y < 0) p.y = canvas.height;
                            if (p.y > canvas.height) p.y = 0;

                            ctx.beginPath();
                            ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
                            ctx.fillStyle = `rgba(96, 165, 250, ${p.opacity})`;
                            ctx.fill();
                        }
                        win.requestAnimationFrame(drawParticles);
                    };

                    resizeParticles();
                    initParticles();
                    win.requestAnimationFrame(drawParticles);

                    if (!win.__gwParticlesResizeBound) {
                        win.__gwParticlesResizeBound = true;
                        win.addEventListener("resize", () => {
                            resizeParticles();
                            initParticles();
                        });
                    }
                }
            }

            // 3. Portfolio 3D card tilt on desktop hover
            const bindTiltCards = () => {
                if (reduced) return;
                const cards = pDoc.querySelectorAll(
                    ".hero-card, .kpi-card, .highlight-card, .objective-card, .country-card, .glass-panel, [data-testid='stVerticalBlockBorderWrapper']"
                );
                cards.forEach((card) => {
                    if (card.dataset.gwTiltBound === "1") return;
                    // Never tilt containers holding interactive Plotly/Folium maps
                    if (card.matches("[data-testid='stVerticalBlockBorderWrapper']") && card.querySelector(".js-plotly-plot, iframe")) {
                        return;
                    }
                    card.dataset.gwTiltBound = "1";
                    card.classList.add("tilt-card");
                    card.addEventListener("mousemove", (event) => {
                        if ((win.innerWidth || 1024) < 768) return;
                        const rect = card.getBoundingClientRect();
                        if (!rect.width || !rect.height) return;
                        const x = event.clientX - rect.left;
                        const y = event.clientY - rect.top;
                        const cx = rect.width / 2;
                        const cy = rect.height / 2;
                        const rx = ((y - cy) / cy) * -3;
                        const ry = ((x - cx) / cx) * 3;
                        card.style.transform = `perspective(1000px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-3px)`;
                    });
                    card.addEventListener("mouseleave", () => {
                        card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0)";
                    });
                });
            };

            // 4. Genuine scroll-reveal animations (triggers as user scrolls stMain or window)
            const tagRevealTargets = () => {
                pDoc.querySelectorAll(
                    ".section-heading, .kpi-card, .hero-card, .highlight-card, .objective-card, .country-card, .glass-panel, [data-testid='stPlotlyChart']"
                ).forEach((el, idx) => {
                    if (!el.classList.contains("reveal")) {
                        el.classList.add("reveal");
                    }
                    if (!el.hasAttribute("data-reveal-delay")) {
                        el.setAttribute("data-reveal-delay", String(idx % 4));
                    }
                });
            };

            const markVisibleSafe = (el) => {
                if (el && !el.classList.contains("visible")) {
                    el.classList.add("visible");
                }
            };

            const revealAllNow = () => {
                pDoc.querySelectorAll(".reveal").forEach(markVisibleSafe);
            };

            const findScrollContainer = () => {
                let cur = pDoc.querySelector('[data-testid="stMainBlockContainer"]') || pDoc.querySelector('section[data-testid="stMain"]');
                while (cur && cur !== pDoc.body && cur !== pDoc.documentElement) {
                    if (cur.scrollHeight > cur.clientHeight + 20) return cur;
                    cur = cur.parentElement;
                }
                return pDoc.scrollingElement || pDoc.documentElement;
            };

            const updateScrollProgress = () => {
                const bar = pDoc.getElementById("gw-scroll-progress");
                if (!bar) return;
                const scroller = findScrollContainer();
                const top = scroller === pDoc.documentElement ? (win.scrollY || scroller.scrollTop || 0) : (scroller.scrollTop || 0);
                const max = Math.max(0, (scroller.scrollHeight || 0) - (scroller.clientHeight || win.innerHeight || 900));
                const pct = max > 0 ? Math.min(100, Math.max(0, (top / max) * 100)) : 0;
                bar.style.width = `${pct.toFixed(1)}%`;
            };

            if (reduced || typeof IntersectionObserver === "undefined") {
                tagRevealTargets();
                revealAllNow();
                bindTiltCards();
                return;
            }

            if (!win.__gwRevealObserver) {
                win.__gwRevealObserver = new IntersectionObserver(
                    (entries) => {
                        for (const entry of entries) {
                            if (entry.isIntersecting) {
                                markVisibleSafe(entry.target);
                                win.__gwRevealObserver.unobserve(entry.target);
                            }
                        }
                    },
                    { threshold: 0.06, rootMargin: "0px 0px -24px 0px" }
                );
            }

            const scanRevealTargets = () => {
                tagRevealTargets();
                const vh = win.innerHeight || 900;
                pDoc.querySelectorAll(".reveal").forEach((el) => {
                    if (el.classList.contains("visible")) return;
                    const rect = el.getBoundingClientRect();
                    if (rect.top < vh - 16) {
                        markVisibleSafe(el);
                        win.__gwRevealObserver.unobserve(el);
                    } else if (el.dataset.gwObserved !== "1") {
                        el.dataset.gwObserved = "1";
                        win.__gwRevealObserver.observe(el);
                    }
                });
            };

            const attachScrollListeners = () => {
                [
                    pDoc.querySelector('[data-testid="stAppViewContainer"]'),
                    pDoc.querySelector('section[data-testid="stMain"]'),
                ].forEach((el) => {
                    if (el && el.dataset.gwScrollBound !== "1") {
                        el.dataset.gwScrollBound = "1";
                        el.addEventListener("scroll", () => {
                            scanRevealTargets();
                            updateScrollProgress();
                        }, { passive: true });
                    }
                });
                if (!win.__gwDocScrollBound) {
                    win.__gwDocScrollBound = true;
                    pDoc.addEventListener("scroll", () => {
                        scanRevealTargets();
                        updateScrollProgress();
                    }, { passive: true, capture: true });
                    win.addEventListener("scroll", () => {
                        scanRevealTargets();
                        updateScrollProgress();
                    }, { passive: true });
                }
            };

            // Run immediately on paint & next animation frame so visible fold animates smoothly
            win.requestAnimationFrame(() => {
                scanRevealTargets();
                bindTiltCards();
                attachScrollListeners();
                updateScrollProgress();
            });

            // Re-scan dynamically on Streamlit page switches and widget updates
            if (!win.__gwMutationObserver) {
                const target = pDoc.querySelector('[data-testid="stMain"]') || pDoc.body;
                win.__gwMutationObserver = new MutationObserver(() => {
                    win.requestAnimationFrame(() => {
                        scanRevealTargets();
                        bindTiltCards();
                        attachScrollListeners();
                        updateScrollProgress();
                    });
                });
                win.__gwMutationObserver.observe(target, { childList: true, subtree: true });
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )

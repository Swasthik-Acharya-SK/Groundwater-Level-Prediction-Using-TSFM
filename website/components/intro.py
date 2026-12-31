"""Cinematic full-screen intro video player with automatic end-of-playback transition."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from config import (
    PATHS,
    PROJECT_BRAND_SUBTITLE,
    PROJECT_BRAND_TITLE,
    WEBSITE_ROOT,
)


def resolve_intro_video_path() -> Path | None:
    """Locate `assets/groundwater_intro.mp4` cleanly across repo root or website root."""
    for candidate in (
        PATHS.intro_video,
        WEBSITE_ROOT / "assets" / "groundwater_intro.mp4",
    ):
        try:
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        except OSError:
            continue
    return None


def _inject_intro_css() -> None:
    """Style a clean, clutter-free dark navy cinematic intro viewport matching project identity."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], section[data-testid="stMain"] {
            background: radial-gradient(circle at 50% 18%, #102C48 0%, #0B1F36 45%, #071426 100%) !important;
            color: #EAF6FF !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            overflow-x: hidden !important;
        }

        [data-testid="stHeader"],
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        [data-testid="stMainBlockContainer"], .block-container {
            max-width: 1180px !important;
            width: 100% !important;
            min-height: 100vh !important;
            padding: 1rem 1.5rem 1.25rem 1.5rem !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            box-sizing: border-box !important;
        }

        .gw-intro-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.72rem 1.05rem;
            margin-bottom: 0.45rem;
            border-radius: 14px;
            background: rgba(11, 31, 54, 0.78);
            border: 1px solid rgba(32, 200, 232, 0.24);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
        }

        .gw-intro-brand {
            display: flex;
            align-items: center;
            gap: 0.68rem;
            min-width: 0;
        }

        .gw-intro-dot {
            width: 9px;
            height: 9px;
            border-radius: 999px;
            background: #20C8E8;
            box-shadow: 0 0 12px rgba(32, 200, 232, 0.85);
            flex-shrink: 0;
        }

        .gw-intro-title {
            font-size: 0.86rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            color: #EAF6FF;
            text-transform: uppercase;
            line-height: 1.25;
        }

        .gw-intro-subtitle {
            font-size: 0.82rem;
            font-weight: 500;
            color: #77C9FF;
            line-height: 1.3;
        }

        /* Cinematic 16:9 video frame without distortion or cropping */
        [data-testid="stVideo"] {
            width: 100% !important;
            border-radius: 16px !important;
            overflow: hidden !important;
            background: #071426 !important;
            border: 1px solid rgba(32, 200, 232, 0.26) !important;
            box-shadow: 0 26px 80px rgba(0, 0, 0, 0.65), 0 0 40px rgba(32, 200, 232, 0.1) !important;
        }

        [data-testid="stVideo"] video,
        video[data-testid="stVideo"] {
            width: 100% !important;
            max-height: 74vh !important;
            aspect-ratio: 16 / 9 !important;
            object-fit: contain !important;
            background: #071426 !important;
            display: block !important;
        }

        .gw-intro-footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.85rem;
            margin-top: 0.45rem;
        }

        .gw-intro-progress-track {
            flex: 1 1 auto;
            height: 4px;
            border-radius: 999px;
            background: rgba(16, 44, 72, 0.9);
            overflow: hidden;
        }

        .gw-intro-progress-fill {
            width: 0%;
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #20C8E8, #77C9FF);
            box-shadow: 0 0 10px rgba(32, 200, 232, 0.6);
            transition: width 0.2s linear;
        }

        .gw-intro-status {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #B8D6EA;
            white-space: nowrap;
        }

        /* Skip Intro button styling */
        [data-testid="stButton"] button {
            background: linear-gradient(135deg, #102C48, #0B1F36) !important;
            color: #EAF6FF !important;
            border: 1px solid rgba(32, 200, 232, 0.45) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.5rem 1.15rem !important;
            transition: transform 0.18s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
            white-space: nowrap !important;
        }

        [data-testid="stButton"] button:hover {
            transform: translateY(-1px) !important;
            border-color: #20C8E8 !important;
            box-shadow: 0 8px 24px rgba(32, 200, 232, 0.24) !important;
            color: #ffffff !important;
        }

        [data-testid="stElementContainer"]:has(iframe[height="0"]),
        iframe[height="0"] {
            display: none !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }

        /* Smooth dark-navy exit fade before dashboard mounts */
        body.gw-intro-exiting [data-testid="stMain"] {
            opacity: 0 !important;
            transition: opacity 0.35s ease !important;
        }

        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding: 0.7rem 0.75rem 1rem 0.75rem !important;
            }
            .gw-intro-topbar {
                flex-direction: column;
                align-items: flex-start;
                padding: 0.65rem 0.85rem;
            }
            [data-testid="stVideo"] video,
            video[data-testid="stVideo"] {
                max-height: 62vh !important;
            }
            .gw-intro-footer {
                flex-direction: column;
                align-items: stretch;
            }
            .gw-intro-status {
                text-align: right;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _mount_intro_playback_controller() -> None:
    """
    Attach browser-level listeners onto the rendered <video> element:
    - Enforce muted, non-looping autoplay from frame 0.
    - Track real playback progress cleanly.
    - Auto-transition immediately on HTML5 `ended` event (plus graceful `error` fallback).
    - Trigger the accessible native Skip Intro button once without reload loops.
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
            if (!pDoc || !pDoc.body) return;

            const findSkipButton = () => {
                const btns = [...pDoc.querySelectorAll('[data-testid="stButton"] button')];
                return btns.find((b) => (b.innerText || "").includes("Skip Intro"));
            };

            const triggerDashboardTransition = (reason) => {
                if (win.__gwIntroTransitionFired) return;
                win.__gwIntroTransitionFired = true;
                win.__gwIntroTransitionReason = reason || "ended";
                pDoc.body.classList.add("gw-intro-exiting");
                const skipBtn = findSkipButton();
                if (skipBtn) {
                    setTimeout(() => {
                        skipBtn.click();
                    }, 260);
                }
            };

            const findIntroVideo = () =>
                pDoc.querySelector('video[data-testid="stVideo"], [data-testid="stVideo"] video, [data-testid="stMain"] video');

            const attachVideoController = () => {
                const video = findIntroVideo();
                if (!video) return false;
                if (video.dataset.gwIntroBound === "1") return true;
                video.dataset.gwIntroBound = "1";

                video.muted = true;
                video.defaultMuted = true;
                video.loop = false;
                video.playsInline = true;
                video.playbackRate = 1.0;
                video.controls = false;
                video.setAttribute("playsinline", "");
                video.setAttribute("muted", "");

                const fillEl = pDoc.getElementById("gw-intro-progress-fill");
                const statusEl = pDoc.getElementById("gw-intro-status");

                const updateProgress = () => {
                    if (!fillEl || !statusEl) return;
                    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
                    const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
                    if (dur > 0) {
                        const pct = Math.min(100, Math.max(0, (cur / dur) * 100));
                        fillEl.style.width = `${pct.toFixed(1)}%`;
                        statusEl.textContent = `${Math.floor(cur)}s / ${Math.round(dur)}s · Entering dashboard automatically`;
                    }
                };

                video.addEventListener("loadedmetadata", updateProgress);
                video.addEventListener("timeupdate", updateProgress);

                video.addEventListener("ended", () => {
                    if (fillEl) fillEl.style.width = "100%";
                    triggerDashboardTransition("ended");
                });

                video.addEventListener("error", () => {
                    triggerDashboardTransition("video_error");
                });

                video.querySelectorAll("source").forEach((srcEl) => {
                    srcEl.addEventListener("error", () => {
                        triggerDashboardTransition("source_error");
                    });
                });

                // Duration-based safety guard only after real duration is known
                video.addEventListener("loadedmetadata", () => {
                    if (Number.isFinite(video.duration) && video.duration > 0 && !win.__gwIntroDurationGuard) {
                        win.__gwIntroDurationGuard = setTimeout(() => {
                            if (!win.__gwIntroTransitionFired && video.ended) {
                                triggerDashboardTransition("ended_guard");
                            }
                        }, Math.round((video.duration + 3.5) * 1000));
                    }
                });

                // Attempt muted autoplay cleanly; fall back gracefully if source missing/unplayable
                const tryPlay = () => {
                    video.muted = true;
                    const p = video.play();
                    if (p && typeof p.catch === "function") {
                        p.catch(() => {
                            if (statusEl) {
                                statusEl.textContent = "Click Skip Intro or tap video to begin";
                            }
                            video.controls = true;
                        });
                    }
                };
                tryPlay();

                // Verify source availability if media failed before listener attachment
                setTimeout(() => {
                    if (video.error || video.networkState === 3) {
                        triggerDashboardTransition("media_unavailable");
                    }
                }, 4000);

                return true;
            };

            if (!attachVideoController()) {
                const obs = new MutationObserver(() => {
                    if (attachVideoController()) {
                        obs.disconnect();
                    }
                });
                obs.observe(pDoc.body, { childList: true, subtree: true });
                // Graceful fallback if video element never mounts
                setTimeout(() => {
                    if (!findIntroVideo()) {
                        triggerDashboardTransition("video_mount_timeout");
                    }
                }, 12000);
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_cinematic_intro() -> bool:
    """
    Render the full-screen muted cinematic intro video once per session.

    Returns
    -------
    bool
        True while the intro is active (caller stops before dashboard rendering).
        False if the video asset is missing/unreadable so caller falls through to dashboard immediately.
    """
    video_path = resolve_intro_video_path()
    if video_path is None:
        st.session_state["gw_intro_completed"] = True
        return False

    _inject_intro_css()

    top_left, top_right = st.columns([5, 1.3], vertical_alignment="center")
    with top_left:
        st.markdown(
            f"""
            <div class="gw-intro-topbar">
                <div class="gw-intro-brand">
                    <span class="gw-intro-dot"></span>
                    <div>
                        <div class="gw-intro-title">{html.escape(PROJECT_BRAND_TITLE)}</div>
                        <div class="gw-intro-subtitle">{html.escape(PROJECT_BRAND_SUBTITLE)}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_right:
        if st.button("Skip Intro →", key="gw_skip_intro_btn", use_container_width=True):
            st.session_state["gw_intro_completed"] = True
            st.rerun()

    try:
        st.video(
            str(video_path),
            format="video/mp4",
            autoplay=True,
            muted=True,
            loop=False,
        )
    except Exception:
        st.session_state["gw_intro_completed"] = True
        return False

    st.markdown(
        """
        <div class="gw-intro-footer">
            <div class="gw-intro-progress-track">
                <div id="gw-intro-progress-fill" class="gw-intro-progress-fill"></div>
            </div>
            <div id="gw-intro-status" class="gw-intro-status">Playing cinematic introduction · Muted</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _mount_intro_playback_controller()
    return True

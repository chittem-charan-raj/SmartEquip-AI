"""Shared industrial analytics theme, KPI cards, badges, and runtime helpers."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ANOMALY_MODEL_PATH,
    DATABASE_PATH,
    FAILURE_MODEL_PATH,
    MODEL_METADATA_PATH,
    PREPROCESSOR_PATH,
)
from src.database import initialize_database  # noqa: E402


def apply_industrial_theme() -> None:
    """Inject consistent dark industrial telemetry CSS into the Streamlit page."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #0f172a 0%, #090d16 60%, #060911 100%);
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
            border-right: 1px solid #1e293b;
        }
        .se-header-bar {
            background: linear-gradient(90deg, rgba(14,116,144,0.22) 0%, rgba(15,23,42,0.85) 70%);
            border: 1px solid #1e3a5f;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 18px;
        }
        .se-header-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .se-header-sub {
            font-size: 0.92rem;
            color: #94a3b8;
            margin-top: 4px;
        }
        .se-kpi-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid #1e293b;
            border-top: 3px solid #38bdf8;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        }
        .se-kpi-card.normal { border-top-color: #22c55e; }
        .se-kpi-card.warning { border-top-color: #f59e0b; }
        .se-kpi-card.critical { border-top-color: #ef4444; }
        .se-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 6px;
        }
        .se-kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.15;
        }
        .se-kpi-delta {
            font-size: 0.8rem;
            color: #cbd5e1;
            margin-top: 6px;
        }
        .se-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .se-badge.normal { background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }
        .se-badge.warning { background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
        .se-badge.critical { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.45); }
        .se-badge.info { background: rgba(56,189,248,0.16); color: #38bdf8; border: 1px solid rgba(56,189,248,0.4); }
        .se-banner {
            border-radius: 8px;
            padding: 11px 14px;
            margin: 10px 0 16px 0;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .se-banner.info { background: rgba(14,165,233,0.10); border: 1px solid rgba(56,189,248,0.35); color: #bae6fd; }
        .se-banner.warning { background: rgba(245,158,11,0.10); border: 1px solid rgba(245,158,11,0.35); color: #fde68a; }
        .se-banner.critical { background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.40); color: #fecaca; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render standardized industrial header card."""
    st.markdown(
        f"""
        <div class="se-header-bar">
            <div class="se-header-title">{html.escape(title)}</div>
            <div class="se-header-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    tone: str = "info",
) -> None:
    """Render a styled KPI card."""
    delta_html = f'<div class="se-kpi-delta">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="se-kpi-card {html.escape(tone)}">
            <div class="se-kpi-label">{html.escape(label)}</div>
            <div class="se-kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    """Return HTML pill badge for Normal / Warning / Critical / Info."""
    tone = status.lower() if status.lower() in {"normal", "warning", "critical"} else "info"
    return f'<span class="se-badge {tone}">{html.escape(status)}</span>'


def render_banner(message: str, tone: str = "info") -> None:
    """Render an informational or methodological disclaimer banner."""
    st.markdown(
        f'<div class="se-banner {html.escape(tone)}">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def ensure_runtime_ready() -> bool:
    """Ensure SQLite database is initialized and report whether ML models exist."""
    if not DATABASE_PATH.exists():
        initialize_database(seed_defaults=True)
    return (
        ANOMALY_MODEL_PATH.exists()
        and FAILURE_MODEL_PATH.exists()
        and PREPROCESSOR_PATH.exists()
    )


def load_model_metadata() -> dict[str, Any] | None:
    """Load saved ML evaluation metadata JSON if present."""
    if not MODEL_METADATA_PATH.exists():
        return None
    try:
        return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None

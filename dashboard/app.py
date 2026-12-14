"""Main Streamlit entry point for SmartEquip AI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import apply_industrial_theme, ensure_runtime_ready  # noqa: E402

st.set_page_config(
    page_title="SmartEquip AI | Equipment Health & Anomaly Platform",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_industrial_theme()
models_ready = ensure_runtime_ready()

with st.sidebar:
    st.markdown("### ⚙️ SmartEquip AI")
    st.caption("Equipment Health Monitoring & Anomaly Detection Platform")
    if models_ready:
        st.success("ML Models & SQLite Ready", icon="✅")
    else:
        st.warning("Models not trained yet. Run `python scripts/train_pipeline.py`.", icon="⚠️")

pages = [
    st.Page("pages/1_Overview_Dashboard.py", title="Overview Dashboard", icon="📊", default=True),
    st.Page("pages/2_Equipment_Management.py", title="Equipment Management", icon="🏭"),
    st.Page("pages/3_Live_Monitoring.py", title="Live Monitoring (Sim)", icon="📡"),
    st.Page("pages/4_Data_Upload_and_Analysis.py", title="Data Upload & Analysis", icon="📂"),
    st.Page("pages/5_Anomaly_Detection.py", title="Anomaly Detection", icon="🔍"),
    st.Page("pages/6_Failure_Prediction.py", title="Failure Prediction", icon="⚡"),
    st.Page("pages/7_Historical_Analytics.py", title="Historical Analytics", icon="📈"),
    st.Page("pages/8_Alerts_and_Notifications.py", title="Alerts & Notifications", icon="🚨"),
    st.Page("pages/9_Reports.py", title="Reports", icon="📄"),
]

navigation = st.navigation(pages)
navigation.run()

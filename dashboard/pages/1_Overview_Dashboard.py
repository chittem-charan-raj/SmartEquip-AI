"""Page 1: Overview Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import (  # noqa: E402
    plot_confusion_matrix,
    plot_health_status_donut,
    plot_monitoring_telemetry,
)
from dashboard.components.theme import (  # noqa: E402
    load_model_metadata,
    render_banner,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)
from equipment_profiles.profile_manager import load_all_profiles  # noqa: E402
from src.database import get_alerts, get_anomaly_records, get_monitoring_history, list_equipment  # noqa: E402

render_page_header(
    "SmartEquip AI — Fleet Overview Dashboard",
    "Unified operational visibility across registered equipment, ML evaluation metrics, simulated telemetry, and active alerts.",
)

render_banner(
    "Scope Notice: Predictive ML models (Isolation Forest & Random Forest) are trained exclusively on the AI4I 2020 dataset "
    "and apply only to Industrial Machines profiles. Hydraulic and Bearing profiles remain configurable templates.",
    tone="info",
)

equipment = list_equipment()
alerts_active = get_alerts(status="Active", limit=100)
monitoring = get_monitoring_history(limit=250)
anomalies = get_anomaly_records(limit=100)
profiles = load_all_profiles()
metadata = load_model_metadata()

total_eq = len(equipment)
warning_cnt = sum(1 for e in equipment if e.get("status") == "Warning")
critical_cnt = sum(1 for e in equipment if e.get("status") == "Critical")
normal_cnt = sum(1 for e in equipment if e.get("status") == "Normal")
    not_assessed_cnt = sum(1 for e in equipment if e.get("status") == "Not Assessed")

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_kpi_card("Registered Equipment", str(total_eq), f"{normal_cnt} Normal | {not_assessed_cnt} Not Assessed", tone="info")
with col2:
    render_kpi_card("Warning / Critical", f"{warning_cnt} / {critical_cnt}", "Threshold + ML rules", tone="critical" if critical_cnt else ("warning" if warning_cnt else "normal"))
with col3:
    render_kpi_card("Active Alerts", str(len(alerts_active)), "Unacknowledged", tone="warning" if alerts_active else "normal")
with col4:
    render_kpi_card("Logged Readings", str(len(monitoring)), f"{len(anomalies)} anomalies recorded", tone="info")
with col5:
    if metadata and "failure_classifier" in metadata:
        f1 = metadata["failure_classifier"]["f1_score"]
        auc = metadata["failure_classifier"]["roc_auc"]
        render_kpi_card("RF Model F1 / AUC", f"{f1:.3f} / {auc:.3f}", "Held-out AI4I test split", tone="normal")
    else:
        render_kpi_card("ML Model Status", "Not Trained", "Run train_pipeline.py", tone="warning")

left, right = st.columns([1.2, 1.0])
with left:
    st.subheader("Registered Equipment Fleet")
    if equipment:
        for eq in equipment:
            prof = profiles.get(eq["profile_id"], {})
            ml_tag = "AI4I ML Enabled" if prof.get("ml_supported") else "Template (No ML)"
            badge = status_badge_html(eq["status"])
            st.markdown(
                f"""
                <div style="background:rgba(15,23,42,0.75); border:1px solid #1e293b; border-radius:8px; padding:10px 14px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#f8fafc;">{eq['equipment_code']}</strong> — {eq['name']}<br/>
                        <span style="color:#94a3b8; font-size:0.82rem;">Profile: {eq['profile_id']} · Type: {eq['machine_type']} · Location: {eq['location']} · {ml_tag}</span>
                    </div>
                    <div>{badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No equipment units registered yet.")

with right:
    if equipment:
        st.plotly_chart(plot_health_status_donut(equipment), width="stretch")

st.markdown("---")
col_a, col_b = st.columns([1.3, 1.0])
with col_a:
    st.subheader("Recent Monitoring Telemetry")
    if monitoring:
        hist_df = pd.DataFrame(monitoring)
        st.plotly_chart(plot_monitoring_telemetry(hist_df), width="stretch")
    else:
        st.info(
            "No monitoring history recorded yet. Visit **Live Monitoring (Sim)** to stream simulated AI4I readings "
            "or **Failure Prediction** / **Anomaly Detection** to score batches."
        )

with col_b:
    st.subheader("Latest Active Alerts")
    if alerts_active:
        alert_df = pd.DataFrame(alerts_active)[["timestamp", "equipment_code", "severity", "title"]]
        st.dataframe(alert_df.head(10), width="stretch", hide_index=True)
    else:
        st.success("No active alerts in queue.")

if metadata and "failure_classifier" in metadata:
    st.markdown("---")
    st.subheader("Model Snapshot (AI4I 2020 Held-Out Test Evaluation)")
    rf = metadata["failure_classifier"]
    iso = metadata["anomaly_detector"]
    m1, m2 = st.columns([1.0, 1.2])
    with m1:
        st.plotly_chart(plot_confusion_matrix(rf["confusion_matrix"]), width="stretch")
    with m2:
        metrics_df = pd.DataFrame(
            [
                {"Metric": "Random Forest Accuracy", "Value": f"{rf['accuracy']:.4f}"},
                {"Metric": "Random Forest Precision", "Value": f"{rf['precision']:.4f}"},
                {"Metric": "Random Forest Recall", "Value": f"{rf['recall']:.4f}"},
                {"Metric": "Random Forest F1-Score", "Value": f"{rf['f1_score']:.4f}"},
                {"Metric": "Random Forest ROC-AUC", "Value": f"{rf['roc_auc']:.4f}"},
                {"Metric": "Random Forest PR-AUC", "Value": f"{rf['pr_auc']:.4f}"},
                {"Metric": "Isolation Forest Test Anomaly Rate", "Value": f"{iso['anomaly_rate']*100:.2f}%"},
            ]
        )
        st.dataframe(metrics_df, width="stretch", hide_index=True)

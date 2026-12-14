"""Page 8: Alerts, Notifications, and Threshold Settings."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import render_kpi_card, render_page_header, status_badge_html  # noqa: E402
from src.database import (  # noqa: E402
    acknowledge_alert,
    acknowledge_all_alerts,
    get_all_settings,
    get_alerts,
    list_equipment,
    update_setting,
)

render_page_header(
    "Alerts & Notifications Center",
    "Review active equipment warnings and critical alerts, acknowledge incidents, and tune global ML alert settings.",
)

equipment_list = list_equipment()
eq_options = {"All Equipment": None}
for eq in equipment_list:
    eq_options[f"{eq['equipment_code']} — {eq['name']}"] = int(eq["id"])

tab_alerts, tab_settings = st.tabs(["🚨 Alert Queue", "⚙️ Alert & Inference Settings"])

with tab_alerts:
    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 1])
    with c1:
        status_filter = st.selectbox("Alert Status", ["Active", "Acknowledged", "All"])
    with c2:
        severity_filter = st.selectbox("Severity", ["All", "Critical", "Warning"])
    with c3:
        eq_label = st.selectbox("Equipment", list(eq_options.keys()))
    with c4:
        st.markdown("<br/>", unsafe_allow_html=True)
        if st.button("Acknowledge All Active", type="secondary", width="stretch"):
            updated = acknowledge_all_alerts()
            st.success(f"Acknowledged {updated} active alert(s).")
            st.rerun()

    all_active = get_alerts(status="Active", limit=500)
    crit_active = sum(1 for a in all_active if a["severity"] == "Critical")
    warn_active = sum(1 for a in all_active if a["severity"] == "Warning")

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Active Alerts", str(len(all_active)), "Requires attention", tone="warning" if all_active else "normal")
    with k2:
        render_kpi_card("Active Critical", str(crit_active), "High failure prob / critical rule", tone="critical" if crit_active else "normal")
    with k3:
        render_kpi_card("Active Warnings", str(warn_active), "Anomalies / warning thresholds", tone="warning" if warn_active else "normal")

    filtered = get_alerts(
        status=status_filter,
        severity=severity_filter,
        equipment_id=eq_options[eq_label],
        limit=200,
    )

    if not filtered:
        st.success("No alerts match the selected filters.")
    else:
        for alert in filtered:
            col_info, col_action = st.columns([5, 1])
            with col_info:
                badge = status_badge_html(alert["severity"])
                st.markdown(
                    f"""
                    <div style="background:rgba(15,23,42,0.75); border:1px solid #1e293b; border-radius:8px; padding:12px 14px; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>{badge} &nbsp; <strong style="color:#f8fafc;">{alert['title']}</strong></div>
                            <span style="color:#94a3b8; font-size:0.8rem;">{alert['timestamp']} · {alert['status']}</span>
                        </div>
                        <div style="color:#cbd5e1; font-size:0.86rem; margin-top:6px;">{alert['message']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_action:
                if alert["status"] == "Active":
                    if st.button("Acknowledge", key=f"ack_{alert['id']}", width="stretch"):
                        acknowledge_alert(int(alert["id"]))
                        st.rerun()
                else:
                    st.caption(f"Ack: {alert.get('acknowledged_at') or ''}")

with tab_settings:
    st.subheader("Global ML & Alert Configuration (SQLite `settings`)")
    settings = get_all_settings()
    with st.form("settings_form"):
        s1, s2 = st.columns(2)
        with s1:
            prob_thresh = st.number_input(
                "Failure Classification Decision Threshold",
                0.10,
                0.95,
                float(settings.get("failure_prob_threshold", "0.50")),
                0.05,
            )
            prob_warn = st.number_input(
                "Health Warning Failure Probability",
                0.05,
                0.90,
                float(settings.get("failure_prob_warning", "0.35")),
                0.05,
            )
            prob_crit = st.number_input(
                "Health Critical Failure Probability",
                0.10,
                0.99,
                float(settings.get("failure_prob_critical", "0.65")),
                0.05,
            )
        with s2:
            anom_warn = st.number_input(
                "Anomaly Index Warning Threshold",
                0.10,
                0.95,
                float(settings.get("anomaly_index_warning", "0.55")),
                0.05,
            )
            anom_crit = st.number_input(
                "Anomaly Index Critical Threshold",
                0.20,
                0.99,
                float(settings.get("anomaly_index_critical", "0.78")),
                0.05,
            )
            auto_gen = st.checkbox(
                "Automatically generate alerts on Warning/Critical status",
                value=settings.get("auto_generate_alerts", "true").lower() == "true",
            )

        if st.form_submit_button("Save Settings to SQLite", type="primary"):
            update_setting("failure_prob_threshold", f"{prob_thresh:.2f}")
            update_setting("failure_prob_warning", f"{prob_warn:.2f}")
            update_setting("failure_prob_critical", f"{prob_crit:.2f}")
            update_setting("anomaly_index_warning", f"{anom_warn:.2f}")
            update_setting("anomaly_index_critical", f"{anom_crit:.2f}")
            update_setting("auto_generate_alerts", "true" if auto_gen else "false")
            st.success("Global settings saved to SQLite.")

"""Page 7: Historical Monitoring & Anomaly Analytics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import plot_monitoring_telemetry  # noqa: E402
from dashboard.components.theme import render_kpi_card, render_page_header  # noqa: E402
from src.database import get_anomaly_records, get_monitoring_history, list_equipment  # noqa: E402

render_page_header(
    "Historical Analytics",
    "Explore persisted SQLite telemetry logs, health transitions, and recorded statistical anomalies.",
)

equipment_list = list_equipment()
eq_options = {"All Equipment Units": None}
for eq in equipment_list:
    eq_options[f"{eq['equipment_code']} — {eq['name']}"] = int(eq["id"])

f1, f2, f3 = st.columns(3)
with f1:
    selected_eq_label = st.selectbox("Filter by Equipment", list(eq_options.keys()))
    selected_eq_id = eq_options[selected_eq_label]
with f2:
    health_filter = st.selectbox("Filter by Health Status", ["All", "Normal", "Warning", "Critical"])
with f3:
    source_filter = st.selectbox("Data Origin", ["All", "Simulated Stream Only", "Manual / Batch Only"])

history_rows = get_monitoring_history(equipment_id=selected_eq_id, limit=500)
anomaly_rows = get_anomaly_records(equipment_id=selected_eq_id, limit=300)

if not history_rows:
    st.info(
        "No historical monitoring logs in SQLite yet. Run **Live Monitoring (Sim)** or log a reading from **Failure Prediction**."
    )
    st.stop()

hist_df = pd.DataFrame(history_rows)
if health_filter != "All":
    hist_df = hist_df[hist_df["health_status"] == health_filter]
if source_filter == "Simulated Stream Only":
    hist_df = hist_df[hist_df["is_simulated"] == 1]
elif source_filter == "Manual / Batch Only":
    hist_df = hist_df[hist_df["is_simulated"] == 0]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Filtered Records", f"{len(hist_df):,}", "SQLite monitoring_history", tone="info")
with k2:
    anom_cnt = int((hist_df["is_anomaly"] == 1).sum()) if not hist_df.empty else 0
    render_kpi_card("Anomalies in View", str(anom_cnt), "Isolation Forest flagged", tone="warning" if anom_cnt else "normal")
with k3:
    crit_cnt = int((hist_df["health_status"] == "Critical").sum()) if not hist_df.empty else 0
    render_kpi_card("Critical Readings", str(crit_cnt), "Threshold or ML triggered", tone="critical" if crit_cnt else "normal")
with k4:
    avg_prob = float(hist_df["failure_probability"].dropna().mean()) if not hist_df.empty and hist_df["failure_probability"].notna().any() else 0.0
    render_kpi_card("Avg Failure Prob.", f"{avg_prob*100:.1f}%", "Across filtered readings", tone="info")

if not hist_df.empty:
    st.plotly_chart(plot_monitoring_telemetry(hist_df), width="stretch")

    c_left, c_right = st.columns(2)
    with c_left:
        status_counts = hist_df["health_status"].value_counts().reset_index()
        status_counts.columns = ["Health Status", "Count"]
        fig_bar = px.bar(
            status_counts,
            x="Health Status",
            y="Count",
            color="Health Status",
            color_discrete_map={"Normal": "#22c55e", "Warning": "#f59e0b", "Critical": "#ef4444"},
            title="Health Status Breakdown in Filtered History",
        )
        fig_bar.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)")
        st.plotly_chart(fig_bar, width="stretch")

    with c_right:
        fig_scatter = px.scatter(
            hist_df,
            x="tool_wear_min",
            y="failure_probability",
            color="health_status",
            color_discrete_map={"Normal": "#22c55e", "Warning": "#f59e0b", "Critical": "#ef4444"},
            hover_data=["equipment_code", "torque_nm", "anomaly_index"],
            title="Tool Wear vs Predicted Failure Probability",
        )
        fig_scatter.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)")
        st.plotly_chart(fig_scatter, width="stretch")

    st.subheader("Monitoring Records Table")
    cols = [
        "id",
        "timestamp",
        "equipment_code",
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "is_anomaly",
        "anomaly_index",
        "failure_probability",
        "health_status",
        "is_simulated",
    ]
    st.dataframe(hist_df[cols], width="stretch", hide_index=True)

st.markdown("---")
st.subheader("Recorded Anomaly Snapshots (SQLite `anomaly_records`)")
if anomaly_rows:
    parsed = []
    for r in anomaly_rows:
        snap = {}
        try:
            snap = json.loads(r["sensor_snapshot_json"])
        except Exception:
            pass
        parsed.append(
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "equipment_code": r["equipment_code"],
                "decision_score": r["decision_score"],
                "anomaly_index": r["anomaly_index"],
                "torque_nm": snap.get("Torque [Nm]"),
                "rpm": snap.get("Rotational speed [rpm]"),
                "tool_wear_min": snap.get("Tool wear [min]"),
                "notes": r["notes"],
            }
        )
    st.dataframe(pd.DataFrame(parsed), width="stretch", hide_index=True)
else:
    st.info("No anomaly snapshots recorded for this filter.")

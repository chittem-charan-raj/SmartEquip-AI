"""Page 3: Simulated Live Sensor Monitoring."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import plot_monitoring_telemetry  # noqa: E402
from dashboard.components.theme import (  # noqa: E402
    render_banner,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)
from equipment_profiles.profile_manager import load_all_profiles  # noqa: E402
from src.database import clear_monitoring_history, get_monitoring_history, list_equipment  # noqa: E402
from src.simulator import load_simulation_stream, step_simulated_reading  # noqa: E402

render_page_header(
    "Simulated Live Sensor Monitoring",
    "Dataset-driven real-time monitoring simulator using historical AI4I 2020 sensor records.",
)

render_banner(
    "SIMULATION NOTICE: Readings on this page are replayed from data/raw/ai4i2020.csv to simulate incoming telemetry. "
    "This is NOT connected to live physical hardware, PLCs, or SCADA sensors.",
    tone="warning",
)

if "sim_running" not in st.session_state:
    st.session_state["sim_running"] = False
if "sim_index" not in st.session_state:
    st.session_state["sim_index"] = 0
if "sim_last_result" not in st.session_state:
    st.session_state["sim_last_result"] = None

equipment_list = list_equipment()
profiles = load_all_profiles()

if not equipment_list:
    st.warning("No equipment units registered. Add one in Equipment Management first.")
    st.stop()

eq_map = {f"{e['equipment_code']} — {e['name']} ({e['profile_id']})": e for e in equipment_list}
selected_label = st.selectbox("Select Equipment Unit to Monitor", list(eq_map.keys()))
selected_eq = eq_map[selected_label]
selected_profile = profiles[selected_eq["profile_id"]]

if not selected_profile.get("ml_supported", False):
    st.session_state["sim_running"] = False
    st.error(
        f"Simulated AI4I live monitoring is disabled for '{selected_profile['display_name']}'. "
        f"{selected_profile.get('unsupported_reason')}"
    )
    st.info("Switch to an `industrial_machines` unit (e.g., CNC-MILL-01, LATHE-HVY-02, MILL-STD-03) to run AI4I telemetry simulation.")
    st.stop()

c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
with c_ctrl1:
    scenario = st.selectbox(
        "Simulation Stream Scenario",
        ["Mixed Stream (15% Fault Cases)", "Mostly Normal Stream (3% Fault Cases)", "Sequential Dataset Order"],
    )
with c_ctrl2:
    interval_sec = st.slider("Update Interval (seconds)", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
with c_ctrl3:
    machine_filter = selected_eq["machine_type"] if selected_eq["machine_type"] in {"L", "M", "H"} else None
    st.metric("Assigned AI4I Type Filter", machine_filter or "All (L/M/H)")

ratio_map = {
    "Mixed Stream (15% Fault Cases)": 0.15,
    "Mostly Normal Stream (3% Fault Cases)": 0.03,
    "Sequential Dataset Order": None,
}


@st.cache_data(show_spinner=False)
def _cached_stream(m_type: str | None, ratio: float | None) -> pd.DataFrame:
    return load_simulation_stream(machine_type=m_type, include_failures_ratio=ratio)


stream_df = _cached_stream(machine_filter, ratio_map[scenario])

btn1, btn2, btn3, btn4 = st.columns(4)
with btn1:
    if st.button("▶ Start Simulation", type="primary", width="stretch", disabled=st.session_state["sim_running"]):
        st.session_state["sim_running"] = True
        st.rerun()
with btn2:
    if st.button("⏹ Stop Simulation", width="stretch", disabled=not st.session_state["sim_running"]):
        st.session_state["sim_running"] = False
        st.rerun()
with btn3:
    step_once = st.button("⏭ Step Single Reading", width="stretch", disabled=st.session_state["sim_running"])
with btn4:
    if st.button("🗑 Clear Unit History", width="stretch"):
        st.session_state["sim_running"] = False
        clear_monitoring_history(int(selected_eq["id"]))
        st.session_state["sim_last_result"] = None
        st.success("Cleared monitoring history for selected unit.")
        st.rerun()

if st.session_state["sim_running"] or step_once:
    idx = st.session_state["sim_index"] % len(stream_df)
    row_series = stream_df.iloc[idx]
    result = step_simulated_reading(selected_eq, row_series)
    st.session_state["sim_last_result"] = result
    st.session_state["sim_index"] = (idx + 1) % len(stream_df)

last_res = st.session_state.get("sim_last_result")
if last_res:
    st.markdown("### Current Simulated Reading")
    s_vals = last_res["sensor_values"]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        tone = "critical" if last_res["health_status"] == "Critical" else ("warning" if last_res["health_status"] == "Warning" else "normal")
        render_kpi_card("Health Status", last_res["health_status"], "Rule + ML assessment", tone=tone)
    with k2:
        render_kpi_card(
            "Failure Probability",
            f"{last_res['failure_probability']*100:.1f}%",
            last_res["prediction_label"],
            tone="critical" if last_res["predicted_failure"] else "normal",
        )
    with k3:
        render_kpi_card(
            "Anomaly Status",
            last_res["anomaly_label"],
            f"Index: {last_res['anomaly_index']:.3f} (Score: {last_res['decision_score']:.3f})",
            tone="warning" if last_res["is_anomaly"] else "normal",
        )
    with k4:
        render_kpi_card("Torque / Speed", f"{s_vals['Torque [Nm]']:.1f} Nm", f"{s_vals['Rotational speed [rpm]']:.0f} rpm", tone="info")
    with k5:
        render_kpi_card("Tool Wear / Temp Diff", f"{s_vals['Tool wear [min]']:.0f} min", f"ΔT = {s_vals['Temp_diff_K']:.1f} K", tone="info")

    st.markdown(
        f"**Assessment Basis:** {status_badge_html(last_res['health_status'])} &nbsp; {last_res['basis_summary']}",
        unsafe_allow_html=True,
    )
    for reason in last_res["health_reasons"]:
        st.markdown(f"- {reason}")

st.markdown("---")
st.subheader(f"Historical Telemetry Log — {selected_eq['equipment_code']}")
history_rows = get_monitoring_history(equipment_id=int(selected_eq["id"]), limit=100)
if history_rows:
    hist_df = pd.DataFrame(history_rows)
    st.plotly_chart(plot_monitoring_telemetry(hist_df), width="stretch")
    display_cols = [
        "timestamp",
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "is_anomaly",
        "anomaly_index",
        "failure_probability",
        "health_status",
    ]
    st.dataframe(hist_df[display_cols].head(20), width="stretch", hide_index=True)
else:
    st.info("No readings logged for this unit yet. Click **Step Single Reading** or **Start Simulation**.")

if st.session_state["sim_running"]:
    time.sleep(interval_sec)
    st.rerun()

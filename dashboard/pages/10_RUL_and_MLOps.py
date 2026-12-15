import pandas as pd
import streamlit as st
from dashboard.components.theme import inject_theme, render_header, render_kpi_card
from src.rul_model import estimate_remaining_useful_life
from src.drift_monitor import evaluate_feature_drift
from src.rbac import list_audit_events, record_audit_event
from src.data_loader import load_dataset
from src.preprocessing import RAW_NUMERIC_FEATURES
from src.database import list_monitoring_history

inject_theme()
render_header(
    "RUL Forecasting, Sensor Drift & RBAC Audit",
    "Continuous Remaining Useful Life (RUL) scheduling, covariate shift monitoring (PSI & KS-test), and role-scoped governance.",
)

active_role = st.sidebar.selectbox("Active RBAC Role", ["Reliability Engineer", "Operator", "Admin"])
actor_name = st.sidebar.text_input("Operator / Engineer ID", value="charan.chittem")

tab_rul, tab_drift, tab_rbac = st.tabs([
    "Remaining Useful Life (RUL)",
    "Live Sensor Drift (PSI & KS-Test)",
    "RBAC Governance & Audit Trail",
])

with tab_rul:
    col1, col2, col3 = st.columns(3)
    with col1:
        prof = st.selectbox("Equipment Profile", ["industrial_machines", "bearing_systems", "hydraulic_systems"])
        prob = st.slider("Current ML Failure Probability", 0.0, 0.99, 0.68, 0.01)
    with col2:
        if prof == "industrial_machines":
            wear = st.number_input("Tool wear [min]", 0.0, 300.0, 210.0)
            torque = st.number_input("Torque [Nm]", 5.0, 100.0, 62.0)
            feats = {"Tool wear [min]": wear, "Torque [Nm]": torque, "Rotational speed [rpm]": 1320.0, "Air temperature [K]": 303.5, "Process temperature [K]": 311.8}
        elif prof == "bearing_systems":
            rms = st.number_input("RMS vibration [mm/s]", 0.5, 15.0, 6.4)
            kurt = st.number_input("Kurtosis", 1.5, 15.0, 6.8)
            feats = {"RMS vibration [mm/s]": rms, "Kurtosis": kurt, "Bearing housing temperature [K]": 334.0}
        else:
            cooler = st.number_input("Cooler_efficiency_pct", 10.0, 100.0, 48.0)
            valve = st.number_input("Valve_condition_pct", 10.0, 100.0, 74.0)
            feats = {"Cooler_efficiency_pct": cooler, "Valve_condition_pct": valve, "Internal_pump_leakage_idx": 0.9, "Accumulator_pressure_bar": 102.0}
    with col3:
        est = estimate_remaining_useful_life(prof, feats, prob)
        render_kpi_card("Estimated RUL", f"{est.estimated_rul_hours} hrs", est.maintenance_window, tone="critical" if est.estimated_rul_hours <= 12 else "warning")
        st.info(f"**Health Index:** `{est.health_index_pct}%` | **Degradation Rate:** `{est.degradation_rate_per_hour}x`\n\n**Recommended Action:** {est.recommended_action}")

with tab_drift:
    st.subheader("Covariate Shift Detection (Training Baseline vs Live SQLite Telemetry)")
    base_df = load_dataset()
    history = list_monitoring_history(limit=250)
    live_rows = [h["sensor_payload"] for h in history if h.get("sensor_payload") and "Torque [Nm]" in h["sensor_payload"]]
    if len(live_rows) >= 5:
        live_df = pd.DataFrame(live_rows)
        source_lbl = f"Live SQLite Telemetry ({len(live_df)} readings)"
    else:
        live_df = base_df.sample(150, random_state=42).copy()
        live_df["Torque [Nm]"] = live_df["Torque [Nm]"] * 1.12
        source_lbl = "Simulated Shift Probe (150 samples)"

    drift_res = evaluate_feature_drift(base_df, live_df, RAW_NUMERIC_FEATURES)
    st.caption(f"Evaluation Window: **{source_lbl}** ? Overall Status: **{drift_res['overall_status']}**")
    st.dataframe(pd.DataFrame(drift_res["feature_reports"]), use_container_width=True)

with tab_rbac:
    st.subheader("Role-Based Access Control & Immutable Audit Log")
    action_type = st.selectbox("Governance Action", ["THRESHOLD_CALIBRATION", "MODEL_PROMOTION", "ALERT_ESCALATION_POLICY"])
    target_asset = st.text_input("Target Equipment / Model", value="MILL-STD-03")
    notes = st.text_input("Justification Notes", value="Updated warning threshold after bearing inspection")

    if st.button("Execute & Log Governance Action"):
        if active_role == "Operator":
            st.error("Access Denied (HTTP 403): 'Operator' role cannot modify thresholds or promote models. Switch to 'Reliability Engineer'.")
        else:
            record_audit_event(actor=actor_name, role=active_role, action=action_type, target=target_asset, details=notes)
            st.success(f"Logged `{action_type}` on `{target_asset}` as `{active_role}`.")

    logs = list_audit_events(limit=25)
    if logs:
        st.dataframe(pd.DataFrame(logs), use_container_width=True)

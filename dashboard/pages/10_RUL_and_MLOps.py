from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.theme import load_model_metadata, render_page_header  # noqa: E402
from pathlib import Path as _Path
from src.preprocessing import NUMERIC_SENSOR_COLUMNS
from src.database import get_monitoring_history
from src.drift_monitor import evaluate_feature_drift
from src.rbac import list_audit_events, record_audit_event
from src.rul_model import estimate_remaining_useful_life
from src.model_retrainer import retrain_candidate_classifier

st.title("Remaining Useful Life (RUL) & MLOps Governance")
st.caption("Prognostic RUL horizon forecasting, covariate sensor drift monitoring (PSI & KS-test), and RBAC audit trails.")

active_role = st.session_state.get("rbac_role", "Reliability Engineer")
actor_name = st.session_state.get("rbac_actor", "charan")

tab_rul, tab_drift, tab_rbac = st.tabs([
    "Remaining Useful Life (RUL)",
    "Live Sensor Drift (PSI & KS)",
    "RBAC Governance & Audit Log",
])

with tab_rul:
    st.subheader("Prognostic RUL & Maintenance Window Estimator")

    st.divider()
    st.subheader("Maintenance Cost & Downtime ROI Simulator")
    r1, r2 = st.columns(2)
    planned_cost = r1.number_input("Planned Maintenance Cost (?)", min_value=1000, max_value=500000, value=18000, step=1000)
    unplanned_cost = r2.number_input("Unplanned Breakdown + Downtime Loss (?)", min_value=5000, max_value=2000000, value=145000, step=5000)
    expected_unplanned_risk = round(float(fail_prob) * unplanned_cost, 2)
    net_savings = round(max(expected_unplanned_risk - planned_cost, 0.0), 2)
    roi_multiple = round(unplanned_cost / max(planned_cost, 1), 1)
    m1, m2, m3 = st.columns(3)
    m1.metric("Expected Unplanned Risk Exposure", f"?{expected_unplanned_risk:,.0f}")
    m2.metric("Net Preventive Savings", f"?{net_savings:,.0f}", delta=f"{roi_multiple}x cost avoidance")
    m3.metric("Recommended Action", "Schedule Window Now" if float(fail_prob) >= 0.35 or res["estimated_rul_hours"] < 24 else "Continue Monitoring")
    profile = st.selectbox(
        "Equipment Profile",
        ["industrial_machines", "bearing_systems", "hydraulic_systems"],
        key="rul_profile",
    )

    c1, c2, c3 = st.columns(3)
    if profile == "industrial_machines":
        tool_wear = c1.number_input("Tool wear [min]", 0.0, 300.0, 85.0, 5.0)
        torque = c2.number_input("Torque [Nm]", 5.0, 90.0, 42.0, 1.0)
        rpm = c3.number_input("Rotational speed [rpm]", 1000.0, 3000.0, 1520.0, 10.0)
        air_t = c1.number_input("Air temperature [K]", 290.0, 315.0, 300.1, 0.2)
        proc_t = c2.number_input("Process temperature [K]", 300.0, 325.0, 310.0, 0.2)
        fail_prob = c3.slider("Model Failure Probability", 0.0, 1.0, 0.18, 0.01)
        sensors = {
            "Tool wear [min]": tool_wear,
            "Torque [Nm]": torque,
            "Rotational speed [rpm]": rpm,
            "Air temperature [K]": air_t,
            "Process temperature [K]": proc_t,
        }
    elif profile == "bearing_systems":
        rms_v = c1.number_input("RMS vibration [mm/s]", 0.0, 25.0, 1.4, 0.1)
        kurt = c2.number_input("Kurtosis", 1.0, 20.0, 2.9, 0.1)
        temp_k = c3.number_input("Bearing housing temperature [K]", 280.0, 390.0, 312.0, 0.5)
        fail_prob = c1.slider("Model Failure Probability", 0.0, 1.0, 0.22, 0.01)
        sensors = {
            "RMS vibration [mm/s]": rms_v,
            "Kurtosis": kurt,
            "Bearing housing temperature [K]": temp_k,
        }
    else:
        ps1 = c1.number_input("Main pressure PS1 [bar]", 100.0, 220.0, 161.0, 0.5)
        ps2 = c2.number_input("Pump pressure PS2 [bar]", 60.0, 180.0, 109.6, 0.5)
        ce = c3.number_input("Cooling efficiency CE [%]", 5.0, 70.0, 47.6, 0.5)
        vs1 = c1.number_input("Pump vibration VS1 [mm/s]", 0.0, 5.0, 0.55, 0.02)
        fail_prob = c2.slider("Model Failure Probability", 0.0, 1.0, 0.11, 0.01)
        sensors = {
            "Main pressure PS1 [bar]": ps1,
            "Pump pressure PS2 [bar]": ps2,
            "Cooling efficiency CE [%]": ce,
            "Pump vibration VS1 [mm/s]": vs1,
        }

    est = estimate_remaining_useful_life(profile, sensors, failure_probability=fail_prob)
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated RUL", f"{est.estimated_rul_hours:.1f} hrs")
    m2.metric("Health Index", f"{est.health_index_pct:.1f}%")
    m3.metric("Maintenance Window", est.maintenance_window)

with tab_drift:
    st.subheader("Covariate Shift Detection (Training Baseline vs Live SQLite Telemetry)")
    base_df = pd.read_csv(next(_Path("data/raw").glob("*.csv")))
    history = get_monitoring_history(limit=250)
    col_map = {
        "air_temp_k": "Air temperature [K]",
        "process_temp_k": "Process temperature [K]",
        "rotational_speed_rpm": "Rotational speed [rpm]",
        "torque_nm": "Torque [Nm]",
        "tool_wear_min": "Tool wear [min]",
    }
    live_rows = []
    for h in history:
        src = h.get("sensor_payload") if isinstance(h.get("sensor_payload"), dict) else h
        if "Torque [Nm]" in src:
            live_rows.append(src)
        elif "torque_nm" in src:
            live_rows.append({col_map[k]: src[k] for k in col_map if k in src})
    if len(live_rows) >= 5:
        live_df = pd.DataFrame(live_rows)
        source_lbl = f"Live SQLite Telemetry ({len(live_df)} readings)"
    else:
        live_df = base_df.sample(150, random_state=42).copy()
        live_df["Torque [Nm]"] = live_df["Torque [Nm]"] * 1.12
        source_lbl = "Simulated Shift Probe (150 samples)"

    drift_res = evaluate_feature_drift(base_df, live_df, NUMERIC_SENSOR_COLUMNS)
    st.caption(f"Evaluation Window: **{source_lbl}** ? Overall Status: **{drift_res['overall_status']}**")
    st.dataframe(pd.DataFrame(drift_res["feature_reports"]), use_container_width=True)

with tab_rbac:
    st.subheader("Role-Based Access Control & Immutable Audit Log")
    st.info(f"Current Session Role: **{active_role}** | Actor: **{actor_name}**")
    action_type = st.selectbox("Governance Action", ["THRESHOLD_CALIBRATION", "MODEL_PROMOTION", "ALERT_ESCALATION_POLICY"])
    target_asset = st.text_input("Target Equipment / Model", value="MILL-STD-03")
    notes = st.text_input("Justification Notes", value="Updated warning threshold after bearing inspection")

    if st.button("Execute & Log Governance Action"):
        if active_role == "Operator":
            st.error("Access Denied (HTTP 403): 'Operator' role cannot modify thresholds or promote models. Switch to 'Reliability Engineer' in the sidebar.")
        else:
            record_audit_event(actor=actor_name, role=active_role, action=action_type, target=target_asset, details=notes)
            st.success(f"Logged `{action_type}` on `{target_asset}` as `{active_role}`.")

    logs = list_audit_events(limit=25)
    if logs:
        st.dataframe(pd.DataFrame(logs), use_container_width=True)

st.divider()
st.subheader("Leakage-Free Verification & Real-World Physical Validation")
col_l, col_r = st.columns(2)

with col_l:
    st.markdown("**1. Data Leakage & Split Hygiene Audit**")
    from src.leakage_audit import run_leakage_audit
    _audit = run_leakage_audit()
    if _audit["passed"]:
        st.success(f"Status: {_audit['status']}")
    else:
        st.error(f"Status: {_audit['status']}")
    st.dataframe(_audit["checks"], width="stretch")

with col_r:
    st.markdown("**2. Real-World Degradation Monotonicity & Physics Check**")
    from src.real_world_validation import run_real_world_stress_validation
    _stress = run_real_world_stress_validation()
    if _stress["monotonic_escalation_verified"]:
        st.success(_stress["status"])
    else:
        st.warning(_stress["status"])
    st.dataframe(_stress["regime_results"], width="stretch")

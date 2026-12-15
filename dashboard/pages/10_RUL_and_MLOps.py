"""Page 10: Remaining Useful Life (RUL), Drift Monitoring, Closed-Loop Retraining & RBAC Governance."""

from __future__ import annotations

import dataclasses
import inspect
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import get_audit_logs, get_monitoring_history, log_audit_event
from src.drift_monitor import evaluate_feature_drift
from src.leakage_audit import run_leakage_audit
from src.model_retrainer import retrain_candidate_classifier, rollback_to_previous_model
from src.rbac import can_perform_action
from src.real_world_validation import run_real_world_stress_validation
from src.rul_model import estimate_remaining_useful_life


def _to_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "__dict__"):
        return vars(obj)
    return {"value": obj}


st.title("Remaining Useful Life (RUL) & MLOps Governance")
st.caption("Prognostic RUL horizon forecasting, cost/ROI optimization, covariate sensor drift monitoring (PSI & KS-test), closed-loop retraining, and RBAC audit trails.")

role = st.session_state.get("rbac_role", "Reliability Engineer")
actor = st.session_state.get("rbac_actor", "lead_engineer")

raw_csv = next(Path("data/raw").glob("*.csv"))
base_df = pd.read_csv(raw_csv)
history_rows = get_monitoring_history(limit=250)
live_df = pd.DataFrame(history_rows) if history_rows else pd.DataFrame()

tab_rul, tab_drift, tab_rbac = st.tabs([
    "Remaining Useful Life (RUL)",
    "Live Sensor Drift (PSI & KS)",
    "RBAC Governance & Audit Log",
])

with tab_rul:
    st.subheader("Prognostic RUL & Maintenance Window Estimator")
    profile = st.selectbox(
        "Equipment Profile",
        ["industrial_machines", "bearing_vibration", "hydraulic_systems"],
        index=0,
    )

    c1, c2, c3 = st.columns(3)
    tool_wear = c1.number_input("Tool wear [min]", min_value=0.0, max_value=400.0, value=85.0, step=5.0)
    torque = c2.number_input("Torque [Nm]", min_value=5.0, max_value=120.0, value=44.0, step=1.0)
    rpm = c3.number_input("Rotational speed [rpm]", min_value=500.0, max_value=4000.0, value=1520.0, step=10.0)

    c4, c5, c6 = st.columns(3)
    air_temp = c4.number_input("Air temperature [K]", min_value=280.0, max_value=330.0, value=300.1, step=0.1)
    proc_temp = c5.number_input("Process temperature [K]", min_value=290.0, max_value=340.0, value=310.0, step=0.1)
    fail_prob = c6.slider("Model Failure Probability", min_value=0.0, max_value=1.0, value=0.18, step=0.01)

    sensor_payload = {
        "Tool wear [min]": float(tool_wear),
        "Torque [Nm]": float(torque),
        "Rotational speed [rpm]": float(rpm),
        "Air temperature [K]": float(air_temp),
        "Process temperature [K]": float(proc_temp),
    }

    rul_params = inspect.signature(estimate_remaining_useful_life).parameters
    rul_kwargs: dict[str, Any] = {}
    for k in rul_params:
        if "prob" in k:
            rul_kwargs[k] = float(fail_prob)
        elif "sensor" in k or "reading" in k or "feature" in k:
            rul_kwargs[k] = sensor_payload
        elif "type" in k or "profile" in k or "equip" in k:
            rul_kwargs[k] = profile
        elif "wear" in k:
            rul_kwargs[k] = float(tool_wear)

    raw_res = estimate_remaining_useful_life(**rul_kwargs) if rul_kwargs else estimate_remaining_useful_life(float(fail_prob), sensor_payload)
    res_dict = _to_dict(raw_res)

    est_rul = float(res_dict.get("estimated_rul_hours", res_dict.get("rul_hours", 48.0)))
    health_idx = float(res_dict.get("health_index_pct", res_dict.get("health_index", round((1.0 - float(fail_prob)) * 100.0, 1))))
    maint_win = str(res_dict.get("maintenance_window", res_dict.get("recommended_window", "Routine Cycle (> 48 hrs)")))

    k1, k2, k3 = st.columns(3)
    k1.metric("Estimated RUL", f"{est_rul:.1f} hrs")
    k2.metric("Health Index", f"{health_idx:.1f}%")
    k3.metric("Maintenance Window", maint_win)

    st.divider()
    st.subheader("Maintenance Cost & Downtime ROI Simulator")
    r1, r2 = st.columns(2)
    planned_cost = r1.number_input("Planned Maintenance Cost (₹)", min_value=1000, max_value=500000, value=18000, step=1000)
    unplanned_cost = r2.number_input("Unplanned Breakdown + Downtime Loss (₹)", min_value=5000, max_value=2000000, value=145000, step=5000)

    expected_unplanned_risk = round(float(fail_prob) * unplanned_cost, 2)
    net_savings = round(max(expected_unplanned_risk - planned_cost, 0.0), 2)
    roi_multiple = round(unplanned_cost / max(planned_cost, 1), 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Expected Unplanned Risk Exposure", f"₹{expected_unplanned_risk:,.0f}")
    m2.metric("Net Preventive Savings", f"₹{net_savings:,.0f}", delta=f"{roi_multiple}x cost avoidance")
    m3.metric(
        "Recommended Action",
        "Schedule Window Now" if float(fail_prob) >= 0.35 or est_rul < 24.0 else "Continue Monitoring",
    )

with tab_drift:
    st.subheader("Covariate Sensor Drift Monitor (PSI & Two-Sample KS-Test)")
    rename_map = {
        "air_temp_k": "Air temperature [K]",
        "process_temp_k": "Process temperature [K]",
        "rotational_speed_rpm": "Rotational speed [rpm]",
        "torque_nm": "Torque [Nm]",
        "tool_wear_min": "Tool wear [min]",
    }
    feature_cols = list(rename_map.values())

    usable_live = pd.DataFrame()
    if not live_df.empty and set(rename_map.keys()).issubset(live_df.columns):
        usable_live = live_df[list(rename_map.keys())].rename(columns=rename_map).dropna()

    if len(usable_live) >= 5:
        eval_df = usable_live
        st.info(f"Evaluation Window: Live SQLite Telemetry ({len(eval_df)} readings)")
    else:
        eval_df = base_df[feature_cols].sample(n=min(150, len(base_df)), random_state=42).copy()
        eval_df["Torque [Nm]"] = eval_df["Torque [Nm]"] * 1.08
        st.info(f"Evaluation Window: Simulated Shift Probe ({len(eval_df)} samples — run Live Monitoring steps to switch to live telemetry)")

    d_params = list(inspect.signature(evaluate_feature_drift).parameters.keys())
    if len(d_params) >= 3:
        raw_drift = evaluate_feature_drift(base_df[feature_cols], eval_df[feature_cols], feature_cols)
    else:
        raw_drift = evaluate_feature_drift(base_df[feature_cols], eval_df[feature_cols])

    drift_dict = _to_dict(raw_drift)
    st.metric("Overall Drift Status", str(drift_dict.get("overall_status", drift_dict.get("status", "Monitored"))))
    drift_rows = drift_dict.get("features", drift_dict.get("feature_results", []))
    if drift_rows:
        st.dataframe(pd.DataFrame([_to_dict(r) for r in drift_rows]), width="stretch")

    st.divider()
    st.subheader("Closed-Loop Drift Remediation & Candidate Retraining")
    st.caption("Train a candidate Random Forest classifier combining baseline data with live telemetry, gated by RBAC.")
    promote_chk = st.checkbox("Promote candidate artifact to active staging upon validation", value=True)
    if st.button("Retrain Candidate Model on Live Window"):
        if not can_perform_action(role, "MODEL_PROMOTION"):
            st.error(f"Access Denied: Role '{role}' cannot trigger model retraining or promotion.")
        else:
            with st.spinner("Training & validating candidate Random Forest classifier..."):
                raw_report = retrain_candidate_classifier(base_df, eval_df, promote=promote_chk)
                report = _to_dict(raw_report)
                t_rows = report.get("training_rows", len(base_df))
                v_f1 = report.get("validation_f1", "N/A")
                v_auc = report.get("validation_roc_auc", "N/A")
                log_audit_event(
                    actor=actor,
                    role=role,
                    action="MODEL_PROMOTION" if promote_chk else "MODEL_RETRAIN_EVAL",
                    target="rf_industrial_classifier",
                    details=f"Rows={t_rows}, Val_F1={v_f1}, Val_AUC={v_auc}",
                )
            st.write(f"**Gate Decision:** {report.get('gate_reason', 'Evaluated')}")
            comp_df = pd.DataFrame([
                {"Model": "Baseline (Champion)", **report.get("baseline_metrics", {})},
                {"Model": "Candidate (Challenger)", **report.get("candidate_metrics", {})},
            ])
            st.dataframe(comp_df, width="stretch")
            if report.get("promoted"):
                st.success(f"Promoted Candidate ({t_rows} rows) | F1: {v_f1} | ROC-AUC: {v_auc}")
            else:
                st.warning(f"Candidate NOT promoted | F1: {v_f1} | ROC-AUC: {v_auc}")

    if st.button("Rollback to Previous Champion Model"):
        if not can_perform_action(role, "MODEL_PROMOTION"):
            st.error(f"Access Denied: Role '{role}' cannot execute model rollback.")
        else:
            rb = rollback_to_previous_model()
            if rb.get("rolled_back"):
                log_audit_event(
                    actor=actor,
                    role=role,
                    action="MODEL_ROLLBACK",
                    target="rf_industrial_classifier",
                    details=f"Restored {rb['restored_from']}",
                )
                st.success(f"Rolled back active model to {rb['restored_from']}")
            else:
                st.info(rb.get("reason", "No backup available."))

with tab_rbac:
    st.subheader("Role-Based Access Control (RBAC) & Governance Audit Log")
    st.write(f"**Current Session Actor:** {actor} | **Active Role:** {role}")

    g1, g2 = st.columns(2)
    action_choice = g1.selectbox(
        "Governance Action",
        ["THRESHOLD_UPDATE", "MODEL_PROMOTION", "ALERT_ACKNOWLEDGEMENT", "REPORT_EXPORT"],
    )
    target_asset = g2.text_input("Target Asset / Artifact", value="CNC-MILL-01")
    notes = st.text_input("Governance Justification", value="Verified operational threshold calibration")

    if st.button("Execute & Log Governance Action"):
        if not can_perform_action(role, action_choice):
            st.error(f"Access Denied: Role '{role}' is not permitted to perform '{action_choice}'.")
        else:
            log_audit_event(actor=actor, role=role, action=action_choice, target=target_asset, details=notes)
            st.success(f"Logged '{action_choice}' on '{target_asset}' by {actor} ({role}).")

    logs = get_audit_logs(limit=50)
    if logs:
        st.dataframe(pd.DataFrame(logs), width="stretch")
    else:
        st.info("No governance audit events recorded yet.")

st.divider()
st.subheader("Leakage-Free Verification & Real-World Physical Validation")
col_l, col_r = st.columns(2)

with col_l:
    st.markdown("**1. Data Leakage & Split Hygiene Audit**")
    _audit = run_leakage_audit()
    if _audit["passed"]:
        st.success(f"Status: {_audit['status']}")
    else:
        st.error(f"Status: {_audit['status']}")
    st.dataframe(pd.DataFrame(_audit["checks"]), width="stretch")

with col_r:
    st.markdown("**2. Real-World Degradation Monotonicity & Physics Check**")
    _stress = run_real_world_stress_validation()
    if _stress["monotonic_escalation_verified"]:
        st.success(_stress["status"])
    else:
        st.warning(_stress["status"])
    st.dataframe(pd.DataFrame(_stress["regime_results"]), width="stretch")

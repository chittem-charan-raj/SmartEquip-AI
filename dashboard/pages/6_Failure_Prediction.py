"""Page 6: Random Forest Machine Failure Prediction, Root-Cause Diagnosis & Model Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import (  # noqa: E402
    plot_confusion_matrix,
    plot_feature_importances,
    plot_roc_and_pr_curves,
)
from dashboard.components.theme import (  # noqa: E402
    load_model_metadata,
    render_banner,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)
from equipment_profiles.profile_manager import load_all_profiles  # noqa: E402
from src.alert_manager import process_assessment_alerts  # noqa: E402
from src.anomaly_detection import load_anomaly_model, score_anomalies  # noqa: E402
from src.bearing_model import (  # noqa: E402
    BEARING_RAW_FEATURES,
    generate_bearing_dataset,
    load_bearing_artifacts,
    score_bearing_readings,
    validate_bearing_dataframe,
)
from src.config import RAW_DATASET_PATH, SAMPLE_DATASET_PATH  # noqa: E402
from src.data_loader import load_csv, validate_dataset  # noqa: E402
from src.database import get_all_settings, insert_monitoring_record, list_equipment  # noqa: E402
from src.failure_prediction import (  # noqa: E402
    diagnose_single_fault,
    explain_single_prediction,
    load_failure_model,
    load_fault_diagnosis_model,
    predict_failures,
    predict_fault_diagnosis,
)
from src.health_assessment import assess_equipment_health  # noqa: E402
from src.hydraulic_model import (  # noqa: E402
    HYDRAULIC_RAW_FEATURES,
    load_hydraulic_artifacts,
    load_or_build_hydraulic_dataset,
    score_hydraulic_readings,
    validate_hydraulic_dataframe,
)
from src.preprocessing import extract_feature_names, load_preprocessor, transform_for_inference  # noqa: E402


def _plot_local_contributions(contributors: list[dict]) -> px.bar:
    """Render a horizontal bar chart of top local tree-path feature contributions."""
    contrib_df = pd.DataFrame(contributors).copy()
    contrib_df["Direction"] = contrib_df["contribution"].apply(
        lambda val: "Increases Risk (+)" if val >= 0 else "Lowers Risk (-)"
    )
    contrib_df["label"] = contrib_df.apply(
        lambda r: f"{r['feature']} (={r['value']:.2f})", axis=1
    )
    contrib_df = contrib_df.sort_values("contribution", key=lambda s: s.abs(), ascending=True)

    fig = px.bar(
        contrib_df,
        x="contribution",
        y="label",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Increases Risk (+)": "#ef4444",
            "Lowers Risk (-)": "#22c55e",
        },
        text="contribution",
        title="Top 4 Local Feature Contributors (Tree-Path Probability Delta)",
    )
    fig.update_traces(texttemplate="%{text:+.4f}", textposition="outside")
    fig.add_vline(x=0.0, line_dash="dash", line_color="#94a3b8")
    fig.update_layout(
        xaxis_title="Contribution to Failure Probability",
        yaxis_title="",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=40, t=45, b=20),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5, title_text="Direction"),
    )
    return fig


render_page_header(
    "Machine Failure Prediction & Root-Cause Diagnosis",
    "Predict machine failure probability, inspect local feature explanations, diagnose probable fault modes, and review held-out test metrics.",
)

profiles = load_all_profiles()
equipment_list = list_equipment()
eq_map = {f"{e['equipment_code']} — {e['name']} ({e['profile_id']})": e for e in equipment_list}

selected_label = st.selectbox("Select Equipment Unit", list(eq_map.keys()))
selected_eq = eq_map[selected_label]
selected_profile = profiles[selected_eq["profile_id"]]
profile_id = selected_eq["profile_id"]

if not selected_profile.get("ml_supported", False):
    render_banner(
        f"ML Prediction Unavailable: {selected_profile.get('unsupported_reason')} "
        "SmartEquip AI refuses to extrapolate ML failure probabilities onto unsupported equipment categories.",
        tone="warning",
    )
    st.stop()

settings = get_all_settings()
default_threshold = float(settings.get("failure_prob_threshold", "0.50"))
prob_threshold = st.slider(
    "Failure Decision Threshold (Probability)",
    min_value=0.10,
    max_value=0.90,
    value=default_threshold,
    step=0.05,
)

tab_single, tab_batch, tab_eval = st.tabs(
    ["🎛 Single-Reading Prediction", "📂 Batch CSV Prediction", "📐 Model Evaluation & Leakage Guard"]
)

with tab_single:
    if profile_id == "industrial_machines":
        with st.form("single_failure_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                m_type = st.selectbox("Machine Quality Type", ["L", "M", "H"], index=1)
                air_temp = st.number_input("Air temperature [K]", 290.0, 315.0, 300.5, 0.1)
            with c2:
                proc_temp = st.number_input("Process temperature [K]", 300.0, 325.0, 310.2, 0.1)
                rpm = st.number_input("Rotational speed [rpm]", 1000.0, 3000.0, 1380.0, 10.0)
            with c3:
                torque = st.number_input("Torque [Nm]", 0.0, 90.0, 56.0, 0.5)
                wear = st.number_input("Tool wear [min]", 0.0, 260.0, 195.0, 1.0)
            save_to_db = st.checkbox("Log this prediction & health assessment to SQLite", value=True)
            run_pred = st.form_submit_button("Predict Failure & Assess Health", type="primary")

        if run_pred:
            row_df = pd.DataFrame(
                [
                    {
                        "Type": m_type,
                        "Air temperature [K]": air_temp,
                        "Process temperature [K]": proc_temp,
                        "Rotational speed [rpm]": rpm,
                        "Torque [Nm]": torque,
                        "Tool wear [min]": wear,
                    }
                ]
            )
            preprocessor = load_preprocessor()
            rf_model = load_failure_model()
            iso_model = load_anomaly_model()
            fault_model = load_fault_diagnosis_model()

            featured_df, X_mat, _ = transform_for_inference(row_df, preprocessor)
            feature_names = extract_feature_names(preprocessor)
            fail_res = predict_failures(rf_model, X_mat, threshold=prob_threshold).iloc[0]
            anom_res = score_anomalies(iso_model, X_mat).iloc[0]
            feat_row = featured_df.iloc[0]

            sensor_vals = {
                "Air temperature [K]": float(feat_row["Air temperature [K]"]),
                "Process temperature [K]": float(feat_row["Process temperature [K]"]),
                "Rotational speed [rpm]": float(feat_row["Rotational speed [rpm]"]),
                "Torque [Nm]": float(feat_row["Torque [Nm]"]),
                "Tool wear [min]": float(feat_row["Tool wear [min]"]),
                "Temp_diff_K": float(feat_row["Temp_diff_K"]),
                "Mechanical_power_W": float(feat_row["Mechanical_power_W"]),
                "Wear_torque_strain": float(feat_row["Wear_torque_strain"]),
                "Temp_ratio": float(feat_row["Temp_ratio"]),
            }
            fail_prob = float(fail_res["failure_probability"])
            top_contributors = explain_single_prediction(
                rf_model,
                X_mat,
                feature_names=feature_names,
                raw_feature_values=sensor_vals,
                top_k=4,
            )
            diagnosis = diagnose_single_fault(fault_model, X_mat) if fail_prob >= prob_threshold else None

            assessment = assess_equipment_health(
                sensor_values=sensor_vals,
                profile=selected_profile,
                failure_probability=fail_prob,
                anomaly_index=float(anom_res["anomaly_index"]),
                is_anomaly=bool(anom_res["is_anomaly"]),
                decision_score=float(anom_res["decision_score"]),
            )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Failure Probability",
                    f"{fail_prob*100:.2f}%",
                    f"Threshold: {prob_threshold:.2f} -> {fail_res['prediction_label']}",
                    tone="critical" if fail_res["predicted_failure"] else "normal",
                )
            with k2:
                tone = "critical" if assessment.status == "Critical" else ("warning" if assessment.status == "Warning" else "normal")
                render_kpi_card("Health Status", assessment.status, "Configurable threshold + ML", tone=tone)
            with k3:
                render_kpi_card(
                    "Anomaly Signal",
                    str(anom_res["anomaly_label"]),
                    f"Decision score: {anom_res['decision_score']:.4f}",
                    tone="warning" if anom_res["is_anomaly"] else "normal",
                )
            with k4:
                render_kpi_card(
                    "Engineered Metrics",
                    f"{feat_row['Mechanical_power_W']:.0f} W",
                    f"ΔT = {feat_row['Temp_diff_K']:.2f} K",
                    tone="info",
                )

            if diagnosis is not None:
                st.markdown(
                    f"**Probable Root-Cause Fault Mode:** {status_badge_html('Critical')} &nbsp; "
                    f"**{diagnosis['probable_fault_mode']}** "
                    f"(Confidence: `{diagnosis['confidence']*100:.1f}%`)",
                    unsafe_allow_html=True,
                )
                with st.expander("Root-Cause Class Probabilities"):
                    prob_rows = [
                        {"Fault Mode": mode, "Probability": f"{prob*100:.1f}%"}
                        for mode, prob in sorted(
                            diagnosis["class_probabilities"].items(),
                            key=lambda item: item[1],
                            reverse=True,
                        )
                    ]
                    st.dataframe(pd.DataFrame(prob_rows), width="stretch", hide_index=True)

            st.markdown(f"**Health Basis:** {status_badge_html(assessment.status)} &nbsp; {assessment.basis_summary}", unsafe_allow_html=True)
            for reason in assessment.reasons:
                st.markdown(f"- {reason}")

            st.markdown("---")
            st.subheader("Local Prediction Explainability")
            exp_left, exp_right = st.columns([1.3, 1.0])
            with exp_left:
                st.plotly_chart(_plot_local_contributions(top_contributors), width="stretch")
            with exp_right:
                st.markdown("**Top 4 Feature Drivers**")
                st.dataframe(pd.DataFrame(top_contributors), width="stretch", hide_index=True)

            if save_to_db:
                insert_monitoring_record(
                    int(selected_eq["id"]),
                    {
                        "air_temp_k": sensor_vals["Air temperature [K]"],
                        "process_temp_k": sensor_vals["Process temperature [K]"],
                        "rotational_speed_rpm": sensor_vals["Rotational speed [rpm]"],
                        "torque_nm": sensor_vals["Torque [Nm]"],
                        "tool_wear_min": sensor_vals["Tool wear [min]"],
                        "temp_diff_k": sensor_vals["Temp_diff_K"],
                        "mechanical_power_w": sensor_vals["Mechanical_power_W"],
                        "is_anomaly": bool(anom_res["is_anomaly"]),
                        "anomaly_index": float(anom_res["anomaly_index"]),
                        "decision_score": float(anom_res["decision_score"]),
                        "failure_probability": fail_prob,
                        "predicted_failure": int(fail_res["predicted_failure"]),
                        "health_status": assessment.status,
                        "assessment_basis": assessment.basis_summary,
                        "is_simulated": False,
                    },
                )
                process_assessment_alerts(
                    equipment=selected_eq,
                    assessment=assessment,
                    sensor_values={"Type": m_type, **sensor_vals},
                    is_anomaly=bool(anom_res["is_anomaly"]),
                    decision_score=float(anom_res["decision_score"]),
                    anomaly_index=float(anom_res["anomaly_index"]),
                    failure_probability=fail_prob,
                    is_simulated=False,
                    auto_generate=True,
                )
                st.success("Prediction and health assessment persisted to SQLite.")

    elif profile_id == "bearing_systems":
        with st.form("single_bearing_prediction_form"):
            b1, b2, b3 = st.columns(3)
            with b1:
                rms_vib = st.number_input("RMS vibration [mm/s]", 0.0, 25.0, 2.1, 0.1)
                p2p_acc = st.number_input("Peak-to-peak acceleration [g]", 0.0, 30.0, 2.0, 0.1)
            with b2:
                brg_temp = st.number_input("Bearing housing temperature [K]", 280.0, 390.0, 316.0, 0.5)
                shaft_rpm = st.number_input("Shaft speed [rpm]", 300.0, 6000.0, 1800.0, 25.0)
            with b3:
                kurtosis = st.number_input("Kurtosis", 1.0, 20.0, 3.1, 0.1)
            save_to_db = st.checkbox("Log this bearing assessment to SQLite", value=True)
            run_brg_pred = st.form_submit_button("Predict Bearing Health", type="primary")

        if run_brg_pred:
            row_df = pd.DataFrame(
                [
                    {
                        "RMS vibration [mm/s]": rms_vib,
                        "Peak-to-peak acceleration [g]": p2p_acc,
                        "Bearing housing temperature [K]": brg_temp,
                        "Shaft speed [rpm]": shaft_rpm,
                        "Kurtosis": kurtosis,
                    }
                ]
            )
            featured_df, X_mat, feature_names, anom_df, fail_df = score_bearing_readings(
                row_df, threshold=prob_threshold
            )
            _, _, bearing_rf = load_bearing_artifacts()

            fail_res = fail_df.iloc[0]
            anom_res = anom_df.iloc[0]
            feat_row = featured_df.iloc[0]
            sensor_vals = {col: float(feat_row[col]) for col in BEARING_RAW_FEATURES}
            engineered_vals = {
                "Vibration_energy_proxy": float(feat_row["Vibration_energy_proxy"]),
                "Impulsiveness_index": float(feat_row["Impulsiveness_index"]),
                "Temp_above_ambient_K": float(feat_row["Temp_above_ambient_K"]),
            }
            fail_prob = float(fail_res["failure_probability"])

            top_contributors = explain_single_prediction(
                bearing_rf,
                X_mat,
                feature_names=feature_names,
                raw_feature_values={**sensor_vals, **engineered_vals},
                top_k=4,
            )
            assessment = assess_equipment_health(
                sensor_values=sensor_vals,
                profile=selected_profile,
                failure_probability=fail_prob,
                anomaly_index=float(anom_res["anomaly_index"]),
                is_anomaly=bool(anom_res["is_anomaly"]),
                decision_score=float(anom_res["decision_score"]),
            )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Bearing Fault Prob.",
                    f"{fail_prob*100:.2f}%",
                    f"Threshold: {prob_threshold:.2f} -> {fail_res['prediction_label']}",
                    tone="critical" if fail_res["predicted_failure"] else "normal",
                )
            with k2:
                tone = "critical" if assessment.status == "Critical" else ("warning" if assessment.status == "Warning" else "normal")
                render_kpi_card("Health Status", assessment.status, "Bearing thresholds + ML", tone=tone)
            with k3:
                render_kpi_card(
                    "Anomaly Signal",
                    str(anom_res["anomaly_label"]),
                    f"Decision score: {anom_res['decision_score']:.4f}",
                    tone="warning" if anom_res["is_anomaly"] else "normal",
                )
            with k4:
                render_kpi_card(
                    "Impulsiveness Index",
                    f"{engineered_vals['Impulsiveness_index']:.2f}",
                    f"Energy proxy: {engineered_vals['Vibration_energy_proxy']:.2f}",
                    tone="info",
                )

            st.markdown(f"**Health Basis:** {status_badge_html(assessment.status)} &nbsp; {assessment.basis_summary}", unsafe_allow_html=True)
            for reason in assessment.reasons:
                st.markdown(f"- {reason}")

            st.markdown("---")
            st.subheader("Local Prediction Explainability")
            exp_left, exp_right = st.columns([1.3, 1.0])
            with exp_left:
                st.plotly_chart(_plot_local_contributions(top_contributors), width="stretch")
            with exp_right:
                st.markdown("**Top 4 Feature Drivers**")
                st.dataframe(pd.DataFrame(top_contributors), width="stretch", hide_index=True)

            if save_to_db:
                insert_monitoring_record(
                    int(selected_eq["id"]),
                    {
                        "process_temp_k": sensor_vals["Bearing housing temperature [K]"],
                        "rotational_speed_rpm": sensor_vals["Shaft speed [rpm]"],
                        "is_anomaly": bool(anom_res["is_anomaly"]),
                        "anomaly_index": float(anom_res["anomaly_index"]),
                        "decision_score": float(anom_res["decision_score"]),
                        "failure_probability": fail_prob,
                        "predicted_failure": int(fail_res["predicted_failure"]),
                        "health_status": assessment.status,
                        "assessment_basis": assessment.basis_summary,
                        "is_simulated": False,
                    },
                )
                process_assessment_alerts(
                    equipment=selected_eq,
                    assessment=assessment,
                    sensor_values=sensor_vals,
                    is_anomaly=bool(anom_res["is_anomaly"]),
                    decision_score=float(anom_res["decision_score"]),
                    anomaly_index=float(anom_res["anomaly_index"]),
                    failure_probability=fail_prob,
                    is_simulated=False,
                    auto_generate=True,
                )
                st.success("Bearing prediction and health assessment persisted to SQLite.")

    elif profile_id == "hydraulic_systems":
        with st.form("single_hydraulic_prediction_form"):
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                ps1 = st.number_input("Main pressure PS1 [bar]", 100.0, 220.0, 160.5, 0.5)
                ps2 = st.number_input("Pump pressure PS2 [bar]", 60.0, 180.0, 109.4, 0.5)
            with h2:
                eps1 = st.number_input("Motor power EPS1 [W]", 1500.0, 3500.0, 2495.0, 10.0)
                fs1 = st.number_input("Volume flow FS1 [L/min]", 0.0, 20.0, 6.2, 0.1)
            with h3:
                ts1 = st.number_input("Oil temperature TS1 [C]", 25.0, 75.0, 45.4, 0.2)
                vs1 = st.number_input("Pump vibration VS1 [mm/s]", 0.0, 5.0, 0.61, 0.02)
            with h4:
                ce = st.number_input("Cooling efficiency CE [%]", 5.0, 70.0, 31.3, 0.5)
                cp = st.number_input("Cooling power CP [kW]", 0.2, 4.5, 1.81, 0.05)
            save_to_db = st.checkbox("Log this hydraulic assessment to SQLite", value=True)
            run_hyd_pred = st.form_submit_button("Predict Hydraulic Health & Fault Mode", type="primary")

        if run_hyd_pred:
            row_df = pd.DataFrame(
                [
                    {
                        "Main pressure PS1 [bar]": ps1,
                        "Pump pressure PS2 [bar]": ps2,
                        "Motor power EPS1 [W]": eps1,
                        "Volume flow FS1 [L/min]": fs1,
                        "Oil temperature TS1 [C]": ts1,
                        "Pump vibration VS1 [mm/s]": vs1,
                        "Cooling efficiency CE [%]": ce,
                        "Cooling power CP [kW]": cp,
                    }
                ]
            )
            featured_df, X_mat, feature_names, anom_df, fail_df, fault_df = score_hydraulic_readings(
                row_df, threshold=prob_threshold
            )
            _, _, hyd_rf, hyd_fault_rf = load_hydraulic_artifacts()

            fail_res = fail_df.iloc[0]
            anom_res = anom_df.iloc[0]
            feat_row = featured_df.iloc[0]
            sensor_vals = {col: float(feat_row[col]) for col in HYDRAULIC_RAW_FEATURES}
            engineered_vals = {
                "Pressure_drop_PS1_PS2": float(feat_row["Pressure_drop_PS1_PS2"]),
                "Hydraulic_power_W": float(feat_row["Hydraulic_power_W"]),
                "Volumetric_efficiency_proxy": float(feat_row["Volumetric_efficiency_proxy"]),
                "Thermal_cooling_ratio": float(feat_row["Thermal_cooling_ratio"]),
            }
            fail_prob = float(fail_res["failure_probability"])
            top_contributors = explain_single_prediction(
                hyd_rf,
                X_mat,
                feature_names=feature_names,
                raw_feature_values={**sensor_vals, **engineered_vals},
                top_k=4,
            )
            diagnosis = diagnose_single_fault(hyd_fault_rf, X_mat) if fail_prob >= prob_threshold else None
            assessment = assess_equipment_health(
                sensor_values=sensor_vals,
                profile=selected_profile,
                failure_probability=fail_prob,
                anomaly_index=float(anom_res["anomaly_index"]),
                is_anomaly=bool(anom_res["is_anomaly"]),
                decision_score=float(anom_res["decision_score"]),
            )

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Hydraulic Degradation Prob.",
                    f"{fail_prob*100:.2f}%",
                    f"Threshold: {prob_threshold:.2f} -> {fail_res['prediction_label']}",
                    tone="critical" if fail_res["predicted_failure"] else "normal",
                )
            with k2:
                tone = "critical" if assessment.status == "Critical" else ("warning" if assessment.status == "Warning" else "normal")
                render_kpi_card("Health Status", assessment.status, "UCI ZeMA thresholds + ML", tone=tone)
            with k3:
                render_kpi_card(
                    "Anomaly Signal",
                    str(anom_res["anomaly_label"]),
                    f"Decision score: {anom_res['decision_score']:.4f}",
                    tone="warning" if anom_res["is_anomaly"] else "normal",
                )
            with k4:
                render_kpi_card(
                    "Hydraulic Fluid Power",
                    f"{engineered_vals['Hydraulic_power_W']:.0f} W",
                    f"ΔP = {engineered_vals['Pressure_drop_PS1_PS2']:.1f} bar",
                    tone="info",
                )

            if diagnosis is not None:
                st.markdown(
                    f"**Probable Hydraulic Component Fault:** {status_badge_html('Critical')} &nbsp; "
                    f"**{diagnosis['probable_fault_mode']}** "
                    f"(Confidence: `{diagnosis['confidence']*100:.1f}%`)",
                    unsafe_allow_html=True,
                )

            st.markdown(f"**Health Basis:** {status_badge_html(assessment.status)} &nbsp; {assessment.basis_summary}", unsafe_allow_html=True)
            for reason in assessment.reasons:
                st.markdown(f"- {reason}")

            st.markdown("---")
            st.subheader("Local Prediction Explainability")
            exp_left, exp_right = st.columns([1.3, 1.0])
            with exp_left:
                st.plotly_chart(_plot_local_contributions(top_contributors), width="stretch")
            with exp_right:
                st.markdown("**Top 4 Feature Drivers**")
                st.dataframe(pd.DataFrame(top_contributors), width="stretch", hide_index=True)

            if save_to_db:
                insert_monitoring_record(
                    int(selected_eq["id"]),
                    {
                        "process_temp_k": sensor_vals["Oil temperature TS1 [C]"] + 273.15,
                        "is_anomaly": bool(anom_res["is_anomaly"]),
                        "anomaly_index": float(anom_res["anomaly_index"]),
                        "decision_score": float(anom_res["decision_score"]),
                        "failure_probability": fail_prob,
                        "predicted_failure": int(fail_res["predicted_failure"]),
                        "health_status": assessment.status,
                        "assessment_basis": assessment.basis_summary,
                        "is_simulated": False,
                    },
                )
                process_assessment_alerts(
                    equipment=selected_eq,
                    assessment=assessment,
                    sensor_values=sensor_vals,
                    is_anomaly=bool(anom_res["is_anomaly"]),
                    decision_score=float(anom_res["decision_score"]),
                    anomaly_index=float(anom_res["anomaly_index"]),
                    failure_probability=fail_prob,
                    is_simulated=False,
                    auto_generate=True,
                )
                st.success("Hydraulic prediction and health assessment persisted to SQLite.")

with tab_batch:
    if profile_id == "industrial_machines":
        batch_source = st.radio(
            "Batch Input",
            ["Sample CSV (data/sample/ai4i2020_sample.csv)", "Upload Custom CSV"],
            horizontal=True,
        )
        batch_df = None
        if batch_source.startswith("Sample"):
            batch_df = load_csv(SAMPLE_DATASET_PATH if SAMPLE_DATASET_PATH.exists() else RAW_DATASET_PATH).head(100)
        else:
            up_file = st.file_uploader("Upload CSV for failure prediction", type=["csv"], key="rf_batch_csv")
            if up_file is not None:
                batch_df = load_csv(up_file)

        if batch_df is not None:
            report = validate_dataset(batch_df, require_target=False)
            if not report.is_valid:
                st.error("Validation error: " + "; ".join(report.errors))
            else:
                preprocessor = load_preprocessor()
                rf_model = load_failure_model()
                fault_model = load_fault_diagnosis_model()
                featured_df, X_mat, _ = transform_for_inference(batch_df, preprocessor)
                preds_df = predict_failures(rf_model, X_mat, threshold=prob_threshold)
                fault_df = predict_fault_diagnosis(fault_model, X_mat)
                scored = pd.concat(
                    [featured_df.reset_index(drop=True), preds_df.reset_index(drop=True)],
                    axis=1,
                )
                scored["probable_fault_mode"] = [
                    str(fault_df.loc[i, "probable_fault_mode"])
                    if float(scored.loc[i, "failure_probability"]) >= prob_threshold
                    else None
                    for i in range(len(scored))
                ]

                n_risk = int(scored["predicted_failure"].sum())
                st.info(f"Evaluated {len(scored):,} rows: **{n_risk:,} Failure Risk** predictions at threshold `{prob_threshold:.2f}`.")
                st.dataframe(scored.sort_values("failure_probability", ascending=False), width="stretch", hide_index=True)

                st.download_button(
                    "Download Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="smartequip_failure_predictions.csv",
                    mime="text/csv",
                )
    elif profile_id == "bearing_systems":
        batch_source = st.radio(
            "Bearing Batch Input",
            ["Benchmark Bearing Sample (100 rows)", "Upload Custom Bearing CSV"],
            horizontal=True,
        )
        batch_df = None
        if batch_source.startswith("Benchmark"):
            batch_df = generate_bearing_dataset(n_samples=100, fault_ratio=0.15, random_state=42)[BEARING_RAW_FEATURES]
        else:
            up_file = st.file_uploader("Upload Bearing CSV", type=["csv"], key="brg_batch_csv")
            if up_file is not None:
                batch_df = load_csv(up_file)

        if batch_df is not None:
            errors = validate_bearing_dataframe(batch_df, require_target=False)
            if errors:
                st.error("Validation error: " + "; ".join(errors))
            else:
                featured_df, _, _, anom_df, fail_df = score_bearing_readings(batch_df, threshold=prob_threshold)
                scored = pd.concat(
                    [
                        featured_df.reset_index(drop=True),
                        anom_df[["anomaly_label", "anomaly_index"]].reset_index(drop=True),
                        fail_df.reset_index(drop=True),
                    ],
                    axis=1,
                )
                n_risk = int(scored["predicted_failure"].sum())
                st.info(f"Evaluated {len(scored):,} bearing rows: **{n_risk:,} Failure Risk** predictions.")
                st.dataframe(scored.sort_values("failure_probability", ascending=False), width="stretch", hide_index=True)
                st.download_button(
                    "Download Bearing Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="smartequip_bearing_predictions.csv",
                    mime="text/csv",
                )
    else:
        batch_source = st.radio(
            "Hydraulic Batch Input",
            ["UCI ZeMA Hydraulic Sample (100 cycles)", "Upload Custom Hydraulic CSV"],
            horizontal=True,
        )
        batch_df = None
        if batch_source.startswith("UCI"):
            batch_df = load_or_build_hydraulic_dataset(random_state=42)[HYDRAULIC_RAW_FEATURES].head(100)
        else:
            up_file = st.file_uploader("Upload Hydraulic CSV", type=["csv"], key="hyd_batch_csv")
            if up_file is not None:
                batch_df = load_csv(up_file)

        if batch_df is not None:
            errors = validate_hydraulic_dataframe(batch_df, require_target=False)
            if errors:
                st.error("Validation error: " + "; ".join(errors))
            else:
                featured_df, _, _, anom_df, fail_df, fault_df = score_hydraulic_readings(
                    batch_df, threshold=prob_threshold
                )
                scored = pd.concat(
                    [
                        featured_df.reset_index(drop=True),
                        anom_df[["anomaly_label", "anomaly_index"]].reset_index(drop=True),
                        fail_df.reset_index(drop=True),
                        fault_df.reset_index(drop=True),
                    ],
                    axis=1,
                )
                n_risk = int(scored["predicted_failure"].sum())
                st.info(f"Evaluated {len(scored):,} hydraulic cycles: **{n_risk:,} Degradation / Failure Risk** predictions.")
                st.dataframe(scored.sort_values("failure_probability", ascending=False), width="stretch", hide_index=True)
                st.download_button(
                    "Download Hydraulic Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="smartequip_hydraulic_predictions.csv",
                    mime="text/csv",
                )

with tab_eval:
    metadata = load_model_metadata()
    if not metadata or "failure_classifier" not in metadata:
        st.warning("Evaluation metadata not found. Run `python scripts/train_pipeline.py`.")
    else:
        rf = metadata["failure_classifier"]
        prep = metadata["preprocessing"]

        render_banner(
            f"Leakage-Free Verification: Evaluated on {rf['test_samples']:,} stratified held-out test records "
            f"({rf['positive_samples']} positive failure cases). Columns excluded from features: UDI, Product ID, Machine failure, TWF, HDF, PWF, OSF, RNF.",
            tone="info",
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1:
            render_kpi_card("Accuracy", f"{rf['accuracy']:.4f}", tone="info")
        with m2:
            render_kpi_card("Precision", f"{rf['precision']:.4f}", tone="normal")
        with m3:
            render_kpi_card("Recall", f"{rf['recall']:.4f}", tone="normal")
        with m4:
            render_kpi_card("F1-Score", f"{rf['f1_score']:.4f}", tone="normal")
        with m5:
            render_kpi_card("ROC-AUC", f"{rf['roc_auc']:.4f}", tone="info")
        with m6:
            render_kpi_card("PR-AUC", f"{rf['pr_auc']:.4f}", tone="info")

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(plot_confusion_matrix(rf["confusion_matrix"]), width="stretch")
        with c_right:
            st.plotly_chart(plot_feature_importances(rf["feature_importances"]), width="stretch")

        st.plotly_chart(plot_roc_and_pr_curves(rf["curves"], rf["roc_auc"], rf["pr_auc"]), width="stretch")

        st.subheader("Model Validation & Baseline Justification")
        col_bench, col_thresh = st.columns(2)

        with col_bench:
            baseline = rf.get("baseline_comparison")
            cv = rf.get("cross_validation")
            if baseline and cv:
                bench_df = pd.DataFrame(
                    [
                        {
                            "Evaluation": "Logistic Regression (Test Split)",
                            "Precision": f"{baseline['precision']:.4f}",
                            "Recall": f"{baseline['recall']:.4f}",
                            "F1-Score": f"{baseline['f1_score']:.4f}",
                            "ROC-AUC": f"{baseline['roc_auc']:.4f}",
                            "PR-AUC": f"{baseline['pr_auc']:.4f}",
                        },
                        {
                            "Evaluation": "Random Forest (Test Split)",
                            "Precision": f"{rf['precision']:.4f}",
                            "Recall": f"{rf['recall']:.4f}",
                            "F1-Score": f"{rf['f1_score']:.4f}",
                            "ROC-AUC": f"{rf['roc_auc']:.4f}",
                            "PR-AUC": f"{rf['pr_auc']:.4f}",
                        },
                        {
                            "Evaluation": f"Random Forest ({cv['n_splits']}-Fold CV Mean ± Std)",
                            "Precision": f"{cv['precision_mean']:.4f} ± {cv['precision_std']:.4f}",
                            "Recall": f"{cv['recall_mean']:.4f} ± {cv['recall_std']:.4f}",
                            "F1-Score": f"{cv['f1_mean']:.4f} ± {cv['f1_std']:.4f}",
                            "ROC-AUC": f"{cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}",
                            "PR-AUC": f"{cv['pr_auc_mean']:.4f} ± {cv['pr_auc_std']:.4f}",
                        },
                    ]
                )
                st.markdown("**Baseline Comparison & Cross-Validation Stability**")
                st.dataframe(bench_df, width="stretch", hide_index=True)

        with col_thresh:
            thresh_rows = rf.get("threshold_analysis")
            if thresh_rows:
                thresh_df = pd.DataFrame(thresh_rows).rename(
                    columns={
                        "threshold": "Threshold",
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1_score": "F1-Score",
                        "tp": "TP",
                        "fp": "FP",
                        "fn": "FN",
                        "tn": "TN",
                    }
                )
                st.markdown("**Decision Threshold Sensitivity (Test Split)**")
                st.dataframe(thresh_df, width="stretch", hide_index=True)

        st.markdown("---")
        col_diag, col_brg = st.columns(2)

        with col_diag:
            st.subheader("Root-Cause Fault Diagnosis (AI4I Failures)")
            fault_diag = metadata.get("fault_diagnosis_classifier")
            if fault_diag:
                d1, d2, d3 = st.columns(3)
                with d1:
                    render_kpi_card(
                        "Diagnosis Accuracy",
                        f"{fault_diag['accuracy']:.4f}",
                        f"{fault_diag['test_failure_samples']} test failures",
                        tone="normal",
                    )
                with d2:
                    render_kpi_card("Macro F1", f"{fault_diag['macro_f1']:.4f}", "5 fault classes", tone="info")
                with d3:
                    render_kpi_card("Weighted F1", f"{fault_diag['weighted_f1']:.4f}", "Support-weighted", tone="info")

                cls_rep = fault_diag.get("classification_report", {})
                diag_rows = []
                for cls_name in fault_diag.get("classes", []):
                    metrics_cls = cls_rep.get(cls_name, {})
                    diag_rows.append(
                        {
                            "Fault Mode": cls_name,
                            "Precision": f"{metrics_cls.get('precision', 0.0):.3f}",
                            "Recall": f"{metrics_cls.get('recall', 0.0):.3f}",
                            "F1-Score": f"{metrics_cls.get('f1-score', 0.0):.3f}",
                            "Support": int(metrics_cls.get("support", 0)),
                        }
                    )
                if diag_rows:
                    st.dataframe(pd.DataFrame(diag_rows), width="stretch", hide_index=True)
            else:
                st.info("Fault diagnosis metrics not available. Re-run `python scripts/train_pipeline.py`.")

        with col_brg:
            st.subheader("Bearing Vibration ML Benchmark")
            brg_meta = metadata.get("bearing_pipeline")
            if brg_meta and "failure_classifier" in brg_meta:
                brg_rf = brg_meta["failure_classifier"]
                brg_iso = brg_meta.get("anomaly_detector", {})
                b1, b2, b3 = st.columns(3)
                with b1:
                    render_kpi_card(
                        "Bearing RF Accuracy",
                        f"{brg_rf['accuracy']:.4f}",
                        f"{brg_meta['test_samples']} test samples",
                        tone="normal",
                    )
                with b2:
                    render_kpi_card(
                        "Bearing F1 / AUC",
                        f"{brg_rf['f1_score']:.4f} / {brg_rf['roc_auc']:.4f}",
                        f"PR-AUC: {brg_rf['pr_auc']:.4f}",
                        tone="info",
                    )
                with b3:
                    render_kpi_card(
                        "Test Anomaly Rate",
                        f"{brg_iso.get('test_anomaly_rate', 0.0)*100:.2f}%",
                        "Isolation Forest",
                        tone="warning",
                    )

                cm_brg = brg_rf.get("confusion_matrix", {})
                brg_summary_df = pd.DataFrame(
                    [
                        {"Metric": "Precision / Recall", "Value": f"{brg_rf['precision']:.4f} / {brg_rf['recall']:.4f}"},
                        {"Metric": "Confusion Matrix (TN / FP / FN / TP)", "Value": f"{cm_brg.get('tn', 0)} / {cm_brg.get('fp', 0)} / {cm_brg.get('fn', 0)} / {cm_brg.get('tp', 0)}"},
                        {"Metric": "Train / Test Split", "Value": f"{brg_meta['train_samples']:,} / {brg_meta['test_samples']:,}"},
                        {"Metric": "Dataset Source", "Value": brg_meta.get("dataset_source", "")},
                    ]
                )
                st.dataframe(brg_summary_df, width="stretch", hide_index=True)
            else:
                st.info("Bearing pipeline metrics not available. Re-run `python scripts/train_pipeline.py`.")


        st.markdown("---")
        st.subheader("Hydraulic Systems ML Benchmark (UCI ZeMA Dataset)")
        hyd_meta = metadata.get("hydraulic_pipeline")
        if hyd_meta and "failure_classifier" in hyd_meta:
            hyd_rf = hyd_meta["failure_classifier"]
            hyd_diag = hyd_meta.get("fault_diagnosis_classifier", {})
            h1, h2, h3, h4 = st.columns(4)
            with h1:
                render_kpi_card("Hydraulic RF Accuracy", f"{hyd_rf['accuracy']:.4f}", f"{hyd_meta['test_samples']} test cycles", tone="normal")
            with h2:
                render_kpi_card("Hydraulic F1 / ROC-AUC", f"{hyd_rf['f1_score']:.4f} / {hyd_rf['roc_auc']:.4f}", f"PR-AUC: {hyd_rf['pr_auc']:.4f}", tone="info")
            with h3:
                render_kpi_card("Component Diagnosis Macro-F1", f"{hyd_diag.get('macro_f1', 0.0):.4f}", f"{len(hyd_diag.get('classes', []))} fault modes", tone="info")
            with h4:
                render_kpi_card("Test Anomaly Rate", f"{hyd_meta.get('anomaly_detector', {}).get('test_anomaly_rate', 0.0)*100:.2f}%", "Isolation Forest", tone="warning")

        st.caption(
            f"AI4I model trained on {prep['train_samples']:,} samples (positive rate {prep['train_failure_rate']*100:.2f}%) "
            f"using `class_weight='balanced_subsample'`."
        )


# --- Local Per-Prediction Feature Attribution ---
st.divider()
st.subheader("Local Prediction Explainability (Sensor Risk Attribution)")
st.caption("Shows how much each sensor reading shifted failure probability compared to the healthy fleet median.")
try:
    from pathlib import Path as _ExpPath
    import pandas as _exp_pd
    import plotly.express as _px
    from src.explainability import compute_local_feature_contributions
    from src.model_training import load_trained_models

    _models = load_trained_models()
    _rf = _models.get("random_forest") if isinstance(_models, dict) else None
    _base = _exp_pd.read_csv(next(_ExpPath("data/raw").glob("*.csv")))
    _cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    # Use the latest industrial reading from SQLite if available, else median sample
    from src.database import get_monitoring_history
    _hist = get_monitoring_history(limit=10)
    _latest = next((h for h in _hist if "torque_nm" in h and h["torque_nm"] is not None), None)
    if _latest:
        _sample = _exp_pd.DataFrame([{
            "Air temperature [K]": _latest["air_temp_k"],
            "Process temperature [K]": _latest["process_temp_k"],
            "Rotational speed [rpm]": _latest["rotational_speed_rpm"],
            "Torque [Nm]": _latest["torque_nm"],
            "Tool wear [min]": _latest["tool_wear_min"],
        }])
    else:
        _sample = _base[_cols].iloc[[0]].copy()

    if _rf is not None and all(c in getattr(_rf, "feature_names_in_", _cols) for c in _cols):
        _contribs = compute_local_feature_contributions(_rf, _sample, _base, _cols)
        _cdf = _exp_pd.DataFrame(_contribs)
        _fig = _px.bar(
            _cdf,
            x="risk_contribution",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={"Increases Risk": "#ef4444", "Reduces Risk": "#22c55e", "Neutral": "#64748b"},
            title="Directional Failure Probability Contribution (? P(fail) vs Baseline Median)",
        )
        st.plotly_chart(_fig, width="stretch")
        st.dataframe(_cdf[["feature", "actual_value", "baseline_median", "risk_contribution", "direction"]], width="stretch")
except Exception as _exp_err:
    st.info(f"Local attribution standby: {_exp_err}")

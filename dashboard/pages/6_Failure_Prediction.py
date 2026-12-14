"""Page 6: Random Forest Machine Failure Prediction & Model Evaluation."""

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
from src.config import RAW_DATASET_PATH, SAMPLE_DATASET_PATH  # noqa: E402
from src.data_loader import load_csv, validate_dataset  # noqa: E402
from src.database import get_all_settings, insert_monitoring_record, list_equipment  # noqa: E402
from src.failure_prediction import load_failure_model, predict_failures  # noqa: E402
from src.health_assessment import assess_equipment_health  # noqa: E402
from src.preprocessing import load_preprocessor, transform_for_inference  # noqa: E402

render_page_header(
    "Machine Failure Prediction (Random Forest)",
    "Predict machine failure probability, assess operational health status, and inspect real held-out test metrics.",
)

profiles = load_all_profiles()
equipment_list = list_equipment()
eq_map = {f"{e['equipment_code']} — {e['name']} ({e['profile_id']})": e for e in equipment_list}

selected_label = st.selectbox("Select Equipment Unit", list(eq_map.keys()))
selected_eq = eq_map[selected_label]
selected_profile = profiles[selected_eq["profile_id"]]

if not selected_profile.get("ml_supported", False):
    render_banner(
        f"ML Prediction Unavailable: {selected_profile.get('unsupported_reason')} "
        "SmartEquip AI refuses to extrapolate AI4I 2020 milling failure probabilities onto unsupported equipment categories.",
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

        featured_df, X_mat, _ = transform_for_inference(row_df, preprocessor)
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
        }
        assessment = assess_equipment_health(
            sensor_values=sensor_vals,
            profile=selected_profile,
            failure_probability=float(fail_res["failure_probability"]),
            anomaly_index=float(anom_res["anomaly_index"]),
            is_anomaly=bool(anom_res["is_anomaly"]),
            decision_score=float(anom_res["decision_score"]),
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Failure Probability",
                f"{fail_res['failure_probability']*100:.2f}%",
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

        st.markdown(f"**Health Basis:** {status_badge_html(assessment.status)} &nbsp; {assessment.basis_summary}", unsafe_allow_html=True)
        for reason in assessment.reasons:
            st.markdown(f"- {reason}")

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
                    "failure_probability": float(fail_res["failure_probability"]),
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
                failure_probability=float(fail_res["failure_probability"]),
                is_simulated=False,
                auto_generate=True,
            )
            st.success("Prediction and health assessment persisted to SQLite.")

with tab_batch:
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
            featured_df, X_mat, _ = transform_for_inference(batch_df, preprocessor)
            preds_df = predict_failures(rf_model, X_mat, threshold=prob_threshold)
            scored = pd.concat([featured_df.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)

            n_risk = int(scored["predicted_failure"].sum())
            st.info(f"Evaluated {len(scored):,} rows: **{n_risk:,} Failure Risk** predictions at threshold `{prob_threshold:.2f}`.")
            st.dataframe(scored.sort_values("failure_probability", ascending=False), width="stretch", hide_index=True)

            st.download_button(
                "Download Predictions CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="smartequip_failure_predictions.csv",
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

        st.caption(
            f"Trained on {prep['train_samples']:,} samples (positive rate {prep['train_failure_rate']*100:.2f}%) "
            f"using `class_weight='balanced_subsample'`."
        )
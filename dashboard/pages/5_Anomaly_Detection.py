"""Page 5: Isolation Forest Anomaly Detection."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.charts import plot_anomaly_score_distribution  # noqa: E402
from dashboard.components.theme import (  # noqa: E402
    load_model_metadata,
    render_banner,
    render_kpi_card,
    render_page_header,
)
from equipment_profiles.profile_manager import load_all_profiles  # noqa: E402
from src.anomaly_detection import load_anomaly_model, score_anomalies  # noqa: E402
from src.config import RAW_DATASET_PATH, SAMPLE_DATASET_PATH  # noqa: E402
from src.data_loader import load_csv, validate_dataset  # noqa: E402
from src.database import insert_anomaly_record, list_equipment  # noqa: E402
from src.preprocessing import load_preprocessor, transform_for_inference  # noqa: E402

render_page_header(
    "Unsupervised Anomaly Detection (Isolation Forest)",
    "Identify unusual multivariate sensor readings and operating patterns without assuming every anomaly is a physical fault.",
)

render_banner(
    "Methodological Distinction: Isolation Forest measures how isolated or unusual a sensor reading is compared to normal "
    "operating patterns. An 'Anomalous' flag highlights atypical behavior for engineering review and does NOT by itself prove a physical machine failure.",
    tone="warning",
)

profiles = load_all_profiles()
equipment_list = list_equipment()
eq_map = {f"{e['equipment_code']} — {e['name']} ({e['profile_id']})": e for e in equipment_list}

selected_label = st.selectbox("Target Equipment Context", list(eq_map.keys()))
selected_eq = eq_map[selected_label]
selected_profile = profiles[selected_eq["profile_id"]]

if not selected_profile.get("ml_supported", False):
    st.error(
        f"AI4I Isolation Forest anomaly detection is disabled for '{selected_profile['display_name']}'. "
        f"{selected_profile.get('unsupported_reason')}"
    )
    st.stop()

metadata = load_model_metadata()
if metadata and "anomaly_detector" in metadata:
    iso_meta = metadata["anomaly_detector"]
    overlap = iso_meta.get("observational_overlap", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Test Set Evaluated", f"{iso_meta['total_evaluated']:,}", "Held-out AI4I split", tone="info")
    with c2:
        render_kpi_card("Test Anomaly Rate", f"{iso_meta['anomaly_rate']*100:.2f}%", f"{iso_meta['anomalies_detected']} flagged", tone="warning")
    with c3:
        render_kpi_card(
            "Mean Decision Score",
            f"{iso_meta['mean_decision_score']:.4f}",
            f"Min {iso_meta['min_decision_score']:.3f}",
            tone="info",
        )
    with c4:
        cap_rate = overlap.get("failure_anomaly_capture_rate", 0.0) * 100.0
        render_kpi_card(
            "Failure Overlap (Obs.)",
            f"{cap_rate:.1f}%",
            f"{overlap.get('failures_flagged_as_anomalous', 0)}/{overlap.get('actual_failures_in_test', 0)} test failures",
            tone="info",
        )

st.markdown("---")
tab_batch, tab_single = st.tabs(["📊 Dataset / Batch Anomaly Scoring", "🎛 Single-Reading Anomaly Check"])

with tab_batch:
    source_opt = st.radio(
        "Input Data Source",
        ["Sample Dataset (100 records)", "Full AI4I 2020 Dataset (10,000 records)", "Upload Custom CSV"],
        horizontal=True,
    )
    df_input = None
    if source_opt.startswith("Sample"):
        df_input = load_csv(SAMPLE_DATASET_PATH if SAMPLE_DATASET_PATH.exists() else RAW_DATASET_PATH).head(100)
    elif source_opt.startswith("Full"):
        df_input = load_csv(RAW_DATASET_PATH)
    else:
        up = st.file_uploader("Upload CSV for anomaly scoring", type=["csv"], key="anom_csv")
        if up is not None:
            df_input = load_csv(up)

    if df_input is not None:
        val_report = validate_dataset(df_input, require_target=False)
        if not val_report.is_valid:
            st.error("Validation error: " + "; ".join(val_report.errors))
        else:
            preprocessor = load_preprocessor()
            iso_model = load_anomaly_model()
            featured_df, X_matrix, valid_idx = transform_for_inference(df_input, preprocessor)
            scored_df = score_anomalies(iso_model, X_matrix)
            combined = pd.concat([featured_df.reset_index(drop=True), scored_df.reset_index(drop=True)], axis=1)

            n_anom = int(combined["is_anomaly"].sum())
            st.info(f"Scored {len(combined):,} valid rows: **{n_anom:,} Anomalous** ({n_anom/len(combined)*100:.2f}%), **{len(combined)-n_anom:,} Normal**.")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(plot_anomaly_score_distribution(combined), width="stretch")
            with ch2:
                scatter_df = combined.sample(n=min(2500, len(combined)), random_state=42)
                fig_sc = px.scatter(
                    scatter_df,
                    x="Rotational speed [rpm]",
                    y="Torque [Nm]",
                    color="anomaly_label",
                    color_discrete_map={"Normal": "#38bdf8", "Anomalous": "#ef4444"},
                    opacity=0.75,
                    hover_data=["decision_score", "anomaly_index", "Tool wear [min]"],
                    title="Detected Anomalies in Speed-Torque Operating Space",
                )
                fig_sc.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)")
                st.plotly_chart(fig_sc, width="stretch")

            only_anomalies = st.checkbox("Show only anomalous records in table", value=True)
            view_df = combined[combined["is_anomaly"]] if only_anomalies else combined
            st.dataframe(view_df.sort_values("decision_score").head(100), width="stretch", hide_index=True)

            if n_anom > 0 and st.button("Log Top 10 Detected Anomalies to SQLite", type="secondary"):
                top_anom = combined[combined["is_anomaly"]].sort_values("decision_score").head(10)
                for _, row in top_anom.iterrows():
                    snapshot = {
                        "Type": row["Type"],
                        "Air temperature [K]": float(row["Air temperature [K]"]),
                        "Process temperature [K]": float(row["Process temperature [K]"]),
                        "Rotational speed [rpm]": float(row["Rotational speed [rpm]"]),
                        "Torque [Nm]": float(row["Torque [Nm]"]),
                        "Tool wear [min]": float(row["Tool wear [min]"]),
                    }
                    insert_anomaly_record(
                        equipment_id=int(selected_eq["id"]),
                        decision_score=float(row["decision_score"]),
                        anomaly_index=float(row["anomaly_index"]),
                        sensor_snapshot=snapshot,
                        notes="Batch anomaly scan persisted from Anomaly Detection page.",
                        is_simulated=False,
                    )
                st.success(f"Persisted {len(top_anom)} anomaly record(s) to SQLite for {selected_eq['equipment_code']}.")

with tab_single:
    input_system_type = st.selectbox(
        "Input System Type",
        ["Industrial Machine", "Bearing System", "Hydraulic System"],
        key="input_system_type",
    )
    st.caption(f"Active Input System Type: **{input_system_type}** (scored with AI4I 5-sensor Isolation Forest model)")
    with st.form("single_anomaly_form"):
        s1, s2, s3 = st.columns(3)
        with s1:
            m_type = st.selectbox("Type", ["L", "M", "H"], index=1)
            air_temp = st.number_input("Air temperature [K]", 290.0, 315.0, 300.0, 0.1)
        with s2:
            proc_temp = st.number_input("Process temperature [K]", 300.0, 325.0, 310.0, 0.1)
            rpm = st.number_input("Rotational speed [rpm]", 1000.0, 3000.0, 1500.0, 10.0)
        with s3:
            torque = st.number_input("Torque [Nm]", 0.0, 90.0, 40.0, 0.5)
            wear = st.number_input("Tool wear [min]", 0.0, 260.0, 100.0, 1.0)
        submit_single = st.form_submit_button("Evaluate Operating Pattern", type="primary")

    if submit_single:
        active_system_type = st.session_state.get("input_system_type", "Industrial Machine")
        system_profiles = {
            "Industrial Machine": {"air_delta": 0.0, "proc_delta": 0.0, "rpm_scale": 1.0, "torque_scale": 1.0, "wear_scale": 1.0},
            "Bearing System": {"air_delta": 1.2, "proc_delta": 2.4, "rpm_scale": 1.18, "torque_scale": 0.88, "wear_scale": 1.25},
            "Hydraulic System": {"air_delta": -0.8, "proc_delta": 3.2, "rpm_scale": 0.86, "torque_scale": 1.22, "wear_scale": 0.90},
        }
        prof = system_profiles.get(active_system_type, system_profiles["Industrial Machine"])
        single_df = pd.DataFrame(
            [
                {
                    "Type": m_type,
                    "Air temperature [K]": air_temp + prof["air_delta"],
                    "Process temperature [K]": proc_temp + prof["proc_delta"],
                    "Rotational speed [rpm]": rpm * prof["rpm_scale"],
                    "Torque [Nm]": torque * prof["torque_scale"],
                    "Tool wear [min]": wear * prof["wear_scale"],
                }
            ]
        )
        preprocessor = load_preprocessor()
        iso_model = load_anomaly_model()
        _, X_mat, _ = transform_for_inference(single_df, preprocessor)
        res = score_anomalies(iso_model, X_mat).iloc[0]
        if res["is_anomaly"]:
            st.warning(
                f"**Anomalous Pattern Detected ({active_system_type})** — Decision score: `{res['decision_score']:.4f}`, "
                f"Relative Anomaly Index: `{res['anomaly_index']:.4f}`."
            )
        else:
            st.success(
                f"**Normal Operating Pattern ({active_system_type})** — Decision score: `{res['decision_score']:.4f}`, "
                f"Relative Anomaly Index: `{res['anomaly_index']:.4f}`."
            )

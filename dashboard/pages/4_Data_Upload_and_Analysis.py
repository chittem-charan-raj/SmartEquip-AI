"""Page 4: Data Upload and Exploratory Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import render_kpi_card, render_page_header  # noqa: E402
from src.analytics import (  # noqa: E402
    compute_correlation_matrix,
    compute_dataset_overview,
    plot_correlation_heatmap,
    plot_failure_distribution,
    plot_failure_subtypes,
    plot_feature_distribution,
    plot_torque_speed_operating_envelope,
    plot_type_performance,
)
from src.config import NUMERIC_SENSOR_COLUMNS, RAW_DATASET_PATH, TARGET_COLUMN  # noqa: E402
from src.data_loader import load_csv, validate_dataset  # noqa: E402
from src.feature_engineering import engineer_features  # noqa: E402

render_page_header(
    "Data Upload & Exploratory Data Analysis",
    "Inspect the baseline AI4I 2020 dataset or upload a custom CSV file for schema validation, quality checks, and visual analytics.",
)

source_choice = st.radio(
    "Dataset Source",
    ["Baseline AI4I 2020 Dataset (data/raw/ai4i2020.csv)", "Upload Custom CSV"],
    horizontal=True,
)

df = None
if source_choice.startswith("Baseline"):
    df = load_csv(RAW_DATASET_PATH)
else:
    uploaded = st.file_uploader("Upload CSV with AI4I sensor columns", type=["csv"])
    if uploaded is not None:
        try:
            df = load_csv(uploaded)
            st.session_state["uploaded_df"] = df
        except Exception as exc:
            st.error(f"Failed to read uploaded CSV: {exc}")
            st.stop()
    elif "uploaded_df" in st.session_state:
        df = st.session_state["uploaded_df"]
    else:
        st.info("Upload a CSV file (you can test with `data/sample/ai4i2020_sample.csv`).")
        st.stop()

report = validate_dataset(df, require_target=False)
if report.is_valid:
    st.success(f"Schema validation passed ({report.row_count:,} rows × {report.column_count} columns).")
else:
    st.error("Validation errors: " + "; ".join(report.errors))
    st.stop()

for warn in report.warnings:
    st.warning(warn)

overview = compute_dataset_overview(df)
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Rows", f"{overview['rows']:,}", f"{overview['columns']} columns", tone="info")
with k2:
    render_kpi_card("Missing Cells", str(overview["total_missing_cells"]), "No synthetic imputation applied", tone="normal" if overview["total_missing_cells"] == 0 else "warning")
with k3:
    render_kpi_card("Duplicate Rows", str(overview["duplicate_rows"]), "Exact duplicates", tone="normal" if overview["duplicate_rows"] == 0 else "warning")
with k4:
    if overview["failure_rate_pct"] is not None:
        render_kpi_card("Failure Rate", f"{overview['failure_rate_pct']:.2f}%", f"{overview['failure_count']:,} failure records", tone="warning")
    else:
        render_kpi_card("Target Column", "Not Present", "Inference-only schema", tone="info")

tab_quality, tab_dist, tab_corr, tab_fail = st.tabs(
    ["📋 Data Quality & Summary", "📊 Feature Distributions", "🔗 Correlation Analysis", "⚠️ Failure & Performance Analysis"]
)

with tab_quality:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Missing-Value & Dtype Audit")
        st.dataframe(overview["missing_table"], width="stretch", hide_index=True)
    with c2:
        st.markdown("#### Statistical Summary")
        st.dataframe(overview["summary_stats"], width="stretch", hide_index=True)
    st.markdown("#### Dataset Preview (Top 25 Rows)")
    st.dataframe(df.head(25), width="stretch", hide_index=True)

with tab_dist:
    engineered_df = engineer_features(df.dropna(subset=NUMERIC_SENSOR_COLUMNS))
    selectable_cols = NUMERIC_SENSOR_COLUMNS + ["Temp_diff_K", "Mechanical_power_W", "Wear_torque_strain"]
    selected_feature = st.selectbox("Select Feature to Inspect", selectable_cols)
    color_toggle = st.checkbox("Color by Machine failure (if target column present)", value=True)
    st.plotly_chart(
        plot_feature_distribution(engineered_df, selected_feature, color_by_failure=color_toggle),
        width="stretch",
    )
    st.plotly_chart(plot_torque_speed_operating_envelope(df), width="stretch")

with tab_corr:
    engineered_df = engineer_features(df.dropna(subset=NUMERIC_SENSOR_COLUMNS))
    corr_df = compute_correlation_matrix(engineered_df)
    st.plotly_chart(plot_correlation_heatmap(corr_df), width="stretch")

with tab_fail:
    if TARGET_COLUMN in df.columns:
        fa, fb = st.columns(2)
        with fa:
            st.plotly_chart(plot_failure_distribution(df), width="stretch")
        with fb:
            st.plotly_chart(plot_type_performance(df), width="stretch")
        if overview["subtype_counts"]:
            st.plotly_chart(plot_failure_subtypes(df), width="stretch")
            st.caption(
                "Important: Failure subtype columns (TWF, HDF, PWF, OSF, RNF) are diagnostic post-hoc labels "
                "and are strictly excluded from all ML model inputs to prevent data leakage."
            )
    else:
        st.info("Uploaded dataset does not contain `Machine failure` labels, so target failure distribution charts are hidden.")

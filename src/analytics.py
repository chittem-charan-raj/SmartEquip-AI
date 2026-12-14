"""Exploratory analytics and Plotly visualization helpers for AI4I 2020 and uploaded data."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import (
    FAILURE_SUBTYPE_COLUMNS,
    FAILURE_SUBTYPE_DESCRIPTIONS,
    NUMERIC_SENSOR_COLUMNS,
    TARGET_COLUMN,
)


def compute_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core data quality and distribution metrics."""
    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
            "Missing (%)": [round(float(df[c].isna().mean() * 100.0), 3) for c in df.columns],
            "Dtype": [str(df[c].dtype) for c in df.columns],
        }
    )

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    summary_stats = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "Feature"})

    failure_rate = (
        float(df[TARGET_COLUMN].mean() * 100.0) if TARGET_COLUMN in df.columns else None
    )
    failure_count = int(df[TARGET_COLUMN].sum()) if TARGET_COLUMN in df.columns else None

    subtype_counts: dict[str, int] = {}
    for col in FAILURE_SUBTYPE_COLUMNS:
        if col in df.columns:
            subtype_counts[col] = int(df[col].sum())

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_table": missing_df,
        "summary_stats": summary_stats,
        "failure_count": failure_count,
        "failure_rate_pct": failure_rate,
        "subtype_counts": subtype_counts,
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation across numeric sensor and engineered columns."""
    candidate_cols = [
        c
        for c in NUMERIC_SENSOR_COLUMNS
        + ["Temp_diff_K", "Mechanical_power_W", "Wear_torque_strain", TARGET_COLUMN]
        if c in df.columns
    ]
    if len(candidate_cols) < 2:
        candidate_cols = df.select_dtypes(include="number").columns.tolist()
    return df[candidate_cols].corr().round(3)


def plot_feature_distribution(
    df: pd.DataFrame,
    feature: str,
    color_by_failure: bool = True,
) -> go.Figure:
    """Create an interactive histogram + box distribution chart for a sensor feature."""
    color_col = None
    if color_by_failure and TARGET_COLUMN in df.columns:
        plot_df = df.copy()
        plot_df["Status"] = plot_df[TARGET_COLUMN].map({0: "Normal (0)", 1: "Failure (1)"})
        color_col = "Status"
    else:
        plot_df = df

    fig = px.histogram(
        plot_df,
        x=feature,
        color=color_col,
        marginal="box",
        nbins=45,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={"Normal (0)": "#38bdf8", "Failure (1)": "#ef4444"},
        title=f"Distribution of {feature}",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Create an annotated correlation heatmap."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Sensor & Operational Feature Correlation Matrix",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_failure_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot overall failure class distribution and failure subtypes."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError("Target column 'Machine failure' not present in DataFrame.")

    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Normal (0)", "Machine Failure (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=["#22c55e", "#ef4444"],
                text=[f"{v:,} ({v / len(df) * 100:.2f}%)" for v in values],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Machine Failure Class Balance (AI4I Target)",
        yaxis_title="Record Count",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_failure_subtypes(df: pd.DataFrame) -> go.Figure:
    """Plot counts of each failure subtype (TWF, HDF, PWF, OSF, RNF)."""
    rows = []
    for col in FAILURE_SUBTYPE_COLUMNS:
        if col in df.columns:
            rows.append(
                {
                    "Subtype": f"{col} ({FAILURE_SUBTYPE_DESCRIPTIONS[col]})",
                    "Code": col,
                    "Count": int(df[col].sum()),
                }
            )
    sub_df = pd.DataFrame(rows).sort_values("Count", ascending=True)

    fig = px.bar(
        sub_df,
        x="Count",
        y="Subtype",
        orientation="h",
        text="Count",
        color="Count",
        color_continuous_scale="OrRd",
        title="Failure Subtype Breakdown (Post-Failure Diagnostic Labels)",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
        coloraxis_showscale=False,
    )
    return fig


def plot_type_performance(df: pd.DataFrame) -> go.Figure:
    """Plot failure rate and count across machine quality grades (L, M, H)."""
    if "Type" not in df.columns or TARGET_COLUMN not in df.columns:
        raise ValueError("Columns 'Type' and 'Machine failure' are required.")

    grouped = (
        df.groupby("Type", as_index=False)
        .agg(
            Total_Units=(TARGET_COLUMN, "count"),
            Failures=(TARGET_COLUMN, "sum"),
            Failure_Rate_Pct=(TARGET_COLUMN, lambda s: round(float(s.mean() * 100.0), 2)),
        )
        .sort_values("Failure_Rate_Pct", ascending=False)
    )

    fig = px.bar(
        grouped,
        x="Type",
        y="Failure_Rate_Pct",
        text="Failure_Rate_Pct",
        color="Type",
        hover_data=["Total_Units", "Failures"],
        color_discrete_map={"L": "#f59e0b", "M": "#38bdf8", "H": "#22c55e"},
        title="Failure Rate (%) by Machine Quality Type (L / M / H)",
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(
        yaxis_title="Failure Rate (%)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_torque_speed_operating_envelope(df: pd.DataFrame) -> go.Figure:
    """Plot Rotational Speed vs Torque colored by Machine failure (if present)."""
    sample_df = df.sample(n=min(2500, len(df)), random_state=42) if len(df) > 2500 else df.copy()
    if TARGET_COLUMN in sample_df.columns:
        sample_df = sample_df.copy()
        sample_df["Outcome"] = sample_df[TARGET_COLUMN].map({0: "Normal", 1: "Machine Failure"})
        color_col = "Outcome"
        color_map = {"Normal": "#38bdf8", "Machine Failure": "#ef4444"}
    else:
        color_col = None
        color_map = None

    fig = px.scatter(
        sample_df,
        x="Rotational speed [rpm]",
        y="Torque [Nm]",
        color=color_col,
        color_discrete_map=color_map,
        opacity=0.65,
        title="Operating Envelope: Rotational Speed vs Torque",
        hover_data=[c for c in ["Type", "Air temperature [K]", "Tool wear [min]"] if c in sample_df.columns],
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig

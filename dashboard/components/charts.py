"""Reusable Plotly visualization builders for the SmartEquip AI dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_confusion_matrix(cm: dict[str, int]) -> go.Figure:
    """Plot a 2x2 confusion matrix heatmap from tn/fp/fn/tp counts."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal (0)", "Predicted Failure (1)"],
            y=["Actual Normal (0)", "Actual Failure (1)"],
            text=[[str(cm["tn"]), str(cm["fp"])], [str(cm["fn"]), str(cm["tp"])]],
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Held-Out Test Set)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_roc_and_pr_curves(curves: dict[str, Any], roc_auc: float, pr_auc: float) -> go.Figure:
    """Plot side-by-side ROC and Precision-Recall curves."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"ROC Curve (AUC = {roc_auc:.3f})", f"Precision-Recall Curve (AP = {pr_auc:.3f})"),
    )
    roc = curves.get("roc", {})
    pr = curves.get("pr", {})

    fig.add_trace(
        go.Scatter(x=roc.get("fpr", []), y=roc.get("tpr", []), mode="lines", name="ROC", line=dict(color="#38bdf8", width=2.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#64748b", dash="dash")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=pr.get("recall", []), y=pr.get("precision", []), mode="lines", name="PR Curve", line=dict(color="#22c55e", width=2.5)),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        showlegend=False,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_feature_importances(importances: list[dict[str, Any]]) -> go.Figure:
    """Plot Random Forest feature importances horizontally."""
    df = pd.DataFrame(importances).sort_values("importance", ascending=True)
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Tealgrn",
        title="Random Forest Feature Importance (Gini Importance)",
    )
    fig.update_layout(
        xaxis_title="Relative Importance",
        yaxis_title="",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        coloraxis_showscale=False,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_anomaly_score_distribution(scored_df: pd.DataFrame) -> go.Figure:
    """Plot Isolation Forest decision scores colored by Normal vs Anomalous."""
    fig = px.histogram(
        scored_df,
        x="decision_score",
        color="anomaly_label",
        nbins=50,
        barmode="overlay",
        opacity=0.8,
        color_discrete_map={"Normal": "#38bdf8", "Anomalous": "#ef4444"},
        title="Isolation Forest Decision Score Distribution (< 0 indicates anomaly)",
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#fbbf24", annotation_text="Threshold (0.0)")
    fig.update_layout(
        xaxis_title="Decision Function Score",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_health_status_donut(equipment_list: list[dict[str, Any]]) -> go.Figure:
    """Plot fleet health distribution across Normal, Warning, Critical."""
    statuses = [e.get("status", "Normal") for e in equipment_list]
    counts = pd.Series(statuses).value_counts()
    labels = ["Normal", "Warning", "Critical"]
    values = [int(counts.get(lbl, 0)) for lbl in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=["#22c55e", "#f59e0b", "#ef4444"]),
            )
        ]
    )
    fig.update_layout(
        title="Fleet Health Status Distribution",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def plot_monitoring_telemetry(history_df: pd.DataFrame) -> go.Figure:
    """Plot historical or simulated monitoring trends for sensor and ML signals."""
    ordered = history_df.sort_values("id", ascending=True).copy()
    ordered["step"] = range(1, len(ordered) + 1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Sensor Telemetry (Torque [Nm] & Tool Wear [min])",
            "ML Signals (Failure Probability & Relative Anomaly Index)",
        ),
    )

    fig.add_trace(
        go.Scatter(x=ordered["step"], y=ordered["torque_nm"], name="Torque [Nm]", line=dict(color="#38bdf8")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=ordered["step"], y=ordered["tool_wear_min"], name="Tool wear [min]", line=dict(color="#a855f7")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["step"],
            y=ordered["failure_probability"],
            name="Failure Probability",
            line=dict(color="#ef4444"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["step"],
            y=ordered["anomaly_index"],
            name="Anomaly Index",
            line=dict(color="#f59e0b", dash="dot"),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=480,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0),
    )
    return fig

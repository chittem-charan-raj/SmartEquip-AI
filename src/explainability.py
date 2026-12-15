"""Local per-prediction feature contribution analysis for SmartEquip AI."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def compute_local_feature_contributions(
    model: Any,
    feature_row: pd.DataFrame,
    baseline_df: pd.DataFrame,
    feature_columns: list[str],
) -> list[dict[str, Any]]:
    """Compute directional risk contributions by baseline-substitution sensitivity.

    For each feature, compares P(fail) on the actual input row against P(fail)
    when that single feature is replaced by its healthy baseline median.
    Positive delta means the current sensor value increases failure risk.
    """
    row = feature_row[feature_columns].iloc[[0]].copy()
    base_prob = float(model.predict_proba(row)[0][1])

    contributions: list[dict[str, Any]] = []
    for col in feature_columns:
        perturbed = row.copy()
        if pd.api.types.is_numeric_dtype(baseline_df[col]):
            ref_val = float(baseline_df[col].median())
        else:
            ref_val = baseline_df[col].mode().iloc[0]
        perturbed[col] = ref_val
        counterfactual_prob = float(model.predict_proba(perturbed)[0][1])
        delta = base_prob - counterfactual_prob
        contributions.append(
            {
                "feature": col,
                "actual_value": row[col].iloc[0],
                "baseline_median": ref_val,
                "risk_contribution": round(delta, 4),
                "abs_impact": round(abs(delta), 4),
                "direction": "Increases Risk" if delta > 0.001 else ("Reduces Risk" if delta < -0.001 else "Neutral"),
            }
        )

    contributions.sort(key=lambda x: x["abs_impact"], reverse=True)
    return contributions

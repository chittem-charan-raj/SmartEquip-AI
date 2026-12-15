"""Statistical covariate drift detection (PSI + Kolmogorov-Smirnov) for live telemetry."""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy import stats


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and live feature arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 5 or len(actual) < 5:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(expected, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def evaluate_feature_drift(
    baseline_df: pd.DataFrame,
    live_df: pd.DataFrame,
    feature_cols: List[str],
) -> Dict[str, Any]:
    """Compare live telemetry against training baseline using PSI and two-sample KS test."""
    results: List[Dict[str, Any]] = []
    for col in feature_cols:
        if col not in baseline_df.columns or col not in live_df.columns:
            continue
        base_vals = pd.to_numeric(baseline_df[col], errors="coerce").dropna().to_numpy()
        live_vals = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy()
        if len(base_vals) < 5 or len(live_vals) < 5:
            continue

        psi = compute_psi(base_vals, live_vals)
        ks_stat, p_val = stats.ks_2samp(base_vals, live_vals)

        if psi >= 0.25 or (ks_stat >= 0.35 and p_val < 0.01):
            status = "Significant Drift"
        elif psi >= 0.10 or (ks_stat >= 0.20 and p_val < 0.05):
            status = "Moderate Drift"
        else:
            status = "Stable"

        results.append(
            {
                "feature": col,
                "baseline_mean": round(float(np.mean(base_vals)), 3),
                "live_mean": round(float(np.mean(live_vals)), 3),
                "psi": psi,
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 4),
                "drift_status": status,
            }
        )

    n_sig = sum(1 for r in results if r["drift_status"] == "Significant Drift")
    n_mod = sum(1 for r in results if r["drift_status"] == "Moderate Drift")
    overall = "Significant Drift" if n_sig > 0 else ("Moderate Drift" if n_mod > 0 else "Stable")

    return {
        "overall_status": overall,
        "features_checked": len(results),
        "significant_drift_count": n_sig,
        "moderate_drift_count": n_mod,
        "feature_reports": results,
    }

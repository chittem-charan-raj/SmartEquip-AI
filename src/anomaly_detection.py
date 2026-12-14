"""Unsupervised anomaly detection using Isolation Forest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import ANOMALY_MODEL_PATH, ensure_directories


def decision_to_anomaly_index(decision_scores: np.ndarray) -> np.ndarray:
    """Map Isolation Forest decision_function scores to a [0, 1] relative anomaly index.

    In sklearn's IsolationForest, decision_function < 0 corresponds to an anomaly
    (predict == -1) and > 0 corresponds to an inlier (predict == 1).
    Using a logistic transform centered at 0 maps decision_score == 0 to 0.50,
    negative scores to (0.50, 1.0), and positive scores to (0.0, 0.50).

    Note: This is a relative statistical deviation score, NOT a physical failure probability.
    """
    clipped = np.clip(decision_scores, -2.0, 2.0)
    return 1.0 / (1.0 + np.exp(10.0 * clipped))


def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = 0.04,
    n_estimators: int = 200,
    random_state: int = 42,
) -> IsolationForest:
    """Train an unsupervised Isolation Forest model on preprocessed sensor features."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def score_anomalies(model: IsolationForest, X: np.ndarray) -> pd.DataFrame:
    """Run Isolation Forest inference and return anomaly labels and scores."""
    raw_preds = model.predict(X)  # -1 = anomaly, 1 = normal
    decision_scores = model.decision_function(X)
    anomaly_index = decision_to_anomaly_index(decision_scores)
    is_anomaly = raw_preds == -1

    return pd.DataFrame(
        {
            "is_anomaly": is_anomaly,
            "anomaly_label": np.where(is_anomaly, "Anomalous", "Normal"),
            "decision_score": np.round(decision_scores, 5),
            "anomaly_index": np.round(anomaly_index, 4),
        }
    )


def evaluate_anomaly_detector(
    model: IsolationForest,
    X_test: np.ndarray,
    y_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize Isolation Forest behavior on held-out test records.

    If y_test is provided, reports observational overlap with Machine failure labels
    while emphasizing that statistical anomalies are not equivalent to proven faults.
    """
    scored = score_anomalies(model, X_test)
    n_total = int(len(scored))
    n_anomalies = int(scored["is_anomaly"].sum())

    summary: dict[str, Any] = {
        "total_evaluated": n_total,
        "anomalies_detected": n_anomalies,
        "anomaly_rate": float(n_anomalies / n_total) if n_total else 0.0,
        "mean_decision_score": float(scored["decision_score"].mean()),
        "min_decision_score": float(scored["decision_score"].min()),
        "max_decision_score": float(scored["decision_score"].max()),
        "mean_anomaly_index": float(scored["anomaly_index"].mean()),
        "disclaimer": (
            "Isolation Forest identifies statistical deviations in multivariate sensor space. "
            "An anomalous reading indicates unusual operating behavior and does not by itself "
            "prove a physical machine failure."
        ),
    }

    if y_test is not None and len(y_test) == n_total:
        y_arr = np.asarray(y_test, dtype=int)
        anom_mask = scored["is_anomaly"].to_numpy()
        fail_mask = y_arr == 1
        failures_total = int(fail_mask.sum())
        failures_flagged = int((anom_mask & fail_mask).sum())
        normal_flagged = int((anom_mask & ~fail_mask).sum())
        summary["observational_overlap"] = {
            "actual_failures_in_test": failures_total,
            "failures_flagged_as_anomalous": failures_flagged,
            "failure_anomaly_capture_rate": (
                float(failures_flagged / failures_total) if failures_total else 0.0
            ),
            "normal_readings_flagged_as_anomalous": normal_flagged,
        }

    return summary


def save_anomaly_model(model: IsolationForest, path: Path | None = None) -> Path:
    """Save trained Isolation Forest model via joblib."""
    ensure_directories()
    destination = path or ANOMALY_MODEL_PATH
    joblib.dump(model, destination)
    return destination


def load_anomaly_model(path: Path | None = None) -> IsolationForest:
    """Load persisted Isolation Forest model."""
    source = path or ANOMALY_MODEL_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Anomaly detection model not found at {source}. Run the training pipeline first."
        )
    return joblib.load(source)

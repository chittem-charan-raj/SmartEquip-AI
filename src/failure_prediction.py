"""Supervised machine failure classification using Random Forest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FAILURE_MODEL_PATH, ensure_directories


def train_failure_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    max_depth: int = 14,
    min_samples_leaf: int = 2,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a class-balanced Random Forest classifier on leak-free sensor features."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict_failures(
    model: RandomForestClassifier,
    X: np.ndarray,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Predict failure probability and binary failure risk label at the given threshold."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("Decision threshold must be strictly between 0.0 and 1.0.")

    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    return pd.DataFrame(
        {
            "failure_probability": np.round(probs, 4),
            "predicted_failure": preds,
            "prediction_label": np.where(preds == 1, "Failure Risk", "Normal Operation"),
        }
    )


def evaluate_failure_classifier(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate Random Forest classifier on held-out test set using real predictions."""
    y_true = np.asarray(y_test, dtype=int)
    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fpr, tpr, _ = roc_curve(y_true, probs)
    prec_curve, rec_curve, pr_thresholds = precision_recall_curve(y_true, probs)

    # Identify F1-optimal threshold on precision-recall curve for diagnostic comparison
    f1_scores = (2 * prec_curve[:-1] * rec_curve[:-1]) / np.maximum(
        prec_curve[:-1] + rec_curve[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
    best_threshold = float(pr_thresholds[best_idx]) if len(pr_thresholds) > 0 else 0.5
    best_f1 = float(f1_scores[best_idx]) if len(f1_scores) > 0 else 0.0

    importances = sorted(
        [
            {"feature": name, "importance": float(imp)}
            for name, imp in zip(feature_names, model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    cls_report = classification_report(
        y_true,
        y_pred,
        target_names=["No Failure (0)", "Machine Failure (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "test_samples": int(len(y_true)),
        "positive_samples": int(y_true.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": cls_report,
        "feature_importances": importances,
        "optimal_f1_reference": {
            "threshold": round(best_threshold, 4),
            "f1_score": round(best_f1, 4),
        },
        "curves": {
            "roc": {"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr]},
            "pr": {
                "precision": [float(x) for x in prec_curve],
                "recall": [float(x) for x in rec_curve],
            },
        },
    }


def save_failure_model(model: RandomForestClassifier, path: Path | None = None) -> Path:
    """Save trained Random Forest model via joblib."""
    ensure_directories()
    destination = path or FAILURE_MODEL_PATH
    joblib.dump(model, destination)
    return destination


def load_failure_model(path: Path | None = None) -> RandomForestClassifier:
    """Load persisted Random Forest model."""
    source = path or FAILURE_MODEL_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Failure prediction model not found at {source}. Run the training pipeline first."
        )
    return joblib.load(source)

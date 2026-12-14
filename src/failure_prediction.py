"""Supervised machine failure classification using Random Forest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import StratifiedKFold, cross_validate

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


def run_cross_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Stratified K-Fold cross-validation on the training split to verify stability."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    estimator = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    results = cross_validate(estimator, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    summary: dict[str, Any] = {"n_splits": int(n_splits)}
    for metric_name in scoring:
        scores = results[f"test_{metric_name}"]
        summary[f"{metric_name}_mean"] = round(float(np.mean(scores)), 4)
        summary[f"{metric_name}_std"] = round(float(np.std(scores)), 4)
    return summary


def evaluate_baseline_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and evaluate a balanced Logistic Regression baseline for comparison."""
    baseline = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    baseline.fit(X_train, y_train)
    probs = baseline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)

    return {
        "model_name": "LogisticRegression (class_weight='balanced')",
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
    }


def analyze_threshold_tradeoffs(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Compute precision, recall, F1, and confusion counts across multiple probability thresholds."""
    rows: list[dict[str, Any]] = []
    for thresh in thresholds:
        y_pred = (probs >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        rows.append(
            {
                "threshold": round(float(thresh), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return rows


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

    candidate_thresholds = sorted({0.35, 0.50, round(best_threshold, 4)})
    threshold_analysis = analyze_threshold_tradeoffs(y_true, probs, candidate_thresholds)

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
        "threshold_analysis": threshold_analysis,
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
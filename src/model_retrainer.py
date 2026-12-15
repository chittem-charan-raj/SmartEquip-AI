"""Closed-loop candidate model retraining and validation for drifted telemetry."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


def retrain_candidate_classifier(
    baseline_df: pd.DataFrame,
    live_df: pd.DataFrame | None = None,
    artifact_dir: Path = Path("models"),
    promote: bool = False,
) -> dict[str, Any]:
    """Train a candidate RandomForest model on baseline + live telemetry and compare metrics."""
    feature_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    target_col = "Machine failure"

    train_df = baseline_df[feature_cols + [target_col]].dropna().copy()

    # If live telemetry exists without ground-truth labels, pseudo-label high-stress regimes
    if live_df is not None and len(live_df) >= 5:
        usable = live_df[[c for c in feature_cols if c in live_df.columns]].dropna().copy()
        if len(usable) >= 5 and set(feature_cols).issubset(usable.columns):
            # Conservative domain pseudo-label: extreme torque * tool_wear overstrain
            power_strain = usable["Torque [Nm]"] * usable["Tool wear [min]"]
            usable[target_col] = (power_strain > 11500).astype(int)
            train_df = pd.concat([train_df, usable], ignore_index=True)

    X = train_df[feature_cols]
    y = train_df[target_col].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidate = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    candidate.fit(X_train, y_train)

    val_probs = candidate.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)
    cand_f1 = round(float(f1_score(y_val, val_preds, zero_division=0)), 4)
    cand_auc = round(float(roc_auc_score(y_val, val_probs)), 4)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    cand_path = artifact_dir / f"rf_candidate_{ts}.joblib"
    joblib.dump(candidate, cand_path)

    promoted_path = None
    if promote:
        promoted_path = artifact_dir / "rf_drifted_promoted.joblib"
        joblib.dump(candidate, promoted_path)

    return {
        "candidate_artifact": str(cand_path),
        "promoted_artifact": str(promoted_path) if promoted_path else None,
        "training_rows": int(len(train_df)),
        "validation_f1": cand_f1,
        "validation_roc_auc": cand_auc,
        "promoted": bool(promote),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

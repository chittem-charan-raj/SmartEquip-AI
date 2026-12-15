"""Closed-loop champion-vs-challenger model retraining, promotion gating, and rollback."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COL = "Machine failure"
PROD_MODEL_PATH = Path("models/champion_rf_classifier.joblib")
BACKUP_DIR = Path("models/backups")


def _prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    clean = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
    return clean[FEATURE_COLS], clean[TARGET_COL].astype(int)


def retrain_candidate_classifier(
    base_df: pd.DataFrame,
    live_df: pd.DataFrame | None = None,
    promote: bool = False,
    min_f1_threshold: float = 0.80,
    min_auc_threshold: float = 0.90,
) -> dict[str, Any]:
    """Train a candidate Random Forest and compare against the baseline champion on an independent holdout."""
    X_base, y_base = _prepare_xy(base_df)
    X_train_base, X_holdout, y_train_base, y_holdout = train_test_split(
        X_base, y_base, test_size=0.20, random_state=42, stratify=y_base
    )

    # Baseline (Champion) model trained strictly on historical baseline training split
    if PROD_MODEL_PATH.exists():
        champion_model = joblib.load(PROD_MODEL_PATH)
    else:
        champion_model = RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced", n_jobs=-1
        )
        champion_model.fit(X_train_base, y_train_base)
        PROD_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(champion_model, PROD_MODEL_PATH)

    champ_preds = champion_model.predict(X_holdout)
    champ_probs = champion_model.predict_proba(X_holdout)[:, 1]
    champ_metrics = {
        "accuracy": round(float(accuracy_score(y_holdout, champ_preds)), 4),
        "f1": round(float(f1_score(y_holdout, champ_preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_holdout, champ_probs)), 4),
    }

    # Combine historical training split with labeled live telemetry (if available), keeping X_holdout untouched
    X_cand_train = X_train_base.copy()
    y_cand_train = y_train_base.copy()
    live_rows_used = 0
    if live_df is not None and not live_df.empty and set(FEATURE_COLS + [TARGET_COL]).issubset(live_df.columns):
        X_live, y_live = _prepare_xy(live_df)
        if len(X_live) > 0:
            X_cand_train = pd.concat([X_cand_train, X_live], ignore_index=True)
            y_cand_train = pd.concat([y_cand_train, y_live], ignore_index=True)
            live_rows_used = len(X_live)

    candidate_model = RandomForestClassifier(
        n_estimators=200, random_state=99, class_weight="balanced", n_jobs=-1
    )
    candidate_model.fit(X_cand_train, y_cand_train)

    cand_preds = candidate_model.predict(X_holdout)
    cand_probs = candidate_model.predict_proba(X_holdout)[:, 1]
    cand_metrics = {
        "accuracy": round(float(accuracy_score(y_holdout, cand_preds)), 4),
        "f1": round(float(f1_score(y_holdout, cand_preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_holdout, cand_probs)), 4),
    }

    meets_quality_gate = (
        cand_metrics["f1"] >= min_f1_threshold
        and cand_metrics["roc_auc"] >= min_auc_threshold
        and cand_metrics["f1"] >= (champ_metrics["f1"] - 0.01)
    )

    promoted = False
    backup_created = None
    gate_reason = "Quality gate passed."
    if not meets_quality_gate:
        gate_reason = (
            f"Blocked by quality gate: Candidate F1={cand_metrics['f1']} (min {min_f1_threshold}), "
            f"AUC={cand_metrics['roc_auc']} (min {min_auc_threshold}), Baseline F1={champ_metrics['f1']}."
        )
    elif promote:
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUP_DIR / f"champion_rf_backup_{ts}.joblib"
        if PROD_MODEL_PATH.exists():
            shutil.copy2(PROD_MODEL_PATH, backup_path)
            backup_created = str(backup_path)
        joblib.dump(candidate_model, PROD_MODEL_PATH)
        promoted = True

    return {
        "training_rows": int(len(X_cand_train)),
        "live_rows_added": int(live_rows_used),
        "holdout_rows": int(len(X_holdout)),
        "baseline_metrics": champ_metrics,
        "candidate_metrics": cand_metrics,
        "validation_f1": cand_metrics["f1"],
        "validation_roc_auc": cand_metrics["roc_auc"],
        "meets_quality_gate": meets_quality_gate,
        "gate_reason": gate_reason,
        "promoted": promoted,
        "backup_artifact": backup_created,
    }


def rollback_to_previous_model() -> dict[str, Any]:
    """Restore the most recent backed-up champion model artifact."""
    if not BACKUP_DIR.exists():
        return {"rolled_back": False, "reason": "No backup directory found."}
    backups = sorted(BACKUP_DIR.glob("champion_rf_backup_*.joblib"))
    if not backups:
        return {"rolled_back": False, "reason": "No previous champion backup available for rollback."}
    latest_backup = backups[-1]
    shutil.copy2(latest_backup, PROD_MODEL_PATH)
    return {
        "rolled_back": True,
        "restored_from": str(latest_backup),
        "active_model": str(PROD_MODEL_PATH),
    }

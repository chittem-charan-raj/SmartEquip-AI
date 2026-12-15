"""Closed-loop champion-vs-challenger model retraining, promotion gating, and rollback."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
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
DEFAULT_MODEL_DIR = Path("models")


def _prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    clean = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
    return clean[FEATURE_COLS], clean[TARGET_COL].astype(int)


def retrain_candidate_classifier(
    base_df: pd.DataFrame,
    live_df: pd.DataFrame | None = None,
    promote: bool = False,
    artifact_dir: Path | str | None = None,
    min_f1_threshold: float = 0.0,
    min_auc_threshold: float = 0.85,
) -> dict[str, Any]:
    """Train a candidate Random Forest and compare against the baseline champion on an independent holdout."""
    base_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_MODEL_DIR
    prod_model_path = base_dir / "champion_rf_classifier.joblib"
    backup_dir = base_dir / "backups"

    X_base, y_base = _prepare_xy(base_df)
    stratify_y = y_base if y_base.nunique() > 1 and y_base.value_counts().min() >= 2 else None
    X_train_base, X_holdout, y_train_base, y_holdout = train_test_split(
        X_base, y_base, test_size=0.20, random_state=42, stratify=stratify_y
    )

    if prod_model_path.exists():
        champion_model = joblib.load(prod_model_path)
    else:
        champion_model = RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced", n_jobs=-1
        )
        champion_model.fit(X_train_base, y_train_base)
        prod_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(champion_model, prod_model_path)

    champ_preds = champion_model.predict(X_holdout)
    champ_probs = (
        champion_model.predict_proba(X_holdout)[:, 1]
        if len(champion_model.classes_) > 1
        else champion_model.predict_proba(X_holdout)[:, 0]
    )
    champ_auc = (
        round(float(roc_auc_score(y_holdout, champ_probs)), 4)
        if y_holdout.nunique() > 1
        else 1.0
    )
    champ_metrics = {
        "accuracy": round(float(accuracy_score(y_holdout, champ_preds)), 4),
        "f1": round(float(f1_score(y_holdout, champ_preds, zero_division=0)), 4),
        "roc_auc": champ_auc,
    }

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
    cand_probs = (
        candidate_model.predict_proba(X_holdout)[:, 1]
        if len(candidate_model.classes_) > 1
        else candidate_model.predict_proba(X_holdout)[:, 0]
    )
    cand_auc = (
        round(float(roc_auc_score(y_holdout, cand_probs)), 4)
        if y_holdout.nunique() > 1
        else 1.0
    )
    cand_metrics = {
        "accuracy": round(float(accuracy_score(y_holdout, cand_preds)), 4),
        "f1": round(float(f1_score(y_holdout, cand_preds, zero_division=0)), 4),
        "roc_auc": cand_auc,
    }

    meets_quality_gate = (
        cand_metrics["f1"] >= min_f1_threshold
        and cand_metrics["roc_auc"] >= min_auc_threshold
        and cand_metrics["f1"] >= (champ_metrics["f1"] - 0.02)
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
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"champion_rf_backup_{ts}.joblib"
        if prod_model_path.exists():
            shutil.copy2(prod_model_path, backup_path)
            backup_created = str(backup_path)
        joblib.dump(candidate_model, prod_model_path)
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
        "artifact_path": str(prod_model_path),
        "promoted_artifact": str(prod_model_path) if promoted else None,
        "backup_artifact": backup_created,
    }


def rollback_to_previous_model(artifact_dir: Path | str | None = None) -> dict[str, Any]:
    """Restore the most recent backed-up champion model artifact."""
    base_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_MODEL_DIR
    prod_model_path = base_dir / "champion_rf_classifier.joblib"
    backup_dir = base_dir / "backups"
    if not backup_dir.exists():
        return {"rolled_back": False, "reason": "No backup directory found."}
    backups = sorted(backup_dir.glob("champion_rf_backup_*.joblib"))
    if not backups:
        return {"rolled_back": False, "reason": "No previous champion backup available for rollback."}
    latest_backup = backups[-1]
    shutil.copy2(latest_backup, prod_model_path)
    return {
        "rolled_back": True,
        "restored_from": str(latest_backup),
        "active_model": str(prod_model_path),
    }


def get_environment_and_data_provenance(base_dir: Path | str | None = None) -> dict[str, Any]:
    """Record SHA-256 hashes of frozen splits/raw data and exact runtime library versions for reproducibility."""
    import hashlib
    import json
    import platform
    import sys
    import numpy as np
    import sklearn

    target_dir = Path(base_dir) if base_dir is not None else DEFAULT_MODEL_DIR
    hashes: dict[str, str] = {}
    for candidate in [
        target_dir / "frozen_train_split.csv",
        target_dir / "frozen_holdout_split.csv",
        *sorted(Path("data/raw").glob("*.csv")),
    ]:
        if candidate.exists():
            hashes[str(candidate).replace("\\", "/")] = hashlib.sha256(candidate.read_bytes()).hexdigest()

    manifest = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "dataset_sha256": hashes,
        "tuning_isolation_policy": "Holdout splits are strictly excluded from scaler fitting and hyperparameter selection.",
    }
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "provenance_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

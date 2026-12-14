"""End-to-end training, evaluation, and initialization pipeline for SmartEquip AI."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running directly as `python scripts/train_pipeline.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (
    evaluate_anomaly_detector,
    save_anomaly_model,
    train_isolation_forest,
)
from src.config import MODEL_METADATA_PATH, ensure_directories
from src.data_loader import create_sample_dataset, load_raw_ai4i_dataset, summarize_validation
from src.database import initialize_database
from src.failure_prediction import (
    evaluate_baseline_logistic_regression,
    evaluate_failure_classifier,
    run_cross_validation,
    save_failure_model,
    train_failure_classifier,
)
from src.preprocessing import (
    get_preprocessing_summary,
    prepare_train_test_splits,
    save_preprocessor,
)


def run_training_pipeline() -> dict:
    """Execute validation, preprocessing, model training, evaluation, and DB setup."""
    ensure_directories()

    print("[1/7] Loading and validating AI4I 2020 dataset (read-only)...")
    df, validation_report = load_raw_ai4i_dataset()
    create_sample_dataset(df)

    print("[2/7] Running leak-free feature engineering & stratified train/test split...")
    split = prepare_train_test_splits(df, test_size=0.2, random_state=42, save_processed=True)
    save_preprocessor(split.preprocessor)
    prep_summary = get_preprocessing_summary(split)

    print("[3/7] Training Isolation Forest (unsupervised anomaly detector)...")
    iso_model = train_isolation_forest(split.X_train_transformed, contamination=0.04, random_state=42)
    save_anomaly_model(iso_model)
    iso_eval = evaluate_anomaly_detector(iso_model, split.X_test_transformed, split.y_test)

    print("[4/7] Running 5-fold Stratified Cross-Validation for Random Forest...")
    cv_summary = run_cross_validation(split.X_train_transformed, split.y_train, n_splits=5, random_state=42)

    print("[5/7] Training Random Forest & evaluating against Logistic Regression baseline...")
    baseline_eval = evaluate_baseline_logistic_regression(
        split.X_train_transformed,
        split.y_train,
        split.X_test_transformed,
        split.y_test,
        random_state=42,
    )
    rf_model = train_failure_classifier(split.X_train_transformed, split.y_train, random_state=42)
    save_failure_model(rf_model)
    rf_eval = evaluate_failure_classifier(
        rf_model,
        split.X_test_transformed,
        split.y_test,
        feature_names=split.feature_names,
        threshold=0.50,
    )
    rf_eval["cross_validation"] = cv_summary
    rf_eval["baseline_comparison"] = baseline_eval

    print("[6/7] Saving real evaluation metadata...")
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_validation": summarize_validation(validation_report),
        "preprocessing": prep_summary,
        "anomaly_detector": iso_eval,
        "failure_classifier": rf_eval,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[7/7] Initializing SQLite database...")
    db_path = initialize_database(seed_defaults=True)

    print("\n=== SmartEquip AI Pipeline Complete ===")
    print(f"Database initialized at: {db_path}")
    print(f"Train samples: {prep_summary['train_samples']} | Test samples: {prep_summary['test_samples']}")
    print(
        f"5-Fold CV Random Forest -> "
        f"F1: {cv_summary['f1_mean']:.4f} +/- {cv_summary['f1_std']:.4f}, "
        f"ROC-AUC: {cv_summary['roc_auc_mean']:.4f}, "
        f"PR-AUC: {cv_summary['pr_auc_mean']:.4f}"
    )
    print(
        f"Baseline Logistic Regression Test -> "
        f"Precision: {baseline_eval['precision']:.4f}, "
        f"Recall: {baseline_eval['recall']:.4f}, "
        f"F1: {baseline_eval['f1_score']:.4f}, "
        f"PR-AUC: {baseline_eval['pr_auc']:.4f}"
    )
    print(
        f"Random Forest Test Metrics -> "
        f"Accuracy: {rf_eval['accuracy']:.4f}, "
        f"Precision: {rf_eval['precision']:.4f}, "
        f"Recall: {rf_eval['recall']:.4f}, "
        f"F1: {rf_eval['f1_score']:.4f}, "
        f"ROC-AUC: {rf_eval['roc_auc']:.4f}, "
        f"PR-AUC: {rf_eval['pr_auc']:.4f}"
    )
    print(
        f"Isolation Forest Test Anomaly Rate: {iso_eval['anomaly_rate']*100:.2f}% "
        f"({iso_eval['anomalies_detected']}/{iso_eval['total_evaluated']})"
    )
    return metadata


if __name__ == "__main__":
    run_training_pipeline()
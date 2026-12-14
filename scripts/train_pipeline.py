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
from src.bearing_model import train_and_save_bearing_pipeline
from src.hydraulic_model import train_and_save_hydraulic_pipeline
from src.config import MODEL_METADATA_PATH, ensure_directories
from src.data_loader import create_sample_dataset, load_raw_ai4i_dataset, summarize_validation
from src.database import initialize_database
from src.failure_prediction import (
    derive_root_cause_labels,
    evaluate_baseline_logistic_regression,
    evaluate_failure_classifier,
    evaluate_fault_diagnosis_classifier,
    run_cross_validation,
    save_failure_model,
    save_fault_diagnosis_model,
    train_failure_classifier,
    train_fault_diagnosis_classifier,
)
from src.preprocessing import (
    clean_sensor_records,
    get_preprocessing_summary,
    prepare_train_test_splits,
    save_preprocessor,
)


def run_training_pipeline() -> dict:
    """Execute validation, preprocessing, model training, evaluation, and DB setup."""
    ensure_directories()

    print("[1/9] Loading and validating AI4I 2020 dataset (read-only)...")
    df, validation_report = load_raw_ai4i_dataset()
    create_sample_dataset(df)

    print("[2/9] Running leak-free feature engineering & stratified train/test split...")
    split = prepare_train_test_splits(df, test_size=0.2, random_state=42, save_processed=True)
    save_preprocessor(split.preprocessor)
    prep_summary = get_preprocessing_summary(split)

    print("[3/9] Training Isolation Forest (unsupervised anomaly detector)...")
    iso_model = train_isolation_forest(split.X_train_transformed, contamination=0.04, random_state=42)
    save_anomaly_model(iso_model)
    iso_eval = evaluate_anomaly_detector(iso_model, split.X_test_transformed, split.y_test)

    print("[4/9] Running 5-fold Stratified Cross-Validation for Random Forest...")
    cv_summary = run_cross_validation(split.X_train_transformed, split.y_train, n_splits=5, random_state=42)

    print("[5/9] Training Random Forest & evaluating against Logistic Regression baseline...")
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

    print("[6/9] Training secondary Multi-Class Root-Cause Fault Diagnosis Random Forest...")
    cleaned_df, _ = clean_sensor_records(df, require_target=True)
    train_fail_mask = split.y_train == 1
    test_fail_mask = split.y_test == 1
    train_failure_rows = cleaned_df.iloc[split.train_indices[train_fail_mask]]
    test_failure_rows = cleaned_df.iloc[split.test_indices[test_fail_mask]]

    y_train_fault = derive_root_cause_labels(train_failure_rows)
    y_test_fault = derive_root_cause_labels(test_failure_rows)
    fault_model = train_fault_diagnosis_classifier(
        split.X_train_transformed[train_fail_mask],
        y_train_fault,
        random_state=42,
    )
    save_fault_diagnosis_model(fault_model)
    fault_eval = evaluate_fault_diagnosis_classifier(
        fault_model,
        split.X_test_transformed[test_fail_mask],
        y_test_fault,
    )

    print("[7/9] Training Bearing Systems (NASA IMS) & Hydraulic Systems (UCI ZeMA) ML Pipelines...")
    bearing_eval = train_and_save_bearing_pipeline(n_samples=4000, random_state=42, save_artifacts=True)
    hydraulic_eval = train_and_save_hydraulic_pipeline(random_state=42, save_artifacts=True)

    print("[8/9] Saving real evaluation metadata...")
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_validation": summarize_validation(validation_report),
        "preprocessing": prep_summary,
        "anomaly_detector": iso_eval,
        "failure_classifier": rf_eval,
        "fault_diagnosis_classifier": fault_eval,
        "bearing_pipeline": bearing_eval,
        "hydraulic_pipeline": hydraulic_eval,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("[9/9] Initializing SQLite database...")
    db_path = initialize_database(seed_defaults=True)

    print("\n=== SmartEquip AI Pipeline Complete ===")
    print(f"Database initialized at: {db_path}")
    print(f"Train samples: {prep_summary['train_samples']} | Test samples: {prep_summary['test_samples']}")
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
        f"Fault Diagnosis Test Metrics ({fault_eval['test_failure_samples']} failure rows) -> "
        f"Accuracy: {fault_eval['accuracy']:.4f}, Macro-F1: {fault_eval['macro_f1']:.4f}"
    )
    print(
        f"Bearing Vibration RF Test -> "
        f"Accuracy: {bearing_eval['failure_classifier']['accuracy']:.4f}, "
        f"F1: {bearing_eval['failure_classifier']['f1_score']:.4f}, "
        f"ROC-AUC: {bearing_eval['failure_classifier']['roc_auc']:.4f}"
    )
    print(
        f"Hydraulic Systems RF Test -> "
        f"Accuracy: {hydraulic_eval['failure_classifier']['accuracy']:.4f}, "
        f"F1: {hydraulic_eval['failure_classifier']['f1_score']:.4f}, "
        f"ROC-AUC: {hydraulic_eval['failure_classifier']['roc_auc']:.4f}, "
        f"Component Diagnosis Macro-F1: {hydraulic_eval['fault_diagnosis_classifier']['macro_f1']:.4f}"
    )
    return metadata


if __name__ == "__main__":
    run_training_pipeline()

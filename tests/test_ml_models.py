"""Tests for Isolation Forest anomaly detection and Random Forest failure prediction."""

from __future__ import annotations

import pandas as pd

from src.anomaly_detection import load_anomaly_model, score_anomalies
from src.data_loader import load_raw_ai4i_dataset
from src.failure_prediction import evaluate_failure_classifier, load_failure_model, predict_failures
from src.preprocessing import load_preprocessor, prepare_train_test_splits, transform_for_inference


def test_saved_models_load_and_infer() -> None:
    preprocessor = load_preprocessor()
    iso_model = load_anomaly_model()
    rf_model = load_failure_model()

    sample = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.5,
                "Process temperature [K]": 308.8,
                "Rotational speed [rpm]": 1520,
                "Torque [Nm]": 41.0,
                "Tool wear [min]": 35,
            },
            {
                "Type": "L",
                "Air temperature [K]": 303.8,
                "Process temperature [K]": 311.9,
                "Rotational speed [rpm]": 1260,
                "Torque [Nm]": 66.0,
                "Tool wear [min]": 235,
            },
        ]
    )
    _, X_mat, valid_idx = transform_for_inference(sample, preprocessor)
    assert valid_idx == [0, 1]

    anom_df = score_anomalies(iso_model, X_mat)
    assert list(anom_df.columns) == ["is_anomaly", "anomaly_label", "decision_score", "anomaly_index"]
    assert len(anom_df) == 2

    fail_df = predict_failures(rf_model, X_mat, threshold=0.50)
    assert list(fail_df.columns) == ["failure_probability", "predicted_failure", "prediction_label"]
    assert 0.0 <= fail_df.loc[0, "failure_probability"] <= 1.0
    assert fail_df.loc[1, "failure_probability"] > fail_df.loc[0, "failure_probability"]


def test_real_test_evaluation_metrics_are_valid() -> None:
    df, _ = load_raw_ai4i_dataset()
    split = prepare_train_test_splits(df, test_size=0.2, random_state=42, save_processed=False)
    rf_model = load_failure_model()
    metrics = evaluate_failure_classifier(
        rf_model,
        split.X_test_transformed,
        split.y_test,
        feature_names=split.feature_names,
    )
    assert 0.0 < metrics["precision"] <= 1.0
    assert 0.0 < metrics["recall"] <= 1.0
    assert metrics["roc_auc"] > 0.90

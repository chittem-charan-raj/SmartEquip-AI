"""Tests for root-cause fault diagnosis, local prediction explainability, and bearing ML pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.bearing_model import (
    generate_bearing_dataset,
    load_bearing_artifacts,
    score_bearing_readings,
    validate_bearing_dataframe,
)
from src.failure_prediction import (
    GENERAL_FAULT_LABEL,
    ROOT_CAUSE_SUBTYPE_LABELS,
    derive_root_cause_labels,
    diagnose_single_fault,
    explain_single_prediction,
    load_failure_model,
    load_fault_diagnosis_model,
)
from src.preprocessing import extract_feature_names, load_preprocessor, transform_for_inference


def test_derive_root_cause_labels_maps_subtypes_and_general() -> None:
    df = pd.DataFrame(
        [
            {"TWF": 1, "HDF": 0, "PWF": 0, "OSF": 0},
            {"TWF": 0, "HDF": 1, "PWF": 0, "OSF": 0},
            {"TWF": 0, "HDF": 0, "PWF": 1, "OSF": 0},
            {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 1},
            {"TWF": 1, "HDF": 0, "PWF": 0, "OSF": 1},
            {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0},
        ]
    )
    labels = list(derive_root_cause_labels(df))
    assert labels == [
        ROOT_CAUSE_SUBTYPE_LABELS["TWF"],
        ROOT_CAUSE_SUBTYPE_LABELS["HDF"],
        ROOT_CAUSE_SUBTYPE_LABELS["PWF"],
        ROOT_CAUSE_SUBTYPE_LABELS["OSF"],
        GENERAL_FAULT_LABEL,
        GENERAL_FAULT_LABEL,
    ]


def test_fault_diagnosis_and_local_explainability() -> None:
    preprocessor = load_preprocessor()
    rf_model = load_failure_model()
    fault_model = load_fault_diagnosis_model()
    feature_names = extract_feature_names(preprocessor)

    high_overstrain = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 303.5,
                "Process temperature [K]": 311.6,
                "Rotational speed [rpm]": 1240,
                "Torque [Nm]": 68.0,
                "Tool wear [min]": 235,
            }
        ]
    )
    featured_df, X_mat, _ = transform_for_inference(high_overstrain, preprocessor)
    diag = diagnose_single_fault(fault_model, X_mat)
    assert diag["probable_fault_mode"] in set(fault_model.classes_)
    assert 0.0 < diag["confidence"] <= 1.0
    assert abs(sum(diag["class_probabilities"].values()) - 1.0) < 0.02

    raw_map = {
        "Air temperature [K]": float(featured_df.loc[0, "Air temperature [K]"]),
        "Process temperature [K]": float(featured_df.loc[0, "Process temperature [K]"]),
        "Rotational speed [rpm]": float(featured_df.loc[0, "Rotational speed [rpm]"]),
        "Torque [Nm]": float(featured_df.loc[0, "Torque [Nm]"]),
        "Tool wear [min]": float(featured_df.loc[0, "Tool wear [min]"]),
        "Temp_diff_K": float(featured_df.loc[0, "Temp_diff_K"]),
        "Mechanical_power_W": float(featured_df.loc[0, "Mechanical_power_W"]),
        "Wear_torque_strain": float(featured_df.loc[0, "Wear_torque_strain"]),
        "Temp_ratio": float(featured_df.loc[0, "Temp_ratio"]),
    }

    top_4 = explain_single_prediction(
        rf_model,
        X_mat,
        feature_names=feature_names,
        raw_feature_values=raw_map,
        top_k=4,
    )
    assert len(top_4) == 4
    assert all({"feature", "value", "contribution"} == set(item.keys()) for item in top_4)

    # Verify determinism and full-feature contribution additivity
    all_contribs = explain_single_prediction(
        rf_model,
        X_mat,
        feature_names=feature_names,
        raw_feature_values=raw_map,
        top_k=len(feature_names),
    )
    prior_p = float(
        np.mean(
            [
                tree.tree_.value[0, 0, 1] / np.sum(tree.tree_.value[0, 0])
                for tree in rf_model.estimators_
            ]
        )
    )
    pred_p = float(rf_model.predict_proba(X_mat)[0, 1])
    sum_contrib = sum(item["contribution"] for item in all_contribs)
    assert abs((prior_p + sum_contrib) - pred_p) < 1e-3


def test_bearing_dataset_validation_and_ml_inference() -> None:
    df = generate_bearing_dataset(n_samples=200, fault_ratio=0.1, random_state=7)
    assert validate_bearing_dataframe(df, require_target=True) == []

    bad_errors = validate_bearing_dataframe(df.drop(columns=["Kurtosis"]), require_target=False)
    assert len(bad_errors) == 1

    load_bearing_artifacts()
    probe = pd.DataFrame(
        [
            {
                "RMS vibration [mm/s]": 1.6,
                "Peak-to-peak acceleration [g]": 1.4,
                "Bearing housing temperature [K]": 312.0,
                "Shaft speed [rpm]": 1750.0,
                "Kurtosis": 3.0,
            },
            {
                "RMS vibration [mm/s]": 8.9,
                "Peak-to-peak acceleration [g]": 13.5,
                "Bearing housing temperature [K]": 352.0,
                "Shaft speed [rpm]": 2200.0,
                "Kurtosis": 8.4,
            },
        ]
    )
    _, _, _, anom_df, fail_df = score_bearing_readings(probe, threshold=0.50)
    assert fail_df.loc[0, "failure_probability"] < 0.2
    assert fail_df.loc[1, "failure_probability"] > 0.8
    assert bool(anom_df.loc[1, "is_anomaly"]) is True

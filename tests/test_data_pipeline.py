"""Unit tests for data loading, validation, feature engineering, and leak-free preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import FAILURE_SUBTYPE_COLUMNS, IDENTIFIER_COLUMNS, TARGET_COLUMN
from src.data_loader import load_raw_ai4i_dataset, validate_dataset
from src.feature_engineering import engineer_features
from src.preprocessing import LEAKAGE_COLUMNS, prepare_feature_frame, prepare_train_test_splits


def test_raw_dataset_loads_and_validates() -> None:
    df, report = load_raw_ai4i_dataset()
    assert report.is_valid is True
    assert report.row_count == 10000
    assert report.has_target_column is True
    assert report.has_subtype_columns is True
    assert len(df) == 10000


def test_validation_catches_missing_columns() -> None:
    bad_df = pd.DataFrame({"Air temperature [K]": [300.0]})
    report = validate_dataset(bad_df, require_target=True)
    assert report.is_valid is False
    assert len(report.errors) >= 1


def test_feature_engineering_outputs() -> None:
    df = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500.0,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100.0,
            }
        ]
    )
    out = engineer_features(df)
    assert out.loc[0, "Temp_diff_K"] == pytest.approx(10.0)
    assert out.loc[0, "Mechanical_power_W"] == pytest.approx(40.0 * (1500.0 * 2 * 3.141592653589793 / 60.0), rel=1e-4)
    assert out.loc[0, "Wear_torque_strain"] == pytest.approx(4000.0)


def test_preprocessing_excludes_all_leakage_columns() -> None:
    df, _ = load_raw_ai4i_dataset()
    featured = prepare_feature_frame(df.head(50))
    for col in IDENTIFIER_COLUMNS + FAILURE_SUBTYPE_COLUMNS + [TARGET_COLUMN]:
        assert col not in featured.columns
    assert set(featured.columns).isdisjoint(LEAKAGE_COLUMNS)


def test_stratified_split_preserves_ratio() -> None:
    df, _ = load_raw_ai4i_dataset()
    split = prepare_train_test_splits(df, test_size=0.2, random_state=42, save_processed=False)
    assert len(split.y_train) == 8000
    assert len(split.y_test) == 2000
    assert split.y_train.mean() == pytest.approx(split.y_test.mean(), abs=0.002)

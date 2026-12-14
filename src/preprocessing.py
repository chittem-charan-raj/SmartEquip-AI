"""Leak-free preprocessing, stratified splitting, and sklearn ColumnTransformer management."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    FAILURE_SUBTYPE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    PREPROCESSOR_PATH,
    PROCESSED_DATASET_PATH,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    ensure_directories,
)
from src.feature_engineering import engineer_features

LEAKAGE_COLUMNS = set(IDENTIFIER_COLUMNS + FAILURE_SUBTYPE_COLUMNS + [TARGET_COLUMN])


@dataclass
class SplitDataset:
    """Container for leak-free stratified train/test splits."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: ColumnTransformer
    rows_dropped_for_missing: int = 0
    train_indices: np.ndarray | None = None
    test_indices: np.ndarray | None = None


def clean_sensor_records(df: pd.DataFrame, require_target: bool = False) -> tuple[pd.DataFrame, int]:
    """Drop rows with missing required values without fabricating sensor readings.

    Returns cleaned DataFrame and count of dropped rows.
    """
    required_cols = list(RAW_FEATURE_COLUMNS)
    if require_target:
        required_cols.append(TARGET_COLUMN)

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    cleaned = df.copy()
    cleaned["Type"] = cleaned["Type"].astype(str).str.strip()
    initial_len = len(cleaned)
    cleaned = cleaned.dropna(subset=required_cols).reset_index(drop=True)
    dropped = initial_len - len(cleaned)
    return cleaned, dropped


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Extract only safe raw sensor inputs and add engineered features.

    Explicitly excludes identifiers (UDI, Product ID), target (Machine failure),
    and failure subtype columns (TWF, HDF, PWF, OSF, RNF) to guarantee zero leakage.
    """
    cleaned, _ = clean_sensor_records(df, require_target=False)
    safe_raw = cleaned[RAW_FEATURE_COLUMNS].copy()
    featured = engineer_features(safe_raw)

    # Drop any row where division produced NaN (e.g. Air temperature == 0 K)
    featured = featured.dropna().reset_index(drop=True)

    # Strict leakage guard
    leaked = set(featured.columns).intersection(LEAKAGE_COLUMNS)
    if leaked:
        raise RuntimeError(f"Data leakage guard triggered! Forbidden columns present: {sorted(leaked)}")

    return featured


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for scaling and categorical encoding."""
    numeric_cols = NUMERIC_SENSOR_COLUMNS + ENGINEERED_FEATURE_COLUMNS
    categorical_cols = CATEGORICAL_FEATURE_COLUMNS

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def extract_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Retrieve clean output feature names from a fitted ColumnTransformer."""
    try:
        return [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        names: list[str] = []
        for _, transformer, cols in preprocessor.transformers_:
            if hasattr(transformer, "get_feature_names_out"):
                names.extend(str(n) for n in transformer.get_feature_names_out(cols))
            elif isinstance(cols, list):
                names.extend(cols)
        return names


def prepare_train_test_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save_processed: bool = True,
) -> SplitDataset:
    """Clean, engineer features, split stratified, and fit preprocessor ONLY on training data."""
    cleaned, dropped = clean_sensor_records(df, require_target=True)
    featured = prepare_feature_frame(cleaned)

    if len(featured) != len(cleaned):
        # Align target if engineered features produced NaN on any malformed row
        valid_idx = engineer_features(cleaned[RAW_FEATURE_COLUMNS]).dropna().index
        cleaned = cleaned.loc[valid_idx].reset_index(drop=True)
        featured = featured.reset_index(drop=True)
        dropped += len(df) - len(cleaned) - dropped

    y = cleaned[TARGET_COLUMN].astype(int).to_numpy()
    row_indices = np.arange(len(cleaned))

    X_train_raw, X_test_raw, y_train, y_test, train_idx, test_idx = train_test_split(
        featured,
        y,
        row_indices,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    X_test_transformed = preprocessor.transform(X_test_raw)
    feature_names = extract_feature_names(preprocessor)

    if save_processed:
        ensure_directories()
        processed_df = featured.copy()
        processed_df[TARGET_COLUMN] = y
        processed_df.to_csv(PROCESSED_DATASET_PATH, index=False)

    return SplitDataset(
        X_train_raw=X_train_raw.reset_index(drop=True),
        X_test_raw=X_test_raw.reset_index(drop=True),
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        preprocessor=preprocessor,
        rows_dropped_for_missing=dropped,
        train_indices=train_idx,
        test_indices=test_idx,
    )


def save_preprocessor(preprocessor: ColumnTransformer, path: Path | None = None) -> Path:
    """Persist fitted ColumnTransformer using joblib."""
    ensure_directories()
    destination = path or PREPROCESSOR_PATH
    joblib.dump(preprocessor, destination)
    return destination


def load_preprocessor(path: Path | None = None) -> ColumnTransformer:
    """Load persisted ColumnTransformer."""
    source = path or PREPROCESSOR_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Preprocessor artifact not found at {source}. Run the training pipeline first."
        )
    return joblib.load(source)


def transform_for_inference(
    df: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Prepare and transform arbitrary input records for ML inference.

    Returns:
    - featured_df: DataFrame of raw + engineered features for valid rows
    - X_matrix: Transformed numpy array ready for sklearn models
    - valid_indices: Row indices from the original df that passed non-null validation
    """
    missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input missing required columns: {', '.join(missing_cols)}")

    working = df[RAW_FEATURE_COLUMNS].copy()
    working["Type"] = working["Type"].astype(str).str.strip()
    valid_mask = working.notna().all(axis=1)
    working_valid = working[valid_mask].copy()
    if working_valid.empty:
        raise ValueError("No valid non-null sensor rows available for inference.")

    featured = engineer_features(working_valid)
    non_nan_mask = featured.notna().all(axis=1)
    featured = featured[non_nan_mask]
    valid_indices = featured.index.tolist()

    X_matrix = preprocessor.transform(featured)
    return featured.reset_index(drop=True), X_matrix, valid_indices


def get_preprocessing_summary(split: SplitDataset) -> dict[str, Any]:
    """Return summary metadata about train/test split and class balance."""
    return {
        "train_samples": int(len(split.y_train)),
        "test_samples": int(len(split.y_test)),
        "train_failure_rate": float(split.y_train.mean()),
        "test_failure_rate": float(split.y_test.mean()),
        "train_positive_count": int(split.y_train.sum()),
        "test_positive_count": int(split.y_test.sum()),
        "feature_count": int(len(split.feature_names)),
        "feature_names": split.feature_names,
        "rows_dropped_for_missing": split.rows_dropped_for_missing,
    }

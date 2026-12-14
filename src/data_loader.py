"""Dataset loading, schema validation, and sample generation for SmartEquip AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import pandas as pd

from src.config import (
    FAILURE_SUBTYPE_COLUMNS,
    NUMERIC_SENSOR_COLUMNS,
    RAW_DATASET_PATH,
    REQUIRED_INFERENCE_COLUMNS,
    SAMPLE_DATASET_PATH,
    TARGET_COLUMN,
    VALID_MACHINE_TYPES,
    ensure_directories,
)


@dataclass
class ValidationReport:
    """Structured result of dataset schema and quality validation."""

    is_valid: bool
    row_count: int
    column_count: int
    missing_counts: dict[str, int] = field(default_factory=dict)
    duplicate_count: int = 0
    has_target_column: bool = False
    has_subtype_columns: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_csv(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load a CSV dataset safely from a path or file-like stream."""
    try:
        df = pd.read_csv(source)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Dataset file not found: {source}") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The provided CSV file is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("The loaded dataset contains zero rows.")
    return df


def validate_dataset(df: pd.DataFrame, require_target: bool = False) -> ValidationReport:
    """Validate schema, types, missing values, and duplicates without mutating input."""
    errors: list[str] = []
    warnings: list[str] = []

    missing_required = [col for col in REQUIRED_INFERENCE_COLUMNS if col not in df.columns]
    if missing_required:
        errors.append(f"Missing required sensor columns: {', '.join(missing_required)}")

    has_target = TARGET_COLUMN in df.columns
    has_subtypes = all(col in df.columns for col in FAILURE_SUBTYPE_COLUMNS)

    if require_target and not has_target:
        errors.append(f"Required target column '{TARGET_COLUMN}' is missing.")

    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    if missing_counts:
        warnings.append(
            "Dataset contains missing values (no synthetic values will be fabricated): "
            + ", ".join(f"{col}={cnt}" for col, cnt in missing_counts.items())
        )

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        warnings.append(f"Detected {duplicate_count} exact duplicate row(s).")

    if "Type" in df.columns:
        observed_types = set(df["Type"].dropna().astype(str).str.strip().unique())
        unexpected = observed_types - VALID_MACHINE_TYPES
        if unexpected:
            warnings.append(
                f"Unexpected machine Type value(s): {', '.join(sorted(unexpected))}. "
                f"Expected subset of {sorted(VALID_MACHINE_TYPES)}."
            )

    for col in NUMERIC_SENSOR_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Sensor column '{col}' must be numeric.")

    if has_target and not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        errors.append(f"Target column '{TARGET_COLUMN}' must be numeric (0/1).")

    return ValidationReport(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        missing_counts=missing_counts,
        duplicate_count=duplicate_count,
        has_target_column=has_target,
        has_subtype_columns=has_subtypes,
        errors=errors,
        warnings=warnings,
    )


def load_raw_ai4i_dataset(path: Path | None = None) -> tuple[pd.DataFrame, ValidationReport]:
    """Load and validate the original AI4I 2020 dataset in read-only fashion."""
    target_path = path or RAW_DATASET_PATH
    df = load_csv(target_path)
    report = validate_dataset(df, require_target=True)
    if not report.is_valid:
        raise ValueError("AI4I 2020 validation failed: " + "; ".join(report.errors))
    return df, report


def create_sample_dataset(
    df: pd.DataFrame,
    output_path: Path | None = None,
    n_normal: int = 80,
    n_failure: int = 20,
    random_state: int = 42,
) -> Path:
    """Export a balanced sample CSV for quick dashboard upload testing without altering raw data."""
    ensure_directories()
    destination = output_path or SAMPLE_DATASET_PATH

    if TARGET_COLUMN in df.columns:
        normal_df = df[df[TARGET_COLUMN] == 0]
        failure_df = df[df[TARGET_COLUMN] == 1]
        n_norm = min(n_normal, len(normal_df))
        n_fail = min(n_failure, len(failure_df))
        sample_df = pd.concat(
            [
                normal_df.sample(n=n_norm, random_state=random_state),
                failure_df.sample(n=n_fail, random_state=random_state),
            ],
            ignore_index=True,
        ).sample(frac=1.0, random_state=random_state)
    else:
        sample_df = df.sample(n=min(n_normal + n_failure, len(df)), random_state=random_state)

    sample_df.to_csv(destination, index=False)
    return destination


def summarize_validation(report: ValidationReport) -> dict[str, Any]:
    """Convert a ValidationReport into a serializable summary dictionary."""
    return {
        "is_valid": report.is_valid,
        "row_count": report.row_count,
        "column_count": report.column_count,
        "missing_counts": report.missing_counts,
        "duplicate_count": report.duplicate_count,
        "has_target_column": report.has_target_column,
        "has_subtype_columns": report.has_subtype_columns,
        "errors": report.errors,
        "warnings": report.warnings,
    }

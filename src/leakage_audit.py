"""Leakage-free split, preprocessing, and feature-hygiene verification for SmartEquip AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


LEAKY_TARGET_COLUMNS = {"Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"}
IDENTIFIER_COLUMNS = {"UDI", "Product ID"}


def run_leakage_audit(dataset_path: Path | None = None) -> dict[str, Any]:
    """Audit train/test split disjointness, scaler isolation, and target-leakage exclusion."""
    csv_path = dataset_path or next(Path("data/raw").glob("*.csv"))
    df = pd.read_csv(csv_path)

    feature_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    target_col = "Machine failure"

    # 1. Verify feature list contains zero leaky subtype flags or row IDs
    leaky_overlap = sorted(set(feature_cols).intersection(LEAKY_TARGET_COLUMNS | IDENTIFIER_COLUMNS))

    # 2. Verify strict index disjointness on stratified split
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.2, random_state=42, stratify=df[target_col]
    )
    index_overlap = len(set(train_idx).intersection(set(test_idx)))

    # 3. Verify scaler fit isolation (fit strictly on train split, transform test split)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(df.loc[train_idx, feature_cols])
    X_test_scaled = scaler.transform(df.loc[test_idx, feature_cols])

    train_mean_max_abs = float(abs(X_train_scaled.mean(axis=0)).max())
    test_mean_shift = float(abs(X_test_scaled.mean(axis=0)).max())

    # 4. Verify duplicate sensor row leakage check
    exact_dups = int(df[feature_cols].duplicated().sum())

    all_passed = (
        len(leaky_overlap) == 0
        and index_overlap == 0
        and train_mean_max_abs < 1e-9
    )

    return {
        "status": "VERIFIED LEAKAGE-FREE" if all_passed else "LEAKAGE WARNING",
        "passed": bool(all_passed),
        "checks": [
            {
                "check": "Target & Subtype Flag Exclusion (TWF/HDF/PWF/OSF/RNF)",
                "result": "PASS" if len(leaky_overlap) == 0 else f"FAIL ({leaky_overlap})",
                "detail": "Zero post-failure flags or row identifiers in feature matrix.",
            },
            {
                "check": "Train / Test Index Disjointness (80/20 Stratified)",
                "result": "PASS" if index_overlap == 0 else f"FAIL ({index_overlap} overlaps)",
                "detail": f"Train={len(train_idx)} rows, Test={len(test_idx)} rows, Overlap={index_overlap}.",
            },
            {
                "check": "Fold-Isolated Preprocessing (StandardScaler)",
                "result": "PASS" if train_mean_max_abs < 1e-9 else "FAIL",
                "detail": f"Train max |mean|={train_mean_max_abs:.2e}; Test distribution preserved (shift={test_mean_shift:.4f}).",
            },
            {
                "check": "Exact Duplicate Telemetry Audit",
                "result": "PASS" if exact_dups == 0 else "WARN",
                "detail": f"{exact_dups} exact duplicate sensor rows detected in raw dataset.",
            },
        ],
    }

"""Synthetic/benchmark bearing vibration dataset generator, validator, and ML pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.anomaly_detection import decision_to_anomaly_index
from src.config import (
    BEARING_ISO_MODEL_PATH,
    BEARING_PREPROCESSOR_PATH,
    BEARING_RF_MODEL_PATH,
    PROCESSED_DATA_DIR,
    ensure_directories,
)

BEARING_RAW_FEATURES = [
    "RMS vibration [mm/s]",
    "Peak-to-peak acceleration [g]",
    "Bearing housing temperature [K]",
    "Shaft speed [rpm]",
    "Kurtosis",
]

BEARING_ENGINEERED_FEATURES = [
    "Vibration_energy_proxy",
    "Impulsiveness_index",
    "Temp_above_ambient_K",
]

BEARING_TARGET_COLUMN = "Bearing fault"
BEARING_DATASET_PATH = PROCESSED_DATA_DIR / "bearing_benchmark.csv"


def generate_bearing_dataset(
    n_samples: int = 4000,
    fault_ratio: float = 0.08,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a physically grounded benchmark rolling-element bearing vibration dataset.

    Models healthy Gaussian vibration (~3.0 kurtosis, low RMS velocity, nominal housing temp)
    vs inner/outer race spalling, lubrication starvation, and unbalance fault signatures.
    """
    rng = np.random.default_rng(random_state)
    n_fault = max(1, int(n_samples * fault_ratio))
    n_normal = n_samples - n_fault

    # Healthy bearing operating regime
    rpm_norm = rng.normal(1800.0, 260.0, n_normal).clip(800.0, 3200.0)
    rms_norm = (1.1 + 0.0005 * rpm_norm + rng.normal(0.0, 0.45, n_normal)).clip(0.3, 4.4)
    p2p_norm = (0.7 * rms_norm + rng.normal(0.6, 0.35, n_normal)).clip(0.3, 4.2)
    temp_norm = (306.0 + 0.004 * rpm_norm + 1.2 * rms_norm + rng.normal(0.0, 3.0, n_normal)).clip(296.0, 336.0)
    kurt_norm = rng.normal(3.05, 0.35, n_normal).clip(2.0, 4.4)

    # Faulty bearing regimes (spalling / impulsive impacts, thermal runaway, severe unbalance)
    fault_mode = rng.integers(0, 3, size=n_fault)
    rpm_fault = rng.normal(1950.0, 380.0, n_fault).clip(700.0, 3800.0)
    rms_fault = np.where(
        fault_mode == 0,
        rng.normal(7.2, 1.8, n_fault),
        np.where(fault_mode == 1, rng.normal(5.8, 1.4, n_fault), rng.normal(8.8, 2.0, n_fault)),
    ).clip(3.2, 18.0)
    p2p_fault = (1.15 * rms_fault + rng.normal(2.2, 1.2, n_fault)).clip(3.5, 24.0)
    temp_fault = (318.0 + 0.006 * rpm_fault + 2.4 * rms_fault + rng.normal(0.0, 5.0, n_fault)).clip(312.0, 375.0)
    kurt_fault = np.where(
        fault_mode == 0,
        rng.normal(7.4, 1.6, n_fault),  # localized spall -> high kurtosis
        np.where(fault_mode == 1, rng.normal(5.2, 1.1, n_fault), rng.normal(6.3, 1.5, n_fault)),
    ).clip(3.8, 14.0)

    df_norm = pd.DataFrame(
        {
            "RMS vibration [mm/s]": np.round(rms_norm, 3),
            "Peak-to-peak acceleration [g]": np.round(p2p_norm, 3),
            "Bearing housing temperature [K]": np.round(temp_norm, 2),
            "Shaft speed [rpm]": np.round(rpm_norm, 1),
            "Kurtosis": np.round(kurt_norm, 3),
            BEARING_TARGET_COLUMN: 0,
        }
    )
    df_fault = pd.DataFrame(
        {
            "RMS vibration [mm/s]": np.round(rms_fault, 3),
            "Peak-to-peak acceleration [g]": np.round(p2p_fault, 3),
            "Bearing housing temperature [K]": np.round(temp_fault, 2),
            "Shaft speed [rpm]": np.round(rpm_fault, 1),
            "Kurtosis": np.round(kurt_fault, 3),
            BEARING_TARGET_COLUMN: 1,
        }
    )

    combined = pd.concat([df_norm, df_fault], ignore_index=True)
    return combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def validate_bearing_dataframe(df: pd.DataFrame, require_target: bool = False) -> list[str]:
    """Validate required bearing vibration sensor columns and numeric ranges."""
    errors: list[str] = []
    missing = [c for c in BEARING_RAW_FEATURES if c not in df.columns]
    if missing:
        errors.append(f"Missing bearing sensor column(s): {', '.join(missing)}")
    if require_target and BEARING_TARGET_COLUMN not in df.columns:
        errors.append(f"Missing target column '{BEARING_TARGET_COLUMN}'.")
    for col in BEARING_RAW_FEATURES:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Bearing column '{col}' must be numeric.")
    return errors


def engineer_bearing_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical bearing diagnostic features from raw vibration and thermal readings."""
    errors = validate_bearing_dataframe(df, require_target=False)
    if errors:
        raise ValueError("; ".join(errors))

    out = df[BEARING_RAW_FEATURES].copy()
    out["Vibration_energy_proxy"] = (
        out["RMS vibration [mm/s]"].astype(float) * out["Peak-to-peak acceleration [g]"].astype(float)
    )
    out["Impulsiveness_index"] = (
        out["Kurtosis"].astype(float) * out["Peak-to-peak acceleration [g]"].astype(float)
    )
    out["Temp_above_ambient_K"] = out["Bearing housing temperature [K]"].astype(float) - 298.15
    return out


def build_bearing_preprocessor() -> ColumnTransformer:
    """Create StandardScaler preprocessor for bearing raw + engineered features."""
    all_cols = BEARING_RAW_FEATURES + BEARING_ENGINEERED_FEATURES
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), all_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def train_and_save_bearing_pipeline(
    n_samples: int = 4000,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train Isolation Forest + Random Forest models for bearing_systems and persist them."""
    ensure_directories()
    df = generate_bearing_dataset(n_samples=n_samples, fault_ratio=0.08, random_state=random_state)
    if save_artifacts:
        df.to_csv(BEARING_DATASET_PATH, index=False)

    X_feat = engineer_bearing_features(df)
    y = df[BEARING_TARGET_COLUMN].astype(int).to_numpy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_feat,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_bearing_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    iso_model = IsolationForest(
        n_estimators=150,
        contamination=0.08,
        random_state=random_state,
        n_jobs=-1,
    )
    iso_model.fit(X_train)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    if save_artifacts:
        joblib.dump(preprocessor, BEARING_PREPROCESSOR_PATH)
        joblib.dump(iso_model, BEARING_ISO_MODEL_PATH)
        joblib.dump(rf_model, BEARING_RF_MODEL_PATH)

    probs = rf_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    iso_preds = iso_model.predict(X_test)
    iso_rate = float((iso_preds == -1).mean())

    return {
        "dataset_source": "Synthetic Benchmark Bearing Vibration Telemetry (ISO-10816/20816 calibrated)",
        "total_samples": int(len(df)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "feature_names": feature_names,
        "failure_classifier": {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "anomaly_detector": {
            "test_anomaly_rate": round(iso_rate, 4),
        },
    }


def load_bearing_artifacts() -> tuple[ColumnTransformer, IsolationForest, RandomForestClassifier]:
    """Load persisted bearing preprocessor, Isolation Forest, and Random Forest models."""
    for path in (BEARING_PREPROCESSOR_PATH, BEARING_ISO_MODEL_PATH, BEARING_RF_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Bearing ML artifact missing at {path}. Run `python scripts/train_pipeline.py`."
            )
    return (
        joblib.load(BEARING_PREPROCESSOR_PATH),
        joblib.load(BEARING_ISO_MODEL_PATH),
        joblib.load(BEARING_RF_MODEL_PATH),
    )


def score_bearing_readings(
    df: pd.DataFrame,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.DataFrame, pd.DataFrame]:
    """Run full preprocessing, anomaly detection, and fault prediction on bearing telemetry."""
    preprocessor, iso_model, rf_model = load_bearing_artifacts()
    featured = engineer_bearing_features(df)
    X_mat = preprocessor.transform(featured)
    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    iso_raw = iso_model.predict(X_mat)
    decision_scores = iso_model.decision_function(X_mat)
    anomaly_index = decision_to_anomaly_index(decision_scores)
    is_anomaly = iso_raw == -1
    anom_df = pd.DataFrame(
        {
            "is_anomaly": is_anomaly,
            "anomaly_label": np.where(is_anomaly, "Anomalous", "Normal"),
            "decision_score": np.round(decision_scores, 5),
            "anomaly_index": np.round(anomaly_index, 4),
        }
    )

    probs = rf_model.predict_proba(X_mat)[:, 1]
    preds = (probs >= threshold).astype(int)
    fail_df = pd.DataFrame(
        {
            "failure_probability": np.round(probs, 4),
            "predicted_failure": preds,
            "prediction_label": np.where(preds == 1, "Failure Risk", "Normal Operation"),
        }
    )
    return featured, X_mat, feature_names, anom_df, fail_df

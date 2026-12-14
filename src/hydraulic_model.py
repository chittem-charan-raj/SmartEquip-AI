"""UCI ZeMA Condition Monitoring of Hydraulic Systems dataset loader & ML pipeline."""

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
    classification_report,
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
    HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH,
    HYDRAULIC_ISO_MODEL_PATH,
    HYDRAULIC_PREPROCESSOR_PATH,
    HYDRAULIC_RF_MODEL_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)

HYDRAULIC_RAW_FEATURES = [
    "Main pressure PS1 [bar]",
    "Pump pressure PS2 [bar]",
    "Motor power EPS1 [W]",
    "Volume flow FS1 [L/min]",
    "Oil temperature TS1 [C]",
    "Pump vibration VS1 [mm/s]",
    "Cooling efficiency CE [%]",
    "Cooling power CP [kW]",
]

HYDRAULIC_ENGINEERED_FEATURES = [
    "Pressure_drop_PS1_PS2",
    "Hydraulic_power_W",
    "Volumetric_efficiency_proxy",
    "Thermal_cooling_ratio",
]

HYDRAULIC_TARGET_COLUMN = "Hydraulic failure"
HYDRAULIC_FAULT_MODE_COLUMN = "Root_cause_mode"
HYDRAULIC_DATASET_PATH = PROCESSED_DATA_DIR / "hydraulic_dataset.csv"
HYDRAULIC_RAW_DIR = RAW_DATA_DIR / "hydraulic"


def _derive_hydraulic_fault_mode(row: pd.Series) -> str:
    """Derive primary component degradation mode from UCI profile.txt target columns."""
    # UCI profile.txt columns:
    # 0: Cooler condition (100=full, 20=reduced, 3=close to failure)
    # 1: Valve condition (100=optimal, 90=small lag, 80=severe lag, 73=close to failure)
    # 2: Internal pump leakage (0=no leakage, 1=weak leakage, 2=severe leakage)
    # 3: Hydraulic accumulator (130=optimal, 115=slightly reduced, 100=severely reduced, 90=close to failure)
    # 4: Stable flag (0=conditions were stable, 1=static conditions might not have been reached)
    cooler = int(row["cooler_cond"])
    valve = int(row["valve_cond"])
    pump = int(row["pump_leakage"])
    accum = int(row["accumulator_bar"])

    degraded = []
    if cooler < 100:
        degraded.append("Cooler Degradation")
    if valve < 100:
        degraded.append("Valve Switching Lag")
    if pump > 0:
        degraded.append("Internal Pump Leakage")
    if accum < 130:
        degraded.append("Accumulator Pressure Loss")

    if len(degraded) == 1:
        return degraded[0]
    if len(degraded) > 1:
        return "Multi-Component Degradation"
    return "Transient / Unstable Cycle"


def load_or_build_hydraulic_dataset(random_state: int = 42) -> pd.DataFrame:
    """Parse UCI ZeMA 2,205 hydraulic test cycles from data/raw/hydraulic/ into cycle-level features."""
    profile_path = HYDRAULIC_RAW_DIR / "profile.txt"
    sensor_files = {
        "Main pressure PS1 [bar]": HYDRAULIC_RAW_DIR / "PS1.txt",
        "Pump pressure PS2 [bar]": HYDRAULIC_RAW_DIR / "PS2.txt",
        "Motor power EPS1 [W]": HYDRAULIC_RAW_DIR / "EPS1.txt",
        "Volume flow FS1 [L/min]": HYDRAULIC_RAW_DIR / "FS1.txt",
        "Oil temperature TS1 [C]": HYDRAULIC_RAW_DIR / "TS1.txt",
        "Pump vibration VS1 [mm/s]": HYDRAULIC_RAW_DIR / "VS1.txt",
        "Cooling efficiency CE [%]": HYDRAULIC_RAW_DIR / "CE.txt",
        "Cooling power CP [kW]": HYDRAULIC_RAW_DIR / "CP.txt",
    }

    if profile_path.exists() and all(p.exists() for p in sensor_files.values()):
        prof = pd.read_csv(
            profile_path,
            sep=r"\s+",
            header=None,
            names=["cooler_cond", "valve_cond", "pump_leakage", "accumulator_bar", "stable_flag"],
        )
        data: dict[str, Any] = {}
        for feat_name, fpath in sensor_files.items():
            mat = np.loadtxt(fpath, dtype=np.float64)
            data[feat_name] = np.round(np.mean(mat, axis=1), 4)

        df = pd.DataFrame(data)
        # Binary failure/degradation: any component below optimal rating OR unstable cycle
        is_degraded = (
            (prof["cooler_cond"] < 100)
            | (prof["valve_cond"] < 100)
            | (prof["pump_leakage"] > 0)
            | (prof["accumulator_bar"] < 130)
            | (prof["stable_flag"] == 1)
        )
        df[HYDRAULIC_TARGET_COLUMN] = is_degraded.astype(int)
        df[HYDRAULIC_FAULT_MODE_COLUMN] = [
            _derive_hydraulic_fault_mode(prof.iloc[i]) if is_degraded.iloc[i] else "Healthy / Optimal"
            for i in range(len(prof))
        ]
        return df.reset_index(drop=True)

    if HYDRAULIC_DATASET_PATH.exists():
        return pd.read_csv(HYDRAULIC_DATASET_PATH)

    raise FileNotFoundError(
        f"UCI Hydraulic dataset not found in {HYDRAULIC_RAW_DIR} or {HYDRAULIC_DATASET_PATH}."
    )


def validate_hydraulic_dataframe(df: pd.DataFrame, require_target: bool = False) -> list[str]:
    """Validate required hydraulic sensor columns and numeric types."""
    errors: list[str] = []
    missing = [c for c in HYDRAULIC_RAW_FEATURES if c not in df.columns]
    if missing:
        errors.append(f"Missing hydraulic sensor column(s): {', '.join(missing)}")
    if require_target and HYDRAULIC_TARGET_COLUMN not in df.columns:
        errors.append(f"Missing target column '{HYDRAULIC_TARGET_COLUMN}'.")
    for col in HYDRAULIC_RAW_FEATURES:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Hydraulic column '{col}' must be numeric.")
    return errors


def engineer_hydraulic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-specific fluid-power & thermal efficiency features."""
    errors = validate_hydraulic_dataframe(df, require_target=False)
    if errors:
        raise ValueError("; ".join(errors))

    out = df[HYDRAULIC_RAW_FEATURES].copy()
    ps1 = out["Main pressure PS1 [bar]"].astype(float)
    ps2 = out["Pump pressure PS2 [bar]"].astype(float)
    eps1 = out["Motor power EPS1 [W]"].astype(float).clip(lower=1.0)
    fs1 = out["Volume flow FS1 [L/min]"].astype(float)
    ce = out["Cooling efficiency CE [%]"].astype(float)
    cp = out["Cooling power CP [kW]"].astype(float).clip(lower=0.05)

    out["Pressure_drop_PS1_PS2"] = ps1 - ps2
    # Hydraulic fluid power P_hyd = Pressure (Pa) * Flow (m^3/s) = (bar * 1e5) * (L/min / 60000)
    out["Hydraulic_power_W"] = (ps1 * 1e5) * (fs1 / 60000.0)
    out["Volumetric_efficiency_proxy"] = out["Hydraulic_power_W"] / eps1
    out["Thermal_cooling_ratio"] = ce / cp
    return out


def build_hydraulic_preprocessor() -> ColumnTransformer:
    """Create StandardScaler preprocessor for hydraulic raw + engineered features."""
    all_cols = HYDRAULIC_RAW_FEATURES + HYDRAULIC_ENGINEERED_FEATURES
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), all_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def train_and_save_hydraulic_pipeline(
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train Isolation Forest, Failure RF, and Component Root-Cause Diagnosis RF on UCI Hydraulic data."""
    ensure_directories()
    df = load_or_build_hydraulic_dataset(random_state=random_state)
    if save_artifacts:
        df.to_csv(HYDRAULIC_DATASET_PATH, index=False)

    X_feat = engineer_hydraulic_features(df)
    y = df[HYDRAULIC_TARGET_COLUMN].astype(int).to_numpy()
    y_modes = df[HYDRAULIC_FAULT_MODE_COLUMN].astype(str).to_numpy()

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_hydraulic_preprocessor()
    X_train = preprocessor.fit_transform(X_feat.iloc[train_idx])
    X_test = preprocessor.transform(X_feat.iloc[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]
    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    contamination = float(np.clip(y_train.mean(), 0.05, 0.25))
    iso_model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso_model.fit(X_train)

    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # Secondary multi-class component fault diagnosis model on degraded cycles
    train_fail_mask = y_train == 1
    test_fail_mask = y_test == 1
    y_train_fault = y_modes[train_idx][train_fail_mask]
    y_test_fault = y_modes[test_idx][test_fail_mask]

    fault_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    fault_model.fit(X_train[train_fail_mask], y_train_fault)

    if save_artifacts:
        joblib.dump(preprocessor, HYDRAULIC_PREPROCESSOR_PATH)
        joblib.dump(iso_model, HYDRAULIC_ISO_MODEL_PATH)
        joblib.dump(rf_model, HYDRAULIC_RF_MODEL_PATH)
        joblib.dump(fault_model, HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH)

    probs = rf_model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    fault_preds = fault_model.predict(X_test[test_fail_mask])
    fault_rep = classification_report(y_test_fault, fault_preds, output_dict=True, zero_division=0)

    return {
        "dataset_source": "UCI Condition Monitoring of Hydraulic Systems (ZeMA gGmbH, 2,205 cycles)",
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
        "fault_diagnosis_classifier": {
            "test_failure_samples": int(test_fail_mask.sum()),
            "classes": [str(c) for c in fault_model.classes_],
            "accuracy": round(float(accuracy_score(y_test_fault, fault_preds)), 4),
            "macro_f1": round(float(fault_rep["macro avg"]["f1-score"]), 4),
            "weighted_f1": round(float(fault_rep["weighted avg"]["f1-score"]), 4),
        },
        "anomaly_detector": {
            "test_anomaly_rate": round(float((iso_model.predict(X_test) == -1).mean()), 4),
        },
    }


def load_hydraulic_artifacts() -> tuple[ColumnTransformer, IsolationForest, RandomForestClassifier, RandomForestClassifier]:
    """Load persisted hydraulic preprocessor, Isolation Forest, Failure RF, and Fault Diagnosis RF."""
    for path in (
        HYDRAULIC_PREPROCESSOR_PATH,
        HYDRAULIC_ISO_MODEL_PATH,
        HYDRAULIC_RF_MODEL_PATH,
        HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Hydraulic ML artifact missing at {path}. Run `python scripts/train_pipeline.py`."
            )
    return (
        joblib.load(HYDRAULIC_PREPROCESSOR_PATH),
        joblib.load(HYDRAULIC_ISO_MODEL_PATH),
        joblib.load(HYDRAULIC_RF_MODEL_PATH),
        joblib.load(HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH),
    )


def score_hydraulic_readings(
    df: pd.DataFrame,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run preprocessing, anomaly detection, failure prediction, and root-cause diagnosis on hydraulic data."""
    preprocessor, iso_model, rf_model, fault_model = load_hydraulic_artifacts()
    featured = engineer_hydraulic_features(df)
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
            "prediction_label": np.where(preds == 1, "Degradation / Failure Risk", "Optimal Operation"),
        }
    )

    f_probs = fault_model.predict_proba(X_mat)
    classes = [str(c) for c in fault_model.classes_]
    best_idx = np.argmax(f_probs, axis=1)
    fault_df = pd.DataFrame(
        {
            "probable_fault_mode": [classes[i] for i in best_idx],
            "diagnosis_confidence": np.round(f_probs[np.arange(len(f_probs)), best_idx], 4),
        }
    )
    return featured, X_mat, feature_names, anom_df, fail_df, fault_df

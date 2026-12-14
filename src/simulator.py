"""Simulated live sensor streaming engine backed by AI4I 2020 dataset records.

Clearly labeled as a dataset-driven simulation, not live industrial PLC/SCADA connectivity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from equipment_profiles.profile_manager import get_profile
from src.alert_manager import process_assessment_alerts
from src.anomaly_detection import load_anomaly_model, score_anomalies
from src.config import RAW_DATASET_PATH, TARGET_COLUMN
from src.data_loader import load_csv
from src.database import get_all_settings, insert_monitoring_record
from src.failure_prediction import load_failure_model, predict_failures
from src.health_assessment import assess_equipment_health
from src.preprocessing import load_preprocessor, transform_for_inference


def load_simulation_stream(
    machine_type: str | None = None,
    include_failures_ratio: float | None = None,
    dataset_path: Path | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Prepare a stream of historical AI4I 2020 records for simulated live playback."""
    df = load_csv(dataset_path or RAW_DATASET_PATH)

    if machine_type and machine_type in {"L", "M", "H"}:
        filtered = df[df["Type"] == machine_type]
        if not filtered.empty:
            df = filtered

    if include_failures_ratio is not None and TARGET_COLUMN in df.columns:
        fail_df = df[df[TARGET_COLUMN] == 1]
        norm_df = df[df[TARGET_COLUMN] == 0]
        if not fail_df.empty and not norm_df.empty:
            n_total = min(400, len(df))
            n_fail = min(len(fail_df), max(1, int(n_total * include_failures_ratio)))
            n_norm = min(len(norm_df), n_total - n_fail)
            df = pd.concat(
                [
                    fail_df.sample(n=n_fail, random_state=random_state),
                    norm_df.sample(n=n_norm, random_state=random_state),
                ],
                ignore_index=True,
            ).sample(frac=1.0, random_state=random_state)

    return df.reset_index(drop=True)


def step_simulated_reading(
    equipment: dict[str, Any],
    row_series: pd.Series,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one simulated AI4I reading, persist to SQLite, and trigger alerts if needed."""
    profile = get_profile(equipment["profile_id"])
    if not profile.get("ml_supported", False):
        raise ValueError(
            f"Simulated AI4I streaming is disabled for profile '{profile['display_name']}'. "
            f"{profile.get('unsupported_reason', '')}"
        )

    settings = get_all_settings(db_path=db_path)
    prob_threshold = float(settings.get("failure_prob_threshold", "0.50"))
    auto_alerts = settings.get("auto_generate_alerts", "true").lower() == "true"

    custom_thresholds = {
        "failure_probability": {
            "warning_high": float(settings.get("failure_prob_warning", "0.35")),
            "critical_high": float(settings.get("failure_prob_critical", "0.65")),
        },
        "anomaly_index": {
            "warning_high": float(settings.get("anomaly_index_warning", "0.55")),
            "critical_high": float(settings.get("anomaly_index_critical", "0.78")),
        },
    }

    single_df = pd.DataFrame([row_series.to_dict()])
    preprocessor = load_preprocessor()
    anomaly_model = load_anomaly_model()
    failure_model = load_failure_model()

    featured_df, X_matrix, _ = transform_for_inference(single_df, preprocessor)
    anom_df = score_anomalies(anomaly_model, X_matrix)
    fail_df = predict_failures(failure_model, X_matrix, threshold=prob_threshold)

    feat_row = featured_df.iloc[0]
    anom_row = anom_df.iloc[0]
    fail_row = fail_df.iloc[0]

    sensor_values = {
        "Type": str(feat_row["Type"]),
        "Air temperature [K]": float(feat_row["Air temperature [K]"]),
        "Process temperature [K]": float(feat_row["Process temperature [K]"]),
        "Rotational speed [rpm]": float(feat_row["Rotational speed [rpm]"]),
        "Torque [Nm]": float(feat_row["Torque [Nm]"]),
        "Tool wear [min]": float(feat_row["Tool wear [min]"]),
        "Temp_diff_K": float(feat_row["Temp_diff_K"]),
        "Mechanical_power_W": float(feat_row["Mechanical_power_W"]),
    }

    assessment = assess_equipment_health(
        sensor_values={k: v for k, v in sensor_values.items() if k != "Type"},
        profile=profile,
        failure_probability=float(fail_row["failure_probability"]),
        anomaly_index=float(anom_row["anomaly_index"]),
        is_anomaly=bool(anom_row["is_anomaly"]),
        decision_score=float(anom_row["decision_score"]),
        custom_thresholds=custom_thresholds,
    )

    record_payload = {
        "air_temp_k": sensor_values["Air temperature [K]"],
        "process_temp_k": sensor_values["Process temperature [K]"],
        "rotational_speed_rpm": sensor_values["Rotational speed [rpm]"],
        "torque_nm": sensor_values["Torque [Nm]"],
        "tool_wear_min": sensor_values["Tool wear [min]"],
        "temp_diff_k": sensor_values["Temp_diff_K"],
        "mechanical_power_w": sensor_values["Mechanical_power_W"],
        "is_anomaly": bool(anom_row["is_anomaly"]),
        "anomaly_index": float(anom_row["anomaly_index"]),
        "decision_score": float(anom_row["decision_score"]),
        "failure_probability": float(fail_row["failure_probability"]),
        "predicted_failure": int(fail_row["predicted_failure"]),
        "health_status": assessment.status,
        "assessment_basis": assessment.basis_summary,
        "is_simulated": True,
    }
    history_id = insert_monitoring_record(int(equipment["id"]), record_payload, db_path=db_path)

    alert_info = process_assessment_alerts(
        equipment=equipment,
        assessment=assessment,
        sensor_values=sensor_values,
        is_anomaly=bool(anom_row["is_anomaly"]),
        decision_score=float(anom_row["decision_score"]),
        anomaly_index=float(anom_row["anomaly_index"]),
        failure_probability=float(fail_row["failure_probability"]),
        is_simulated=True,
        auto_generate=auto_alerts,
        db_path=db_path,
    )

    return {
        "history_id": history_id,
        "sensor_values": sensor_values,
        "is_anomaly": bool(anom_row["is_anomaly"]),
        "anomaly_label": str(anom_row["anomaly_label"]),
        "decision_score": float(anom_row["decision_score"]),
        "anomaly_index": float(anom_row["anomaly_index"]),
        "failure_probability": float(fail_row["failure_probability"]),
        "predicted_failure": int(fail_row["predicted_failure"]),
        "prediction_label": str(fail_row["prediction_label"]),
        "health_status": assessment.status,
        "health_reasons": assessment.reasons,
        "basis_summary": assessment.basis_summary,
        "actual_dataset_label": int(row_series[TARGET_COLUMN]) if TARGET_COLUMN in row_series else None,
        "alert_info": alert_info,
    }

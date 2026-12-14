"""Alert generation and SQLite persistence manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.database import insert_alert, insert_anomaly_record
from src.health_assessment import HealthAssessment


def process_assessment_alerts(
    equipment: dict[str, Any],
    assessment: HealthAssessment,
    sensor_values: dict[str, Any],
    is_anomaly: bool | None = None,
    decision_score: float | None = None,
    anomaly_index: float | None = None,
    failure_probability: float | None = None,
    is_simulated: bool = True,
    auto_generate: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Persist anomaly logs and actionable alerts based on health and ML outcomes."""
    equipment_id = int(equipment["id"])
    code = equipment.get("equipment_code", f"EQ-{equipment_id}")
    created_alert_ids: list[int] = []
    anomaly_record_id: int | None = None

    if is_anomaly and decision_score is not None and anomaly_index is not None:
        anomaly_record_id = insert_anomaly_record(
            equipment_id=equipment_id,
            decision_score=float(decision_score),
            anomaly_index=float(anomaly_index),
            sensor_snapshot=sensor_values,
            notes="Statistical deviation flagged by Isolation Forest (does not confirm fault alone).",
            is_simulated=is_simulated,
            db_path=db_path,
        )

    if auto_generate and assessment.status in {"Warning", "Critical"}:
        severity = assessment.status
        if failure_probability is not None and assessment.status == "Critical":
            category = "Failure Risk / Critical Threshold"
            title = f"{code}: Critical Health Alert (P(fail)={failure_probability:.2f})"
        elif is_anomaly and assessment.status == "Warning":
            category = "Statistical Anomaly"
            title = f"{code}: Unusual Operating Pattern Detected"
        else:
            category = "Threshold / Health Alert"
            title = f"{code}: {severity} Equipment Health Status"

        message = " | ".join(assessment.reasons)
        alert_id = insert_alert(
            equipment_id=equipment_id,
            severity=severity,
            category=category,
            title=title,
            message=message,
            db_path=db_path,
        )
        created_alert_ids.append(alert_id)

    return {
        "anomaly_record_id": anomaly_record_id,
        "created_alert_ids": created_alert_ids,
    }

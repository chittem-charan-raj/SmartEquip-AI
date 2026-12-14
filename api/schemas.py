"""Pydantic v2 request and response schemas for the SmartEquip AI REST & WebSocket API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    database_path: str
    artifacts: dict[str, bool]
    profiles_loaded: list[str]


class EquipmentCreateRequest(BaseModel):
    equipment_code: str = Field(..., min_length=1, max_length=64, examples=["CNC-MILL-05"])
    name: str = Field(..., min_length=1, max_length=128, examples=["CNC Precision Mill 05"])
    profile_id: str = Field(..., examples=["industrial_machines"])
    machine_type: str = Field(default="M", examples=["M"])
    location: str = Field(default="Plant Floor A", examples=["Bay A"])
    notes: str = Field(default="", examples=["Primary machining line"])


class EquipmentResponse(BaseModel):
    id: int
    equipment_code: str
    name: str
    profile_id: str
    machine_type: str
    location: str
    status: str
    notes: str
    created_at: str


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float


class RootCauseDiagnosis(BaseModel):
    probable_fault_mode: str
    confidence: float
    class_probabilities: dict[str, float]


class SinglePredictRequest(BaseModel):
    profile_id: str | None = Field(default=None, examples=["industrial_machines"])
    equipment_id: int | None = Field(default=None, examples=[1])
    sensors: dict[str, Any] = Field(
        ...,
        examples=[
            {
                "Type": "M",
                "Air temperature [K]": 300.5,
                "Process temperature [K]": 310.2,
                "Rotational speed [rpm]": 1380,
                "Torque [Nm]": 56.0,
                "Tool wear [min]": 195,
            }
        ],
    )
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    persist: bool = Field(default=True, description="Persist reading and alerts when equipment_id is supplied.")


class SinglePredictResponse(BaseModel):
    profile_id: str
    equipment_id: int | None = None
    is_anomaly: bool
    anomaly_label: str
    decision_score: float
    anomaly_index: float
    failure_probability: float
    predicted_failure: int
    prediction_label: str
    threshold_used: float
    health_status: Literal["Normal", "Warning", "Critical"]
    health_reasons: list[str]
    assessment_basis: str
    root_cause_diagnosis: RootCauseDiagnosis | None = None
    top_contributors: list[FeatureContribution]
    engineered_features: dict[str, float]
    persisted_history_id: int | None = None
    created_alert_ids: list[int] = Field(default_factory=list)


class BatchPredictResponse(BaseModel):
    profile_id: str
    total_rows_uploaded: int
    valid_rows_scored: int
    anomalies_detected: int
    failures_predicted: int
    threshold_used: float
    status_counts: dict[str, int]
    rows: list[dict[str, Any]]


class SimulatorStepResponse(BaseModel):
    equipment_id: int
    equipment_code: str
    profile_id: str
    history_id: int
    sensor_values: dict[str, Any]
    is_anomaly: bool
    anomaly_label: str
    decision_score: float
    anomaly_index: float
    failure_probability: float
    predicted_failure: int
    prediction_label: str
    health_status: str
    health_reasons: list[str]
    basis_summary: str
    root_cause_diagnosis: RootCauseDiagnosis | None = None
    top_contributors: list[FeatureContribution] = Field(default_factory=list)
    alert_info: dict[str, Any]


class AlertResponse(BaseModel):
    id: int
    equipment_id: int
    equipment_code: str | None = None
    equipment_name: str | None = None
    timestamp: str
    severity: str
    category: str
    title: str
    message: str
    status: str
    acknowledged_at: str | None = None


class SettingsUpdateRequest(BaseModel):
    settings: dict[str, str | float | bool]


class OverviewResponse(BaseModel):
    kpis: dict[str, Any]
    equipment: list[dict[str, Any]]
    profiles: dict[str, Any]
    model_metadata: dict[str, Any] | None = None


class HistoryResponse(BaseModel):
    monitoring_history: list[dict[str, Any]]
    anomaly_records: list[dict[str, Any]]

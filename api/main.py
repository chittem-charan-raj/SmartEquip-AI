"""Production FastAPI REST & WebSocket backend for SmartEquip AI."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from api.schemas import (
    AlertResponse,
    BatchPredictResponse,
    EquipmentCreateRequest,
    EquipmentResponse,
    HealthResponse,
    HistoryResponse,
    OverviewResponse,
    SettingsUpdateRequest,
    SimulatorStepResponse,
    SinglePredictRequest,
    SinglePredictResponse,
)
from equipment_profiles.profile_manager import get_profile, load_all_profiles
from src.alert_manager import process_assessment_alerts
from src.anomaly_detection import load_anomaly_model, score_anomalies
from src.bearing_model import (
    BEARING_RAW_FEATURES,
    generate_bearing_dataset,
    load_bearing_artifacts,
    score_bearing_readings,
    validate_bearing_dataframe,
)
from src.config import (
    HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH,
    HYDRAULIC_ISO_MODEL_PATH,
    HYDRAULIC_PREPROCESSOR_PATH,
    HYDRAULIC_RF_MODEL_PATH,
    ANOMALY_MODEL_PATH,
    BEARING_ISO_MODEL_PATH,
    BEARING_PREPROCESSOR_PATH,
    BEARING_RF_MODEL_PATH,
    DATABASE_PATH,
    FAILURE_MODEL_PATH,
    FAULT_DIAGNOSIS_MODEL_PATH,
    MODEL_METADATA_PATH,
    PREPROCESSOR_PATH,
)
from src.data_loader import load_csv, validate_dataset
from src.database import (
    DatabaseError,
    acknowledge_alert,
    acknowledge_all_alerts,
    add_equipment,
    delete_equipment,
    get_alerts,
    get_all_settings,
    get_anomaly_records,
    get_equipment_by_id,
    get_monitoring_history,
    initialize_database,
    insert_monitoring_record,
    list_equipment,
    update_setting,
    utc_now_iso,
)
from src.failure_prediction import (
    diagnose_single_fault,
    explain_single_prediction,
    load_failure_model,
    load_fault_diagnosis_model,
    predict_fault_diagnosis,
    predict_failures,
)
from src.health_assessment import assess_equipment_health
from src.hydraulic_model import (
    HYDRAULIC_RAW_FEATURES,
    load_hydraulic_artifacts,
    load_or_build_hydraulic_dataset,
    score_hydraulic_readings,
    validate_hydraulic_dataframe,
)
from src.preprocessing import extract_feature_names, load_preprocessor, transform_for_inference
from src.reporting import (
    generate_html_report,
    generate_markdown_report,
    monitoring_rows_to_csv_bytes,
)
from src.simulator import load_simulation_stream, step_simulated_reading


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize SQLite schema and simulation state on application startup."""
    db_path = getattr(application.state, "db_path", None) or DATABASE_PATH
    initialize_database(db_path=db_path, seed_defaults=True)
    if not hasattr(application.state, "sim_cursors"):
        application.state.sim_cursors = {}
    yield


app = FastAPI(
    title="SmartEquip AI Backend API",
    version="2.0.0",
    description=(
        "Production REST + WebSocket API for industrial equipment health assessment, "
        "Isolation Forest anomaly detection, Random Forest failure prediction, root-cause fault diagnosis, "
        "and simulated live sensor telemetry."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _db_path() -> Path:
    return getattr(app.state, "db_path", None) or DATABASE_PATH


def _load_metadata() -> dict[str, Any] | None:
    if not MODEL_METADATA_PATH.exists():
        return None
    try:
        return json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _custom_thresholds_from_settings(settings: dict[str, str]) -> dict[str, dict[str, float]]:
    return {
        "failure_probability": {
            "warning_high": float(settings.get("failure_prob_warning", "0.35")),
            "critical_high": float(settings.get("failure_prob_critical", "0.65")),
        },
        "anomaly_index": {
            "warning_high": float(settings.get("anomaly_index_warning", "0.55")),
            "critical_high": float(settings.get("anomaly_index_critical", "0.78")),
        },
    }


def _evaluate_single_industrial(
    sensors: dict[str, Any],
    profile: dict[str, Any],
    threshold: float,
    custom_thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    row_df = pd.DataFrame([sensors])
    report = validate_dataset(row_df, require_target=False)
    if not report.is_valid:
        raise HTTPException(status_code=422, detail="; ".join(report.errors))

    preprocessor = load_preprocessor()
    iso_model = load_anomaly_model()
    rf_model = load_failure_model()
    fault_model = load_fault_diagnosis_model()

    featured_df, X_mat, _ = transform_for_inference(row_df, preprocessor)
    feature_names = extract_feature_names(preprocessor)
    anom_row = score_anomalies(iso_model, X_mat).iloc[0]
    fail_row = predict_failures(rf_model, X_mat, threshold=threshold).iloc[0]

    feat_row = featured_df.iloc[0]
    sensor_values = {
        "Type": str(feat_row["Type"]),
        "Air temperature [K]": float(feat_row["Air temperature [K]"]),
        "Process temperature [K]": float(feat_row["Process temperature [K]"]),
        "Rotational speed [rpm]": float(feat_row["Rotational speed [rpm]"]),
        "Torque [Nm]": float(feat_row["Torque [Nm]"]),
        "Tool wear [min]": float(feat_row["Tool wear [min]"]),
    }
    engineered = {
        "Temp_diff_K": round(float(feat_row["Temp_diff_K"]), 4),
        "Mechanical_power_W": round(float(feat_row["Mechanical_power_W"]), 4),
        "Wear_torque_strain": round(float(feat_row["Wear_torque_strain"]), 4),
        "Temp_ratio": round(float(feat_row["Temp_ratio"]), 6),
    }
    raw_display_map = {**{k: v for k, v in sensor_values.items() if k != "Type"}, **engineered}

    top_contributors = explain_single_prediction(
        rf_model,
        X_mat,
        feature_names=feature_names,
        raw_feature_values=raw_display_map,
        top_k=4,
    )

    fail_prob = float(fail_row["failure_probability"])
    pred_fail = int(fail_row["predicted_failure"])
    diagnosis = diagnose_single_fault(fault_model, X_mat) if fail_prob >= threshold else None

    assessment = assess_equipment_health(
        sensor_values={**{k: v for k, v in sensor_values.items() if k != "Type"}, **engineered},
        profile=profile,
        failure_probability=fail_prob,
        anomaly_index=float(anom_row["anomaly_index"]),
        is_anomaly=bool(anom_row["is_anomaly"]),
        decision_score=float(anom_row["decision_score"]),
        custom_thresholds=custom_thresholds,
    )

    return {
        "sensor_values": sensor_values,
        "engineered_features": engineered,
        "is_anomaly": bool(anom_row["is_anomaly"]),
        "anomaly_label": str(anom_row["anomaly_label"]),
        "decision_score": float(anom_row["decision_score"]),
        "anomaly_index": float(anom_row["anomaly_index"]),
        "failure_probability": fail_prob,
        "predicted_failure": pred_fail,
        "prediction_label": str(fail_row["prediction_label"]),
        "health_status": assessment.status,
        "health_reasons": assessment.reasons,
        "assessment_basis": assessment.basis_summary,
        "assessment": assessment,
        "root_cause_diagnosis": diagnosis,
        "top_contributors": top_contributors,
    }


def _evaluate_single_bearing(
    sensors: dict[str, Any],
    profile: dict[str, Any],
    threshold: float,
    custom_thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    row_df = pd.DataFrame([sensors])
    errors = validate_bearing_dataframe(row_df, require_target=False)
    if errors:
        raise HTTPException(status_code=422, detail="; ".join(errors))

    featured_df, X_mat, feature_names, anom_df, fail_df = score_bearing_readings(row_df, threshold=threshold)
    _, _, bearing_rf = load_bearing_artifacts()

    anom_row = anom_df.iloc[0]
    fail_row = fail_df.iloc[0]
    feat_row = featured_df.iloc[0]

    sensor_values = {col: float(feat_row[col]) for col in BEARING_RAW_FEATURES}
    engineered = {
        "Vibration_energy_proxy": round(float(feat_row["Vibration_energy_proxy"]), 4),
        "Impulsiveness_index": round(float(feat_row["Impulsiveness_index"]), 4),
        "Temp_above_ambient_K": round(float(feat_row["Temp_above_ambient_K"]), 4),
    }
    raw_display_map = {**sensor_values, **engineered}
    top_contributors = explain_single_prediction(
        bearing_rf,
        X_mat,
        feature_names=feature_names,
        raw_feature_values=raw_display_map,
        top_k=4,
    )

    fail_prob = float(fail_row["failure_probability"])
    pred_fail = int(fail_row["predicted_failure"])
    assessment = assess_equipment_health(
        sensor_values=sensor_values,
        profile=profile,
        failure_probability=fail_prob,
        anomaly_index=float(anom_row["anomaly_index"]),
        is_anomaly=bool(anom_row["is_anomaly"]),
        decision_score=float(anom_row["decision_score"]),
        custom_thresholds=custom_thresholds,
    )

    return {
        "sensor_values": sensor_values,
        "engineered_features": engineered,
        "is_anomaly": bool(anom_row["is_anomaly"]),
        "anomaly_label": str(anom_row["anomaly_label"]),
        "decision_score": float(anom_row["decision_score"]),
        "anomaly_index": float(anom_row["anomaly_index"]),
        "failure_probability": fail_prob,
        "predicted_failure": pred_fail,
        "prediction_label": str(fail_row["prediction_label"]),
        "health_status": assessment.status,
        "health_reasons": assessment.reasons,
        "assessment_basis": assessment.basis_summary,
        "assessment": assessment,
        "root_cause_diagnosis": None,
        "top_contributors": top_contributors,
    }



def _evaluate_single_hydraulic(
    sensors: dict[str, Any],
    profile: dict[str, Any],
    threshold: float,
    custom_thresholds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    row_df = pd.DataFrame([sensors])
    errors = validate_hydraulic_dataframe(row_df, require_target=False)
    if errors:
        raise HTTPException(status_code=422, detail="; ".join(errors))

    featured_df, X_mat, feature_names, anom_df, fail_df, fault_df = score_hydraulic_readings(
        row_df, threshold=threshold
    )
    _, _, hyd_rf, hyd_fault_rf = load_hydraulic_artifacts()

    anom_row = anom_df.iloc[0]
    fail_row = fail_df.iloc[0]
    feat_row = featured_df.iloc[0]

    sensor_values = {col: float(feat_row[col]) for col in HYDRAULIC_RAW_FEATURES}
    engineered = {
        "Pressure_drop_PS1_PS2": round(float(feat_row["Pressure_drop_PS1_PS2"]), 4),
        "Hydraulic_power_W": round(float(feat_row["Hydraulic_power_W"]), 4),
        "Volumetric_efficiency_proxy": round(float(feat_row["Volumetric_efficiency_proxy"]), 6),
        "Thermal_cooling_ratio": round(float(feat_row["Thermal_cooling_ratio"]), 4),
    }
    raw_display_map = {**sensor_values, **engineered}
    top_contributors = explain_single_prediction(
        hyd_rf,
        X_mat,
        feature_names=feature_names,
        raw_feature_values=raw_display_map,
        top_k=4,
    )

    fail_prob = float(fail_row["failure_probability"])
    pred_fail = int(fail_row["predicted_failure"])
    diagnosis = diagnose_single_fault(hyd_fault_rf, X_mat) if fail_prob >= threshold else None

    assessment = assess_equipment_health(
        sensor_values=sensor_values,
        profile=profile,
        failure_probability=fail_prob,
        anomaly_index=float(anom_row["anomaly_index"]),
        is_anomaly=bool(anom_row["is_anomaly"]),
        decision_score=float(anom_row["decision_score"]),
        custom_thresholds=custom_thresholds,
    )

    return {
        "sensor_values": sensor_values,
        "engineered_features": engineered,
        "is_anomaly": bool(anom_row["is_anomaly"]),
        "anomaly_label": str(anom_row["anomaly_label"]),
        "decision_score": float(anom_row["decision_score"]),
        "anomaly_index": float(anom_row["anomaly_index"]),
        "failure_probability": fail_prob,
        "predicted_failure": pred_fail,
        "prediction_label": str(fail_row["prediction_label"]),
        "health_status": assessment.status,
        "health_reasons": assessment.reasons,
        "assessment_basis": assessment.basis_summary,
        "assessment": assessment,
        "root_cause_diagnosis": diagnosis,
        "top_contributors": top_contributors,
    }


def _persist_evaluation(
    equipment: dict[str, Any],
    profile_id: str,
    eval_result: dict[str, Any],
    is_simulated: bool,
    auto_alerts: bool,
    db_path: Path,
) -> tuple[int, dict[str, Any]]:
    sensors = eval_result["sensor_values"]
    engineered = eval_result["engineered_features"]
    if profile_id == "industrial_machines":
        record_payload = {
            "air_temp_k": sensors["Air temperature [K]"],
            "process_temp_k": sensors["Process temperature [K]"],
            "rotational_speed_rpm": sensors["Rotational speed [rpm]"],
            "torque_nm": sensors["Torque [Nm]"],
            "tool_wear_min": sensors["Tool wear [min]"],
            "temp_diff_k": engineered["Temp_diff_K"],
            "mechanical_power_w": engineered["Mechanical_power_W"],
            "is_anomaly": eval_result["is_anomaly"],
            "anomaly_index": eval_result["anomaly_index"],
            "decision_score": eval_result["decision_score"],
            "failure_probability": eval_result["failure_probability"],
            "predicted_failure": eval_result["predicted_failure"],
            "health_status": eval_result["health_status"],
            "assessment_basis": eval_result["assessment_basis"],
            "is_simulated": is_simulated,
        }
    elif profile_id == "bearing_systems":
        record_payload = {
            "process_temp_k": sensors.get("Bearing housing temperature [K]"),
            "rotational_speed_rpm": sensors.get("Shaft speed [rpm]"),
            "is_anomaly": eval_result["is_anomaly"],
            "anomaly_index": eval_result["anomaly_index"],
            "decision_score": eval_result["decision_score"],
            "failure_probability": eval_result["failure_probability"],
            "predicted_failure": eval_result["predicted_failure"],
            "health_status": eval_result["health_status"],
            "assessment_basis": eval_result["assessment_basis"],
            "is_simulated": is_simulated,
        }
    else:
        oil_c = sensors.get("Oil temperature TS1 [C]")
        record_payload = {
            "process_temp_k": (float(oil_c) + 273.15) if oil_c is not None else None,
            "is_anomaly": eval_result["is_anomaly"],
            "anomaly_index": eval_result["anomaly_index"],
            "decision_score": eval_result["decision_score"],
            "failure_probability": eval_result["failure_probability"],
            "predicted_failure": eval_result["predicted_failure"],
            "health_status": eval_result["health_status"],
            "assessment_basis": eval_result["assessment_basis"],
            "is_simulated": is_simulated,
        }

    history_id = insert_monitoring_record(int(equipment["id"]), record_payload, db_path=db_path)
    alert_info = process_assessment_alerts(
        equipment=equipment,
        assessment=eval_result["assessment"],
        sensor_values=sensors,
        is_anomaly=eval_result["is_anomaly"],
        decision_score=eval_result["decision_score"],
        anomaly_index=eval_result["anomaly_index"],
        failure_probability=eval_result["failure_probability"],
        is_simulated=is_simulated,
        auto_generate=auto_alerts,
        db_path=db_path,
    )
    return history_id, alert_info


def _execute_simulator_step(equipment_id: int) -> SimulatorStepResponse:
    db_path = _db_path()
    equipment = get_equipment_by_id(equipment_id, db_path=db_path)
    if not equipment:
        raise HTTPException(status_code=404, detail=f"Equipment id={equipment_id} not found.")

    profile = get_profile(equipment["profile_id"])
    if not profile.get("ml_supported", False):
        raise HTTPException(
            status_code=400,
            detail=profile.get("unsupported_reason") or "ML simulation is disabled for this equipment profile.",
        )

    if not hasattr(app.state, "sim_cursors"):
        app.state.sim_cursors = {}
    cursor = int(app.state.sim_cursors.get(equipment_id, 0))

    settings = get_all_settings(db_path=db_path)
    prob_threshold = float(settings.get("failure_prob_threshold", "0.50"))

    if equipment["profile_id"] == "industrial_machines":
        m_type = equipment["machine_type"] if equipment["machine_type"] in {"L", "M", "H"} else None
        stream_df = load_simulation_stream(machine_type=m_type, include_failures_ratio=0.15)
        row_series = stream_df.iloc[cursor % len(stream_df)]
        app.state.sim_cursors[equipment_id] = (cursor + 1) % len(stream_df)

        step_res = step_simulated_reading(equipment, row_series, db_path=db_path)
        sensors = step_res["sensor_values"]

        preprocessor = load_preprocessor()
        rf_model = load_failure_model()
        fault_model = load_fault_diagnosis_model()
        single_df = pd.DataFrame([row_series.to_dict()])
        _, X_mat, _ = transform_for_inference(single_df, preprocessor)
        feature_names = extract_feature_names(preprocessor)
        top_contributors = explain_single_prediction(
            rf_model,
            X_mat,
            feature_names=feature_names,
            raw_feature_values={k: v for k, v in sensors.items() if k != "Type"},
            top_k=4,
        )
        diagnosis = (
            diagnose_single_fault(fault_model, X_mat)
            if step_res["failure_probability"] >= prob_threshold
            else None
        )

        return SimulatorStepResponse(
            equipment_id=int(equipment["id"]),
            equipment_code=str(equipment["equipment_code"]),
            profile_id=str(equipment["profile_id"]),
            history_id=int(step_res["history_id"]),
            sensor_values=sensors,
            is_anomaly=bool(step_res["is_anomaly"]),
            anomaly_label=str(step_res["anomaly_label"]),
            decision_score=float(step_res["decision_score"]),
            anomaly_index=float(step_res["anomaly_index"]),
            failure_probability=float(step_res["failure_probability"]),
            predicted_failure=int(step_res["predicted_failure"]),
            prediction_label=str(step_res["prediction_label"]),
            health_status=str(step_res["health_status"]),
            health_reasons=list(step_res["health_reasons"]),
            basis_summary=str(step_res["basis_summary"]),
            root_cause_diagnosis=diagnosis,
            top_contributors=top_contributors,
            alert_info=step_res["alert_info"],
        )

    auto_alerts = settings.get("auto_generate_alerts", "true").lower() == "true"
    if equipment["profile_id"] == "bearing_systems":
        bearing_stream = generate_bearing_dataset(n_samples=300, fault_ratio=0.15, random_state=42)
        row_dict = bearing_stream.iloc[cursor % len(bearing_stream)][BEARING_RAW_FEATURES].to_dict()
        app.state.sim_cursors[equipment_id] = (cursor + 1) % len(bearing_stream)
        eval_res = _evaluate_single_bearing(
            row_dict,
            profile=profile,
            threshold=prob_threshold,
            custom_thresholds=_custom_thresholds_from_settings(settings),
        )
    else:
        hyd_stream = load_or_build_hydraulic_dataset(random_state=42)
        row_dict = hyd_stream.iloc[cursor % len(hyd_stream)][HYDRAULIC_RAW_FEATURES].to_dict()
        app.state.sim_cursors[equipment_id] = (cursor + 1) % len(hyd_stream)
        eval_res = _evaluate_single_hydraulic(
            row_dict,
            profile=profile,
            threshold=prob_threshold,
            custom_thresholds=_custom_thresholds_from_settings(settings),
        )

    history_id, alert_info = _persist_evaluation(
        equipment=equipment,
        profile_id=str(equipment["profile_id"]),
        eval_result=eval_res,
        is_simulated=True,
        auto_alerts=auto_alerts,
        db_path=db_path,
    )
    return SimulatorStepResponse(
        equipment_id=int(equipment["id"]),
        equipment_code=str(equipment["equipment_code"]),
        profile_id=str(equipment["profile_id"]),
        history_id=history_id,
        sensor_values=eval_res["sensor_values"],
        is_anomaly=eval_res["is_anomaly"],
        anomaly_label=eval_res["anomaly_label"],
        decision_score=eval_res["decision_score"],
        anomaly_index=eval_res["anomaly_index"],
        failure_probability=eval_res["failure_probability"],
        predicted_failure=eval_res["predicted_failure"],
        prediction_label=eval_res["prediction_label"],
        health_status=eval_res["health_status"],
        health_reasons=eval_res["health_reasons"],
        basis_summary=eval_res["assessment_basis"],
        root_cause_diagnosis=eval_res["root_cause_diagnosis"],
        top_contributors=eval_res["top_contributors"],
        alert_info=alert_info,
    )


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return backend, SQLite, profile, and ML artifact readiness."""
    db_path = _db_path()
    db_ok = False
    try:
        initialize_database(db_path=db_path, seed_defaults=True)
        list_equipment(db_path=db_path)
        db_ok = True
    except Exception:
        db_ok = False

    artifacts = {
        "ai4i_preprocessor": PREPROCESSOR_PATH.exists(),
        "ai4i_isolation_forest": ANOMALY_MODEL_PATH.exists(),
        "ai4i_random_forest": FAILURE_MODEL_PATH.exists(),
        "ai4i_fault_diagnosis_rf": FAULT_DIAGNOSIS_MODEL_PATH.exists(),
        "bearing_preprocessor": BEARING_PREPROCESSOR_PATH.exists(),
        "bearing_isolation_forest": BEARING_ISO_MODEL_PATH.exists(),
        "bearing_random_forest": BEARING_RF_MODEL_PATH.exists(),
        "hydraulic_preprocessor": HYDRAULIC_PREPROCESSOR_PATH.exists(),
        "hydraulic_isolation_forest": HYDRAULIC_ISO_MODEL_PATH.exists(),
        "hydraulic_random_forest": HYDRAULIC_RF_MODEL_PATH.exists(),
        "hydraulic_fault_diagnosis_rf": HYDRAULIC_FAULT_DIAGNOSIS_MODEL_PATH.exists(),
        "model_metadata": MODEL_METADATA_PATH.exists(),
    }
    profiles = list(load_all_profiles().keys())
    return HealthResponse(
        status="ok" if db_ok and all(artifacts.values()) else "degraded",
        database_connected=db_ok,
        database_path=str(db_path),
        artifacts=artifacts,
        profiles_loaded=profiles,
    )


@app.get("/api/overview", response_model=OverviewResponse, tags=["Analytics"])
def get_overview() -> OverviewResponse:
    """Return fleet KPI summary, equipment registry, profile info, and model metrics."""
    db_path = _db_path()
    equipment = list_equipment(db_path=db_path)
    active_alerts = get_alerts(status="Active", limit=500, db_path=db_path)
    history = get_monitoring_history(limit=500, db_path=db_path)
    anomalies = get_anomaly_records(limit=500, db_path=db_path)
    profiles = load_all_profiles()
    metadata = _load_metadata()

    kpis = {
        "total_equipment": len(equipment),
        "normal_count": sum(1 for e in equipment if e.get("status") == "Normal"),
        "warning_count": sum(1 for e in equipment if e.get("status") == "Warning"),
        "critical_count": sum(1 for e in equipment if e.get("status") == "Critical"),
        "active_alerts": len(active_alerts),
        "total_readings_logged": len(history),
        "anomalies_logged": len(anomalies),
    }
    return OverviewResponse(
        kpis=kpis,
        equipment=equipment,
        profiles=profiles,
        model_metadata=metadata,
    )


@app.get("/api/equipment", response_model=list[EquipmentResponse], tags=["Equipment"])
def get_equipment_list() -> list[dict[str, Any]]:
    """List all registered equipment units."""
    return list_equipment(db_path=_db_path())


@app.post("/api/equipment", response_model=EquipmentResponse, status_code=201, tags=["Equipment"])
def create_equipment(payload: EquipmentCreateRequest) -> dict[str, Any]:
    """Register a new equipment unit in SQLite."""
    profiles = load_all_profiles()
    if payload.profile_id not in profiles:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown profile_id '{payload.profile_id}'. Available: {sorted(profiles.keys())}",
        )
    db_path = _db_path()
    try:
        new_id = add_equipment(
            equipment_code=payload.equipment_code,
            name=payload.name,
            profile_id=payload.profile_id,
            machine_type=payload.machine_type,
            location=payload.location,
            notes=payload.notes,
            db_path=db_path,
        )
    except (ValueError, DatabaseError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    created = get_equipment_by_id(new_id, db_path=db_path)
    if not created:
        raise HTTPException(status_code=500, detail="Equipment created but could not be retrieved.")
    return created


@app.delete("/api/equipment/{equipment_id}", tags=["Equipment"])
def remove_equipment(equipment_id: int) -> dict[str, Any]:
    """Delete an equipment unit and cascade its monitoring/alert records."""
    db_path = _db_path()
    existing = get_equipment_by_id(equipment_id, db_path=db_path)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Equipment id={equipment_id} not found.")
    delete_equipment(equipment_id, db_path=db_path)
    return {"deleted": True, "equipment_id": equipment_id}


@app.post("/api/predict/single", response_model=SinglePredictResponse, tags=["Prediction & ML"])
def predict_single(payload: SinglePredictRequest) -> SinglePredictResponse:
    """Run anomaly detection, failure prediction, root-cause diagnosis, explainability, and health assessment."""
    db_path = _db_path()
    equipment: dict[str, Any] | None = None
    profile_id = payload.profile_id

    if payload.equipment_id is not None:
        equipment = get_equipment_by_id(payload.equipment_id, db_path=db_path)
        if not equipment:
            raise HTTPException(status_code=404, detail=f"Equipment id={payload.equipment_id} not found.")
        profile_id = profile_id or equipment["profile_id"]

    if not profile_id:
        profile_id = "industrial_machines"

    try:
        profile = get_profile(profile_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not profile.get("ml_supported", False):
        raise HTTPException(
            status_code=400,
            detail=profile.get("unsupported_reason") or f"ML inference is disabled for profile '{profile_id}'.",
        )

    settings = get_all_settings(db_path=db_path)
    threshold = payload.threshold if payload.threshold is not None else float(settings.get("failure_prob_threshold", "0.50"))
    custom_thresholds = _custom_thresholds_from_settings(settings)

    if profile_id == "industrial_machines":
        eval_res = _evaluate_single_industrial(payload.sensors, profile, threshold, custom_thresholds)
    elif profile_id == "bearing_systems":
        eval_res = _evaluate_single_bearing(payload.sensors, profile, threshold, custom_thresholds)
    elif profile_id == "hydraulic_systems":
        eval_res = _evaluate_single_hydraulic(payload.sensors, profile, threshold, custom_thresholds)
    else:
        raise HTTPException(status_code=400, detail=f"No ML pipeline registered for profile '{profile_id}'.")

    persisted_id: int | None = None
    created_alerts: list[int] = []
    if payload.persist and equipment is not None:
        auto_alerts = settings.get("auto_generate_alerts", "true").lower() == "true"
        persisted_id, alert_info = _persist_evaluation(
            equipment=equipment,
            profile_id=profile_id,
            eval_result=eval_res,
            is_simulated=False,
            auto_alerts=auto_alerts,
            db_path=db_path,
        )
        created_alerts = list(alert_info.get("created_alert_ids", []))

    return SinglePredictResponse(
        profile_id=profile_id,
        equipment_id=int(equipment["id"]) if equipment else None,
        is_anomaly=eval_res["is_anomaly"],
        anomaly_label=eval_res["anomaly_label"],
        decision_score=eval_res["decision_score"],
        anomaly_index=eval_res["anomaly_index"],
        failure_probability=eval_res["failure_probability"],
        predicted_failure=eval_res["predicted_failure"],
        prediction_label=eval_res["prediction_label"],
        threshold_used=threshold,
        health_status=eval_res["health_status"],
        health_reasons=eval_res["health_reasons"],
        assessment_basis=eval_res["assessment_basis"],
        root_cause_diagnosis=eval_res["root_cause_diagnosis"],
        top_contributors=eval_res["top_contributors"],
        engineered_features=eval_res["engineered_features"],
        persisted_history_id=persisted_id,
        created_alert_ids=created_alerts,
    )


@app.post("/api/predict/batch", response_model=BatchPredictResponse, tags=["Prediction & ML"])
async def predict_batch(
    file: UploadFile = File(...),
    profile_id: str = Query(default="industrial_machines"),
    threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
) -> BatchPredictResponse:
    """Validate and score an uploaded CSV file for anomalies, failure risks, and health status."""
    try:
        profile = get_profile(profile_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not profile.get("ml_supported", False):
        raise HTTPException(
            status_code=400,
            detail=profile.get("unsupported_reason") or f"ML batch inference is disabled for profile '{profile_id}'.",
        )

    raw_bytes = await file.read()
    try:
        df = load_csv(io.BytesIO(raw_bytes))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db_path = _db_path()
    settings = get_all_settings(db_path=db_path)
    thresh = threshold if threshold is not None else float(settings.get("failure_prob_threshold", "0.50"))
    custom_thresholds = _custom_thresholds_from_settings(settings)

    if profile_id == "industrial_machines":
        val_report = validate_dataset(df, require_target=False)
        if not val_report.is_valid:
            raise HTTPException(status_code=422, detail="; ".join(val_report.errors))

        preprocessor = load_preprocessor()
        iso_model = load_anomaly_model()
        rf_model = load_failure_model()
        fault_model = load_fault_diagnosis_model()

        featured_df, X_mat, _ = transform_for_inference(df, preprocessor)
        anom_df = score_anomalies(iso_model, X_mat)
        fail_df = predict_failures(rf_model, X_mat, threshold=thresh)
        fault_df = predict_fault_diagnosis(fault_model, X_mat)

        scored_rows: list[dict[str, Any]] = []
        status_counts = {"Normal": 0, "Warning": 0, "Critical": 0}
        for i in range(len(featured_df)):
            f_row = featured_df.iloc[i]
            a_row = anom_df.iloc[i]
            p_row = fail_df.iloc[i]
            d_row = fault_df.iloc[i]
            sensor_dict = {
                "Air temperature [K]": float(f_row["Air temperature [K]"]),
                "Process temperature [K]": float(f_row["Process temperature [K]"]),
                "Rotational speed [rpm]": float(f_row["Rotational speed [rpm]"]),
                "Torque [Nm]": float(f_row["Torque [Nm]"]),
                "Tool wear [min]": float(f_row["Tool wear [min]"]),
                "Temp_diff_K": float(f_row["Temp_diff_K"]),
            }
            assessment = assess_equipment_health(
                sensor_values=sensor_dict,
                profile=profile,
                failure_probability=float(p_row["failure_probability"]),
                anomaly_index=float(a_row["anomaly_index"]),
                is_anomaly=bool(a_row["is_anomaly"]),
                decision_score=float(a_row["decision_score"]),
                custom_thresholds=custom_thresholds,
            )
            status_counts[assessment.status] += 1
            scored_rows.append(
                {
                    "Type": str(f_row["Type"]),
                    **{k: round(v, 4) for k, v in sensor_dict.items()},
                    "Mechanical_power_W": round(float(f_row["Mechanical_power_W"]), 2),
                    "is_anomaly": bool(a_row["is_anomaly"]),
                    "anomaly_label": str(a_row["anomaly_label"]),
                    "decision_score": float(a_row["decision_score"]),
                    "anomaly_index": float(a_row["anomaly_index"]),
                    "failure_probability": float(p_row["failure_probability"]),
                    "predicted_failure": int(p_row["predicted_failure"]),
                    "prediction_label": str(p_row["prediction_label"]),
                    "probable_fault_mode": (
                        str(d_row["probable_fault_mode"])
                        if float(p_row["failure_probability"]) >= thresh
                        else None
                    ),
                    "health_status": assessment.status,
                }
            )
    elif profile_id == "bearing_systems":
        errors = validate_bearing_dataframe(df, require_target=False)
        if errors:
            raise HTTPException(status_code=422, detail="; ".join(errors))
        clean_df = df.dropna(subset=BEARING_RAW_FEATURES).reset_index(drop=True)
        if clean_df.empty:
            raise HTTPException(status_code=422, detail="No valid non-null bearing rows found.")

        featured_df, _, _, anom_df, fail_df = score_bearing_readings(clean_df, threshold=thresh)
        scored_rows = []
        status_counts = {"Normal": 0, "Warning": 0, "Critical": 0}
        for i in range(len(featured_df)):
            f_row = featured_df.iloc[i]
            a_row = anom_df.iloc[i]
            p_row = fail_df.iloc[i]
            sensor_dict = {col: float(f_row[col]) for col in BEARING_RAW_FEATURES}
            assessment = assess_equipment_health(
                sensor_values=sensor_dict,
                profile=profile,
                failure_probability=float(p_row["failure_probability"]),
                anomaly_index=float(a_row["anomaly_index"]),
                is_anomaly=bool(a_row["is_anomaly"]),
                decision_score=float(a_row["decision_score"]),
                custom_thresholds=custom_thresholds,
            )
            status_counts[assessment.status] += 1
            scored_rows.append(
                {
                    **{k: round(v, 4) for k, v in sensor_dict.items()},
                    "is_anomaly": bool(a_row["is_anomaly"]),
                    "anomaly_label": str(a_row["anomaly_label"]),
                    "decision_score": float(a_row["decision_score"]),
                    "anomaly_index": float(a_row["anomaly_index"]),
                    "failure_probability": float(p_row["failure_probability"]),
                    "predicted_failure": int(p_row["predicted_failure"]),
                    "prediction_label": str(p_row["prediction_label"]),
                    "probable_fault_mode": None,
                    "health_status": assessment.status,
                }
            )

    else:
        errors = validate_hydraulic_dataframe(df, require_target=False)
        if errors:
            raise HTTPException(status_code=422, detail="; ".join(errors))
        clean_df = df.dropna(subset=HYDRAULIC_RAW_FEATURES).reset_index(drop=True)
        if clean_df.empty:
            raise HTTPException(status_code=422, detail="No valid non-null hydraulic rows found.")

        featured_df, _, _, anom_df, fail_df, fault_df = score_hydraulic_readings(clean_df, threshold=thresh)
        scored_rows = []
        status_counts = {"Normal": 0, "Warning": 0, "Critical": 0}
        for i in range(len(featured_df)):
            f_row = featured_df.iloc[i]
            a_row = anom_df.iloc[i]
            p_row = fail_df.iloc[i]
            d_row = fault_df.iloc[i]
            sensor_dict = {col: float(f_row[col]) for col in HYDRAULIC_RAW_FEATURES}
            assessment = assess_equipment_health(
                sensor_values=sensor_dict,
                profile=profile,
                failure_probability=float(p_row["failure_probability"]),
                anomaly_index=float(a_row["anomaly_index"]),
                is_anomaly=bool(a_row["is_anomaly"]),
                decision_score=float(a_row["decision_score"]),
                custom_thresholds=custom_thresholds,
            )
            status_counts[assessment.status] += 1
            scored_rows.append(
                {
                    **{k: round(v, 4) for k, v in sensor_dict.items()},
                    "is_anomaly": bool(a_row["is_anomaly"]),
                    "anomaly_label": str(a_row["anomaly_label"]),
                    "decision_score": float(a_row["decision_score"]),
                    "anomaly_index": float(a_row["anomaly_index"]),
                    "failure_probability": float(p_row["failure_probability"]),
                    "predicted_failure": int(p_row["predicted_failure"]),
                    "prediction_label": str(p_row["prediction_label"]),
                    "probable_fault_mode": (
                        str(d_row["probable_fault_mode"])
                        if float(p_row["failure_probability"]) >= thresh
                        else None
                    ),
                    "health_status": assessment.status,
                }
            )

    return BatchPredictResponse(
        profile_id=profile_id,
        total_rows_uploaded=int(len(df)),
        valid_rows_scored=len(scored_rows),
        anomalies_detected=sum(1 for r in scored_rows if r["is_anomaly"]),
        failures_predicted=sum(1 for r in scored_rows if r["predicted_failure"] == 1),
        threshold_used=thresh,
        status_counts=status_counts,
        rows=scored_rows,
    )


@app.post("/api/simulator/step/{equipment_id}", response_model=SimulatorStepResponse, tags=["Simulation"])
def simulator_step(equipment_id: int) -> SimulatorStepResponse:
    """Advance one simulated sensor reading for the given equipment unit and persist results."""
    return _execute_simulator_step(equipment_id)


@app.websocket("/ws/telemetry/{equipment_id}")
async def telemetry_websocket(
    websocket: WebSocket,
    equipment_id: int,
    interval: float = Query(default=1.5, ge=0.05, le=10.0),
) -> None:
    """Stream simulated live sensor telemetry, ML scores, and health status every 1.5s."""
    await websocket.accept()
    db_path = _db_path()
    equipment = get_equipment_by_id(equipment_id, db_path=db_path)
    if not equipment:
        await websocket.send_json({"error": f"Equipment id={equipment_id} not found."})
        await websocket.close(code=1008)
        return

    profile = get_profile(equipment["profile_id"])
    if not profile.get("ml_supported", False):
        await websocket.send_json(
            {"error": profile.get("unsupported_reason") or "ML streaming disabled for this profile."}
        )
        await websocket.close(code=1008)
        return

    try:
        while True:
            step = _execute_simulator_step(equipment_id)
            frame = step.model_dump()
            frame["timestamp"] = utc_now_iso()
            frame["is_simulated"] = True
            await websocket.send_json(frame)
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        return


@app.get("/api/history", response_model=HistoryResponse, tags=["History"])
def get_history(
    equipment_id: int | None = Query(default=None),
    health_status: str | None = Query(default=None),
    is_simulated: bool | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> HistoryResponse:
    """Retrieve filtered monitoring history and anomaly snapshots from SQLite."""
    db_path = _db_path()
    rows = get_monitoring_history(equipment_id=equipment_id, limit=limit, db_path=db_path)
    if health_status and health_status != "All":
        rows = [r for r in rows if r.get("health_status") == health_status]
    if is_simulated is not None:
        flag = 1 if is_simulated else 0
        rows = [r for r in rows if r.get("is_simulated") == flag]

    anomalies = get_anomaly_records(equipment_id=equipment_id, limit=limit, db_path=db_path)
    return HistoryResponse(monitoring_history=rows, anomaly_records=anomalies)


@app.get("/api/alerts", response_model=list[AlertResponse], tags=["Alerts & Settings"])
def list_alerts(
    status: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    equipment_id: int | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
) -> list[dict[str, Any]]:
    """Query alerts with optional status, severity, and equipment filters."""
    return get_alerts(
        status=status,
        severity=severity,
        equipment_id=equipment_id,
        limit=limit,
        db_path=_db_path(),
    )


@app.post("/api/alerts/{alert_id}/acknowledge", tags=["Alerts & Settings"])
def ack_single_alert(alert_id: int) -> dict[str, Any]:
    """Acknowledge a single alert by ID."""
    acknowledge_alert(alert_id, db_path=_db_path())
    return {"acknowledged": True, "alert_id": alert_id}


@app.post("/api/alerts/acknowledge-all", tags=["Alerts & Settings"])
def ack_all_alerts() -> dict[str, Any]:
    """Acknowledge all currently active alerts."""
    count = acknowledge_all_alerts(db_path=_db_path())
    return {"acknowledged_count": count}


@app.get("/api/settings", tags=["Alerts & Settings"])
def read_settings() -> dict[str, str]:
    """Return all user-configurable settings from SQLite."""
    return get_all_settings(db_path=_db_path())


@app.put("/api/settings", tags=["Alerts & Settings"])
def save_settings(payload: SettingsUpdateRequest) -> dict[str, str]:
    """Upsert configurable settings in SQLite."""
    db_path = _db_path()
    for key, val in payload.settings.items():
        if isinstance(val, bool):
            str_val = "true" if val else "false"
        else:
            str_val = str(val)
        update_setting(key, str_val, db_path=db_path)
    return get_all_settings(db_path=db_path)


@app.get("/api/reports/export", tags=["Reports"])
def export_report(
    format: Literal["md", "html", "csv"] = Query(default="md"),
) -> Response:
    """Export fleet health & ML evaluation report as Markdown, HTML, or CSV."""
    db_path = _db_path()
    equipment_list = list_equipment(db_path=db_path)
    monitoring_rows = get_monitoring_history(limit=1000, db_path=db_path)
    alerts = get_alerts(status="All", limit=500, db_path=db_path)
    metadata = _load_metadata()

    if format == "csv":
        content_bytes = monitoring_rows_to_csv_bytes(monitoring_rows)
        return Response(
            content=content_bytes,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="smartequip_monitoring_report.csv"'},
        )

    md_text = generate_markdown_report(equipment_list, monitoring_rows, alerts, metadata)
    if format == "html":
        html_text = generate_html_report(md_text, equipment_list, alerts)
        return Response(
            content=html_text,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="smartequip_report.html"'},
        )

    return Response(
        content=md_text,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="smartequip_report.md"'},
    )


# ---------------------------------------------------------------------------
# Production MLOps, Remaining Useful Life (RUL), and RBAC Audit Endpoints
# ---------------------------------------------------------------------------
from dataclasses import asdict
from fastapi import Depends
from src.rul_model import estimate_remaining_useful_life
from src.drift_monitor import evaluate_feature_drift
from src.rbac import list_audit_events, record_audit_event, require_engineer_role


@app.post("/api/rul/estimate")
def api_estimate_rul(payload: Dict[str, Any]):
    profile = payload.get("equipment_profile", "industrial_machines")
    features = payload.get("features", {})
    prob = float(payload.get("failure_probability", 0.25))
    est = estimate_remaining_useful_life(profile, features, prob)
    return asdict(est)


@app.get("/api/mlops/drift/{equipment_profile}")
def api_check_drift(equipment_profile: str):
    if equipment_profile == "bearing_systems":
        from src.bearing_model import BEARING_RAW_FEATURES, generate_bearing_dataset
        base_df = generate_bearing_dataset()
        cols = BEARING_RAW_FEATURES
    elif equipment_profile == "hydraulic_systems":
        from src.hydraulic_model import HYDRAULIC_RAW_FEATURES, generate_hydraulic_dataset
        base_df = generate_hydraulic_dataset()
        cols = HYDRAULIC_RAW_FEATURES
    else:
        from src.data_loader import load_dataset
        from src.preprocessing import RAW_NUMERIC_FEATURES
        base_df = load_dataset()
        cols = RAW_NUMERIC_FEATURES

    history = list_monitoring_history(limit=250)
    live_rows = [h["sensor_payload"] for h in history if h.get("sensor_payload")]
    live_df = pd.DataFrame(live_rows) if live_rows else base_df.sample(min(120, len(base_df)), random_state=7)
    return evaluate_feature_drift(base_df, live_df, cols)


@app.get("/api/audit/logs")
def api_get_audit_logs(limit: int = 50):
    return {"items": list_audit_events(limit=limit)}


from pydantic import BaseModel as _AuditBaseModel


class AuditLogCreateRequest(_AuditBaseModel):
    action: str = "THRESHOLD_UPDATE"
    target: str = "FLEET"
    details: str = ""


@app.post("/api/audit/logs")
def api_create_audit_log(payload: AuditLogCreateRequest, auth: Dict[str, str] = Depends(require_engineer_role)):
    return record_audit_event(
        actor=auth["actor"],
        role=auth["role"],
        action=payload.action,
        target=payload.target,
        details=payload.details,
    )

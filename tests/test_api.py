"""End-to-end integration tests for FastAPI REST and WebSocket endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import SAMPLE_DATASET_PATH
from src.database import initialize_database


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "test_api.db"
    initialize_database(db_path=db_file, seed_defaults=True)
    app.state.db_path = db_file
    app.state.sim_cursors = {}
    with TestClient(app) as test_client:
        yield test_client
    app.state.db_path = None


def test_health_and_overview(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert all(body["artifacts"].values())
    assert set(body["profiles_loaded"]) >= {
        "industrial_machines",
        "bearing_systems",
        "hydraulic_systems",
    }

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    ov_body = ov.json()
    assert ov_body["kpis"]["total_equipment"] == 5
    assert "fault_diagnosis_classifier" in ov_body["model_metadata"]
    assert "bearing_pipeline" in ov_body["model_metadata"]


def test_equipment_crud_and_profile_gating(client: TestClient) -> None:
    eq_list = client.get("/api/equipment").json()
    assert len(eq_list) == 5

    create_resp = client.post(
        "/api/equipment",
        json={
            "equipment_code": "CNC-API-99",
            "name": "API Created CNC",
            "profile_id": "industrial_machines",
            "machine_type": "M",
            "location": "Test Bay",
            "notes": "Created by pytest",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["equipment_code"] == "CNC-API-99"
    assert created["status"] == "Not Assessed"

    del_resp = client.delete(f"/api/equipment/{created['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    missing_del = client.delete(f"/api/equipment/{created['id']}")
    assert missing_del.status_code == 404


def test_predict_single_industrial_bearing_and_hydraulic_gate(client: TestClient) -> None:
    # 1. Industrial machine high-failure-risk reading with explainability + fault diagnosis + DB persistence
    ind_resp = client.post(
        "/api/predict/single",
        json={
            "profile_id": "industrial_machines",
            "equipment_id": 1,
            "persist": True,
            "sensors": {
                "Type": "L",
                "Air temperature [K]": 303.8,
                "Process temperature [K]": 311.9,
                "Rotational speed [rpm]": 1260,
                "Torque [Nm]": 66.0,
                "Tool wear [min]": 235,
            },
        },
    )
    assert ind_resp.status_code == 200
    ind_body = ind_resp.json()
    assert ind_body["predicted_failure"] == 1
    assert ind_body["health_status"] in {"Warning", "Critical"}
    assert len(ind_body["top_contributors"]) == 4
    assert ind_body["root_cause_diagnosis"] is not None
    assert ind_body["persisted_history_id"] is not None
    assert len(ind_body["created_alert_ids"]) >= 1

    # 2. Bearing systems ML prediction
    brg_resp = client.post(
        "/api/predict/single",
        json={
            "profile_id": "bearing_systems",
            "equipment_id": 5,
            "persist": True,
            "sensors": {
                "RMS vibration [mm/s]": 8.5,
                "Peak-to-peak acceleration [g]": 12.2,
                "Bearing housing temperature [K]": 351.0,
                "Shaft speed [rpm]": 2100,
                "Kurtosis": 8.1,
            },
        },
    )
    assert brg_resp.status_code == 200
    brg_body = brg_resp.json()
    assert brg_body["profile_id"] == "bearing_systems"
    assert brg_body["predicted_failure"] == 1
    assert brg_body["health_status"] == "Critical"
    assert len(brg_body["top_contributors"]) == 4

    # 3. Hydraulic systems real UCI ZeMA ML prediction + component root-cause diagnosis
    hyd_resp = client.post(
        "/api/predict/single",
        json={
            "profile_id": "hydraulic_systems",
            "equipment_id": 4,
            "persist": True,
            "sensors": {
                "Main pressure PS1 [bar]": 142.0,
                "Pump pressure PS2 [bar]": 92.0,
                "Motor power EPS1 [W]": 2890.0,
                "Volume flow FS1 [L/min]": 3.4,
                "Oil temperature TS1 [C]": 57.5,
                "Pump vibration VS1 [mm/s]": 1.15,
                "Cooling efficiency CE [%]": 17.5,
                "Cooling power CP [kW]": 2.6,
            },
        },
    )
    assert hyd_resp.status_code == 200
    hyd_body = hyd_resp.json()
    assert hyd_body["profile_id"] == "hydraulic_systems"
    assert hyd_body["predicted_failure"] == 1
    assert len(hyd_body["top_contributors"]) == 4
    assert hyd_body["root_cause_diagnosis"] is not None


def test_batch_predict_and_simulator_and_history_alerts_reports(client: TestClient) -> None:
    # Batch CSV upload
    csv_bytes = SAMPLE_DATASET_PATH.read_bytes()
    batch_resp = client.post(
        "/api/predict/batch?profile_id=industrial_machines",
        files={"file": ("ai4i2020_sample.csv", csv_bytes, "text/csv")},
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.json()
    assert batch_body["valid_rows_scored"] == 100
    assert len(batch_body["rows"]) == 100

    # Simulator step for industrial (id=1) and bearing (id=5)
    sim_ind = client.post("/api/simulator/step/1")
    assert sim_ind.status_code == 200
    assert sim_ind.json()["equipment_id"] == 1

    sim_brg = client.post("/api/simulator/step/5")
    assert sim_brg.status_code == 200
    assert sim_brg.json()["profile_id"] == "bearing_systems"

    # Hydraulic simulator step (id=4)
    sim_hyd = client.post("/api/simulator/step/4")
    assert sim_hyd.status_code == 200
    assert sim_hyd.json()["profile_id"] == "hydraulic_systems"

    # History query
    hist_resp = client.get("/api/history?limit=50")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()["monitoring_history"]) >= 2

    # Alerts & Settings
    # Trigger a critical reading so an alert exists
    client.post(
        "/api/predict/single",
        json={
            "equipment_id": 1,
            "persist": True,
            "sensors": {
                "Type": "L",
                "Air temperature [K]": 303.8,
                "Process temperature [K]": 311.9,
                "Rotational speed [rpm]": 1260,
                "Torque [Nm]": 66.0,
                "Tool wear [min]": 235,
            },
        },
    )
    alerts = client.get("/api/alerts?status=Active").json()
    assert len(alerts) >= 1
    ack_one = client.post(f"/api/alerts/{alerts[0]['id']}/acknowledge")
    assert ack_one.status_code == 200
    assert ack_one.json()["acknowledged"] is True

    ack_all = client.post("/api/alerts/acknowledge-all")
    assert ack_all.status_code == 200

    settings_get = client.get("/api/settings")
    assert settings_get.status_code == 200
    settings_put = client.put("/api/settings", json={"settings": {"failure_prob_threshold": "0.45"}})
    assert settings_put.status_code == 200
    assert settings_put.json()["failure_prob_threshold"] == "0.45"

    # Reports export (md, html, csv)
    for fmt in ("md", "html", "csv"):
        rep = client.get(f"/api/reports/export?format={fmt}")
        assert rep.status_code == 200
        assert len(rep.content) > 50


def test_websocket_telemetry_stream(client: TestClient) -> None:
    with client.websocket_connect("/ws/telemetry/1?interval=0.05") as ws:
        frame1 = ws.receive_json()
        frame2 = ws.receive_json()
        for frame in (frame1, frame2):
            assert frame["equipment_id"] == 1
            assert frame["is_simulated"] is True
            assert "sensor_values" in frame
            assert "anomaly_index" in frame
            assert "failure_probability" in frame
            assert frame["health_status"] in {"Normal", "Warning", "Critical"}

    # Hydraulic profile (id=4) streams live UCI ZeMA telemetry over WebSocket
    with client.websocket_connect("/ws/telemetry/4?interval=0.05") as ws:
        hyd_frame = ws.receive_json()
        assert hyd_frame["equipment_id"] == 4
        assert hyd_frame["profile_id"] == "hydraulic_systems"
        assert "failure_probability" in hyd_frame

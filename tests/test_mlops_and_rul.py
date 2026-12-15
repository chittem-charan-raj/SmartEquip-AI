from fastapi.testclient import TestClient
from api.main import app
from src.rul_model import estimate_remaining_useful_life
from src.drift_monitor import compute_psi
import numpy as np

client = TestClient(app)


def test_rul_estimation_across_profiles():
    est = estimate_remaining_useful_life(
        "industrial_machines",
        {"Tool wear [min]": 235.0, "Torque [Nm]": 66.0, "Rotational speed [rpm]": 1260.0, "Air temperature [K]": 303.8, "Process temperature [K]": 311.9},
        failure_probability=0.93,
    )
    assert est.estimated_rul_hours <= 12.0
    assert "Immediate" in est.maintenance_window


def test_psi_drift_detection():
    rng = np.random.default_rng(42)
    base = rng.normal(40.0, 5.0, 500)
    shifted = rng.normal(55.0, 6.0, 500)
    assert compute_psi(base, base) < 0.05
    assert compute_psi(base, shifted) > 0.25


def test_rbac_enforcement_and_rul_api():
    denied = client.post(
        "/api/audit/logs",
        json={"action": "THRESHOLD_CALIBRATION", "target": "MILL-STD-03"},
        headers={"X-Role": "Operator", "X-Actor": "shift-op-1"},
    )
    assert denied.status_code == 403

    allowed = client.post(
        "/api/audit/logs",
        json={"action": "THRESHOLD_CALIBRATION", "target": "MILL-STD-03", "details": "Verified"},
        headers={"X-Role": "Reliability Engineer", "X-Actor": "charan"},
    )
    assert allowed.status_code == 200
    assert allowed.json()["actor"] == "charan"

from src.leakage_audit import run_leakage_audit
from src.real_world_validation import (
    run_real_world_stress_validation,
    validate_physical_sensor_bounds,
)


def test_leakage_audit_passes() -> None:
    audit = run_leakage_audit()
    assert audit["passed"] is True
    assert audit["status"] == "VERIFIED LEAKAGE-FREE"
    assert len(audit["checks"]) == 4


def test_physical_bounds_and_real_world_stress_validation() -> None:
    valid = validate_physical_sensor_bounds({
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1480,
        "Torque [Nm]": 42.0,
        "Tool wear [min]": 95,
    })
    assert valid["physically_valid"] is True

    invalid = validate_physical_sensor_bounds({
        "Air temperature [K]": 315.0,
        "Process temperature [K]": 305.0,
        "Rotational speed [rpm]": -10,
        "Torque [Nm]": 42.0,
        "Tool wear [min]": 95,
    })
    assert invalid["physically_valid"] is False
    assert len(invalid["violations"]) >= 2

    stress = run_real_world_stress_validation()
    assert stress["monotonic_escalation_verified"] is True
    probs = [r["predicted_failure_prob"] for r in stress["regime_results"]]
    assert probs[0] <= probs[1] < probs[2]

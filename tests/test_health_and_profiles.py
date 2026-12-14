"""Tests for configurable equipment profiles and explainable health assessment."""

from __future__ import annotations

import pytest

from equipment_profiles.profile_manager import get_profile, load_all_profiles
from src.health_assessment import assess_equipment_health


def test_all_three_profiles_load_correctly() -> None:
    profiles = load_all_profiles()
    assert {"industrial_machines", "hydraulic_systems", "bearing_systems"}.issubset(profiles.keys())
    assert profiles["industrial_machines"]["ml_supported"] is True
    assert profiles["hydraulic_systems"]["ml_supported"] is False
    assert profiles["bearing_systems"]["ml_supported"] is False


def test_health_assessment_normal_warning_critical() -> None:
    profile = get_profile("industrial_machines")

    normal_res = assess_equipment_health(
        sensor_values={
            "Air temperature [K]": 299.0,
            "Process temperature [K]": 309.5,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 80.0,
        },
        profile=profile,
        failure_probability=0.05,
        anomaly_index=0.20,
        is_anomaly=False,
    )
    assert normal_res.status == "Normal"
    assert normal_res.ml_used is True

    warn_res = assess_equipment_health(
        sensor_values={
            "Air temperature [K]": 299.0,
            "Process temperature [K]": 309.5,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 195.0,
        },
        profile=profile,
        failure_probability=0.40,
        anomaly_index=0.60,
        is_anomaly=True,
    )
    assert warn_res.status == "Warning"
    assert len(warn_res.reasons) >= 2

    crit_res = assess_equipment_health(
        sensor_values={
            "Air temperature [K]": 304.3,
            "Process temperature [K]": 313.6,
            "Rotational speed [rpm]": 1500.0,
            "Torque [Nm]": 68.0,
            "Tool wear [min]": 230.0,
        },
        profile=profile,
        failure_probability=0.82,
        anomaly_index=0.85,
        is_anomaly=True,
    )
    assert crit_res.status == "Critical"


def test_unsupported_profile_disables_ml_and_uses_rules_only() -> None:
    hyd_profile = get_profile("hydraulic_systems")
    res = assess_equipment_health(
        sensor_values={
            "Pressure [bar]": 310.0,
            "Flow rate [L/min]": 60.0,
            "Oil temperature [K]": 320.0,
            "Pump vibration [mm/s]": 2.5,
            "Reservoir level [%]": 80.0,
        },
        profile=hyd_profile,
        failure_probability=0.99,  # Must be ignored because ml_supported is False!
        is_anomaly=True,
    )
    assert res.ml_used is False
    assert res.status == "Critical"
    assert "Pressure [bar]" in res.reasons[0]


def test_unknown_profile_raises() -> None:
    with pytest.raises(KeyError):
        get_profile("non_existent_profile")

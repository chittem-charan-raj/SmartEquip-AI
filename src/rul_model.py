"""Remaining Useful Life (RUL) regression & maintenance window estimator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict
import numpy as np


@dataclass
class RULEstimate:
    equipment_profile: str
    estimated_rul_hours: float
    health_index_pct: float
    degradation_rate_per_hour: float
    maintenance_window: str
    recommended_action: str


def estimate_remaining_useful_life(
    equipment_profile: str,
    features: Dict[str, Any],
    failure_probability: float,
) -> RULEstimate:
    """Estimate Remaining Useful Life (hours) and maintenance urgency from sensor physics + ML probability."""
    prob = float(np.clip(failure_probability, 0.0, 0.999))

    if equipment_profile == "industrial_machines":
        tool_wear = float(features.get("Tool wear [min]", 0.0))
        torque = float(features.get("Torque [Nm]", 40.0))
        rpm = float(features.get("Rotational speed [rpm]", 1500.0))
        temp_diff = float(features.get("Process temperature [K]", 310.0)) - float(features.get("Air temperature [K]", 300.0))

        load_factor = max(0.6, (torque / 40.0) * (1500.0 / max(rpm, 500.0)))
        heat_factor = 1.0 + max(0.0, (8.6 - temp_diff) * 0.08)
        effective_wear = tool_wear * load_factor * heat_factor
        remaining_wear_budget = max(0.0, 250.0 - effective_wear)

        base_hours = (remaining_wear_budget / max(load_factor, 0.5)) * 0.45
        rul_hours = round(max(0.5, base_hours * (1.0 - 0.85 * prob)), 1)
        health_index = round(float(np.clip((1.0 - prob) * (remaining_wear_budget / 250.0) * 100.0, 1.0, 100.0)), 1)
        deg_rate = round(load_factor * heat_factor * 1.15, 2)

    elif equipment_profile == "bearing_systems":
        rms = float(features.get("RMS vibration [mm/s]", 2.0))
        kurtosis = float(features.get("Kurtosis", 3.0))
        temp = float(features.get("Bearing housing temperature [K]", 310.0))

        vib_stress = max(0.0, (rms - 1.5) / 7.5)
        impulsiveness = max(0.0, (kurtosis - 3.0) / 6.0)
        thermal_stress = max(0.0, (temp - 308.0) / 45.0)
        wear_fraction = float(np.clip(0.45 * vib_stress + 0.35 * impulsiveness + 0.20 * thermal_stress, 0.0, 0.98))

        rul_hours = round(max(0.5, 240.0 * (1.0 - wear_fraction) * (1.0 - 0.80 * prob)), 1)
        health_index = round(float(np.clip((1.0 - max(wear_fraction, prob)) * 100.0, 1.0, 100.0)), 1)
        deg_rate = round(1.0 + 3.5 * wear_fraction, 2)

    else:  # hydraulic_systems
        cooler_eff = float(features.get("Cooler_efficiency_pct", 95.0))
        valve_cond = float(features.get("Valve_condition_pct", 95.0))
        pump_leak = float(features.get("Internal_pump_leakage_idx", 0.1))
        accum_bar = float(features.get("Accumulator_pressure_bar", 130.0))

        sub_health = np.mean([
            np.clip(cooler_eff / 100.0, 0.0, 1.0),
            np.clip(valve_cond / 100.0, 0.0, 1.0),
            np.clip(1.0 - pump_leak / 2.0, 0.0, 1.0),
            np.clip(accum_bar / 130.0, 0.0, 1.0),
        ])
        rul_hours = round(max(0.5, 320.0 * float(sub_health) * (1.0 - 0.85 * prob)), 1)
        health_index = round(float(np.clip(sub_health * (1.0 - 0.6 * prob) * 100.0, 1.0, 100.0)), 1)
        deg_rate = round(1.0 + 2.8 * (1.0 - float(sub_health)), 2)

    if rul_hours <= 12.0 or prob >= 0.75:
        window = "Immediate (< 12 hrs)"
        action = "Schedule immediate controlled shutdown and inspect primary fault subsystem."
    elif rul_hours <= 48.0 or prob >= 0.45:
        window = "Next Shift (12 - 48 hrs)"
        action = "Queue preventive maintenance work order during next planned shift changeover."
    else:
        window = "Routine Cycle (> 48 hrs)"
        action = "Continue standard condition-based telemetry monitoring."

    return RULEstimate(
        equipment_profile=equipment_profile,
        estimated_rul_hours=rul_hours,
        health_index_pct=health_index,
        degradation_rate_per_hour=deg_rate,
        maintenance_window=window,
        recommended_action=action,
    )

"""Domain-grounded feature engineering for industrial equipment sensor readings."""

from __future__ import annotations

import math

import pandas as pd

from src.config import ENGINEERED_FEATURE_COLUMNS, NUMERIC_SENSOR_COLUMNS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical operational features strictly from raw sensor readings.

    Engineered features:
    - Temp_diff_K: Process temperature minus air temperature (heat dissipation margin).
    - Mechanical_power_W: Shaft mechanical power = Torque [Nm] * omega [rad/s].
    - Wear_torque_strain: Cumulative tool wear multiplied by applied torque.
    - Temp_ratio: Process temperature divided by air temperature.

    Zero target or failure-subtype columns are accessed, preserving leak-free inference.
    """
    missing = [col for col in NUMERIC_SENSOR_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot engineer features; missing required numeric sensor column(s): {', '.join(missing)}"
        )

    out = df.copy()
    air_temp = out["Air temperature [K]"].astype(float)
    proc_temp = out["Process temperature [K]"].astype(float)
    rpm = out["Rotational speed [rpm]"].astype(float)
    torque = out["Torque [Nm]"].astype(float)
    tool_wear = out["Tool wear [min]"].astype(float)

    out["Temp_diff_K"] = proc_temp - air_temp
    angular_velocity_rad_s = rpm * (2.0 * math.pi / 60.0)
    out["Mechanical_power_W"] = torque * angular_velocity_rad_s
    out["Wear_torque_strain"] = tool_wear * torque
    out["Temp_ratio"] = proc_temp / air_temp.replace(0.0, float("nan"))

    return out


def get_engineered_feature_descriptions() -> dict[str, str]:
    """Return human-readable explanations for all engineered features."""
    return {
        "Temp_diff_K": "Temperature differential (Process [K] - Air [K]); low margins relate to heat dissipation stress.",
        "Mechanical_power_W": "Mechanical shaft power in Watts: Torque [Nm] * Rotational speed [rad/s].",
        "Wear_torque_strain": "Overstrain proxy combining Tool wear [min] and Torque [Nm].",
        "Temp_ratio": "Ratio of Process temperature [K] to Air temperature [K].",
    }


assert list(get_engineered_feature_descriptions().keys()) == ENGINEERED_FEATURE_COLUMNS

"""Real-world physical plausibility, monotonicity, and stress validation suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def validate_physical_sensor_bounds(reading: dict[str, float]) -> dict[str, Any]:
    """Check whether a sensor payload obeys industrial thermodynamics and mechanical bounds."""
    violations: list[str] = []
    air_k = float(reading.get("Air temperature [K]", 300.0))
    proc_k = float(reading.get("Process temperature [K]", 310.0))
    rpm = float(reading.get("Rotational speed [rpm]", 1500.0))
    torque = float(reading.get("Torque [Nm]", 40.0))
    wear = float(reading.get("Tool wear [min]", 0.0))

    if proc_k < air_k:
        violations.append(f"Thermodynamic violation: Process temp ({proc_k} K) < Air temp ({air_k} K).")
    if not (250.0 <= air_k <= 350.0):
        violations.append(f"Ambient temperature out of sensor range: {air_k} K.")
    if rpm <= 0 or rpm > 10000:
        violations.append(f"Rotational speed out of mechanical bounds: {rpm} rpm.")
    if torque < 0 or torque > 200:
        violations.append(f"Torque out of mechanical bounds: {torque} Nm.")
    if wear < 0 or wear > 500:
        violations.append(f"Tool wear out of lifecycle bounds: {wear} min.")

    return {
        "physically_valid": len(violations) == 0,
        "violations": violations,
    }


def run_real_world_stress_validation(dataset_path: Path | None = None) -> dict[str, Any]:
    """Verify monotonic failure probability escalation across real-world degradation regimes."""
    csv_path = dataset_path or next(Path("data/raw").glob("*.csv"))
    df = pd.read_csv(csv_path)

    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    rf.fit(df[FEATURE_COLS], df["Machine failure"])

    regimes = pd.DataFrame([
        {
            "regime": "1. Nominal Baseline Operation",
            "Air temperature [K]": 298.5,
            "Process temperature [K]": 308.8,
            "Rotational speed [rpm]": 1520,
            "Torque [Nm]": 38.0,
            "Tool wear [min]": 45,
        },
        {
            "regime": "2. Elevated Load & Incipient Overstrain",
            "Air temperature [K]": 302.4,
            "Process temperature [K]": 310.8,
            "Rotational speed [rpm]": 1320,
            "Torque [Nm]": 58.5,
            "Tool wear [min]": 195,
        },
        {
            "regime": "3. Severe Overstrain + Thermal Stress",
            "Air temperature [K]": 303.9,
            "Process temperature [K]": 312.2,
            "Rotational speed [rpm]": 1265,
            "Torque [Nm]": 66.5,
            "Tool wear [min]": 232,
        },
    ])

    probs = rf.predict_proba(regimes[FEATURE_COLS])[:, 1]
    regimes["predicted_failure_prob"] = [round(float(p), 4) for p in probs]
    monotonic = bool(probs[0] <= probs[1] < probs[2])

    return {
        "monotonic_escalation_verified": monotonic,
        "status": "PASS — Monotonic Risk Escalation Confirmed" if monotonic else "WARN — Non-Monotonic Curve",
        "regime_results": regimes[["regime", "Torque [Nm]", "Tool wear [min]", "predicted_failure_prob"]].to_dict(orient="records"),
    }

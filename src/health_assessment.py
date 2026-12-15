"""Transparent rule- and model-based equipment health assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HealthAssessment:
    """Explainable health status decision for an equipment reading."""

    status: str  # "Normal", "Warning", or "Critical"
    reasons: list[str] = field(default_factory=list)
    triggered_rules: list[dict[str, Any]] = field(default_factory=list)
    basis_summary: str = ""
    ml_used: bool = False


def _evaluate_numeric_thresholds(
    metrics: dict[str, float],
    thresholds: dict[str, dict[str, float]],
) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Check numeric sensor/model metrics against warning and critical bounds."""
    severity = "Normal"
    reasons: list[str] = []
    triggered: list[dict[str, Any]] = []

    def escalate(target: str) -> None:
        nonlocal severity
        order = {"Normal": 0, "Warning": 1, "Critical": 2}
        if order[target] > order[severity]:
            severity = target

    for metric_name, bounds in thresholds.items():
        if metric_name not in metrics or metrics[metric_name] is None:
            continue
        val = float(metrics[metric_name])

        if "critical_high" in bounds and val >= bounds["critical_high"]:
            escalate("Critical")
            msg = f"{metric_name} ({val:.3g}) >= critical high threshold ({bounds['critical_high']:.3g})"
            reasons.append(msg)
            triggered.append({"metric": metric_name, "level": "Critical", "value": val, "bound": bounds["critical_high"], "direction": "high"})
        elif "warning_high" in bounds and val >= bounds["warning_high"]:
            escalate("Warning")
            msg = f"{metric_name} ({val:.3g}) >= warning high threshold ({bounds['warning_high']:.3g})"
            reasons.append(msg)
            triggered.append({"metric": metric_name, "level": "Warning", "value": val, "bound": bounds["warning_high"], "direction": "high"})

        if "critical_low" in bounds and val <= bounds["critical_low"]:
            escalate("Critical")
            msg = f"{metric_name} ({val:.3g}) <= critical low threshold ({bounds['critical_low']:.3g})"
            reasons.append(msg)
            triggered.append({"metric": metric_name, "level": "Critical", "value": val, "bound": bounds["critical_low"], "direction": "low"})
        elif "warning_low" in bounds and val <= bounds["warning_low"]:
            escalate("Warning")
            msg = f"{metric_name} ({val:.3g}) <= warning low threshold ({bounds['warning_low']:.3g})"
            reasons.append(msg)
            triggered.append({"metric": metric_name, "level": "Warning", "value": val, "bound": bounds["warning_low"], "direction": "low"})

    return severity, reasons, triggered


def assess_equipment_health(
    sensor_values: dict[str, float],
    profile: dict[str, Any],
    failure_probability: float | None = None,
    anomaly_index: float | None = None,
    is_anomaly: bool | None = None,
    decision_score: float | None = None,
    custom_thresholds: dict[str, dict[str, float]] | None = None,
) -> HealthAssessment:
    """Assess equipment health as Normal, Warning, or Critical with explicit reasoning.

    - Uses profile-configured (or user-overridden) sensor thresholds.
    - Incorporates ML outputs ONLY when `profile["ml_supported"]` is True.
    - Never fabricates an arbitrary scientific health score; status derives transparently
      from documented threshold and model rules.
    """
    thresholds = dict(profile.get("thresholds", {}))
    if custom_thresholds:
        for key, val in custom_thresholds.items():
            thresholds[key] = val

    metrics: dict[str, float] = {k: float(v) for k, v in sensor_values.items() if v is not None}

    if (
        "Process temperature [K]" in metrics
        and "Air temperature [K]" in metrics
        and "Temp_diff_K" not in metrics
    ):
        metrics["Temp_diff_K"] = metrics["Process temperature [K]"] - metrics["Air temperature [K]"]

    ml_supported = bool(profile.get("ml_supported", False))
    ml_used = False

    if ml_supported:
        if failure_probability is not None:
            metrics["failure_probability"] = float(failure_probability)
            ml_used = True
        if anomaly_index is not None:
            metrics["anomaly_index"] = float(anomaly_index)
            ml_used = True

    status, reasons, triggered = _evaluate_numeric_thresholds(metrics, thresholds)

    if ml_supported and is_anomaly:
        ml_used = True
        score_note = f" (decision score: {decision_score:.4f})" if decision_score is not None else ""
        anom_msg = (
            f"Isolation Forest flagged operating pattern as statistically anomalous{score_note}. "
            "Note: statistical anomaly does not by itself confirm a physical fault."
        )
        if anom_msg not in reasons:
            reasons.append(anom_msg)
        if status == "Normal":
            status = "Warning"

    if not reasons:
        if ml_supported and ml_used:
            reasons.append(
                "All monitored sensors, Isolation Forest anomaly index, and Random Forest failure "
                "probability are within configured normal operating thresholds."
            )
        else:
            reasons.append(
                "All monitored sensor readings are within configured profile threshold bounds "
                "(rule-based evaluation only)."
            )

    if ml_supported:
        basis_summary = (
            f"Status '{status}' determined by combining configurable sensor thresholds "
            f"with {profile.get('dataset_source', 'domain-calibrated')} ML outputs (Random Forest failure probability + Isolation Forest anomaly signal). "
            "Thresholds are operational configuration rules, not a certified physical degradation metric."
        )
    else:
        basis_summary = (
            f"Status '{status}' determined strictly by configurable rule thresholds for profile "
            f"'{profile.get('display_name', profile.get('profile_id', 'unknown'))}'. "
            "ML predictions are disabled because no domain-specific dataset is loaded for this equipment category."
        )

    if failure_probability is not None and failure_probability >= 0.85 and is_anomaly:
        status = "Critical"
        reasons.append(f"High ML failure probability ({failure_probability:.1%}) combined with anomalous sensor signature.")

    return HealthAssessment(
        status=status,
        reasons=reasons,
        triggered_rules=triggered,
        basis_summary=basis_summary,
        ml_used=ml_used,
    )

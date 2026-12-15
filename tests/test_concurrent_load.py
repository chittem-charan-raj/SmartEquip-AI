"""Concurrent multi-threaded load test verifying SQLite telemetry and RBAC audit reliability."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from src.database import get_audit_logs, get_monitoring_history, insert_monitoring_record, log_audit_event


def test_concurrent_telemetry_and_audit_writes() -> None:
    def _worker(idx: int) -> bool:
        eq_id = (idx % 4) + 1
        record = {
            "air_temp_k": 300.0 + (idx % 5) * 0.2,
            "process_temp_k": 310.2 + (idx % 5) * 0.2,
            "rotational_speed_rpm": 1500 + idx,
            "torque_nm": 42.0 + (idx % 8),
            "tool_wear_min": 50 + idx,
            "anomaly_score": -0.05,
            "anomaly_index": 0.18,
            "is_anomaly": False,
            "failure_prob": 0.12,
            "predicted_fault": "No Failure",
            "health_status": "Normal",
        }
        insert_monitoring_record(eq_id, record)
        log_audit_event(
            actor=f"worker_{idx % 3}",
            role="Reliability Engineer",
            action="ALERT_ACKNOWLEDGEMENT",
            target=f"CONC-UNIT-{eq_id}",
            details=f"Concurrent load verification batch #{idx}",
        )
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(24)))

    assert all(results)
    assert len(get_monitoring_history(limit=30)) >= 24
    assert len(get_audit_logs(limit=30)) >= 24

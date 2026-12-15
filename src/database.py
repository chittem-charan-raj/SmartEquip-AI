"""SQLite persistence layer for SmartEquip AI with safe error handling."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import DATABASE_PATH, ensure_directories


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseError(RuntimeError):
    """Raised when a SQLite database operation fails."""


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row_factory and foreign keys enabled."""
    target = db_path or DATABASE_PATH
    ensure_directories()
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(target), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"SQLite error: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def initialize_database(db_path: Path | None = None, seed_defaults: bool = True) -> Path:
    """Create all SmartEquip AI tables if missing and optionally seed default equipment/settings."""
    target = db_path or DATABASE_PATH
    with get_connection(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS equipment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_code TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                profile_id TEXT NOT NULL,
                machine_type TEXT NOT NULL DEFAULT 'M',
                location TEXT NOT NULL DEFAULT 'Plant Floor A',
                status TEXT NOT NULL DEFAULT 'Not Assessed',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS monitoring_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                air_temp_k REAL,
                process_temp_k REAL,
                rotational_speed_rpm REAL,
                torque_nm REAL,
                tool_wear_min REAL,
                temp_diff_k REAL,
                mechanical_power_w REAL,
                is_anomaly INTEGER,
                anomaly_index REAL,
                decision_score REAL,
                failure_probability REAL,
                predicted_failure INTEGER,
                health_status TEXT NOT NULL,
                assessment_basis TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (equipment_id) REFERENCES equipment(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS anomaly_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                decision_score REAL NOT NULL,
                anomaly_index REAL NOT NULL,
                sensor_snapshot_json TEXT NOT NULL,
                notes TEXT DEFAULT '',
                is_simulated INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (equipment_id) REFERENCES equipment(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                equipment_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                severity TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Active',
                acknowledged_at TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        if seed_defaults:
            existing_eq = conn.execute("SELECT COUNT(*) FROM equipment").fetchone()[0]
            if existing_eq == 0:
                now = utc_now_iso()
                default_units = [
                    (
                        "CNC-MILL-01",
                        "Primary CNC Milling Unit 01",
                        "industrial_machines",
                        "M",
                        "Bay A - Precision Machining",
                        "Normal",
                        "Monitored via AI4I 2020 predictive maintenance pipeline.",
                        now,
                    ),
                    (
                        "LATHE-HVY-02",
                        "Heavy Duty Lathe Unit 02",
                        "industrial_machines",
                        "H",
                        "Bay A - Heavy Turning",
                        "Normal",
                        "High-quality grade machining unit (AI4I Type H).",
                        now,
                    ),
                    (
                        "MILL-STD-03",
                        "Standard Production Mill 03",
                        "industrial_machines",
                        "L",
                        "Bay B - General Line",
                        "Normal",
                        "Standard duty machining unit (AI4I Type L).",
                        now,
                    ),
                    (
                        "HYD-PUMP-01",
                        "Hydraulic Press Power Unit (Template)",
                        "hydraulic_systems",
                        "N/A",
                        "Bay C - Press Line",
                        "Normal",
                        "Configurable hydraulic template; ML disabled pending hydraulic telemetry dataset.",
                        now,
                    ),
                    (
                        "BRG-SHAFT-01",
                        "Main Drive Bearing Assembly (Template)",
                        "bearing_systems",
                        "N/A",
                        "Bay D - Conveyor Drive",
                        "Normal",
                        "Configurable bearing template; ML disabled pending bearing vibration dataset.",
                        now,
                    ),
                ]
                conn.executemany(
                    """
                    INSERT INTO equipment (
                        equipment_code, name, profile_id, machine_type, location, status, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    default_units,
                )

            default_settings = {
                "failure_prob_threshold": "0.50",
                "failure_prob_warning": "0.35",
                "failure_prob_critical": "0.65",
                "anomaly_index_warning": "0.55",
                "anomaly_index_critical": "0.78",
                "simulation_interval_sec": "1.5",
                "auto_generate_alerts": "true",
            }
            now = utc_now_iso()
            for k, v in default_settings.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )
    return target


def list_equipment(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all registered equipment units ordered by id."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM equipment ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def get_equipment_by_id(equipment_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single equipment unit by primary key."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM equipment WHERE id = ?", (equipment_id,)).fetchone()
        return dict(row) if row else None


def add_equipment(
    equipment_code: str,
    name: str,
    profile_id: str,
    machine_type: str = "M",
    location: str = "Plant Floor A",
    notes: str = "",
    db_path: Path | None = None,
) -> int:
    """Insert a new equipment record and return its id."""
    code = equipment_code.strip()
    clean_name = name.strip()
    if not code or not clean_name:
        raise ValueError("Equipment code and name are required.")

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO equipment (
                equipment_code, name, profile_id, machine_type, location, status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, 'Not Assessed', ?, ?)
            """,
            (code, clean_name, profile_id, machine_type, location.strip(), notes.strip(), utc_now_iso()),
        )
        return int(cursor.lastrowid)


def update_equipment_status(
    equipment_id: int,
    status: str,
    db_path: Path | None = None,
) -> None:
    """Update current operational health status for an equipment unit."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE equipment SET status = ? WHERE id = ?",
            (status, equipment_id),
        )


def delete_equipment(equipment_id: int, db_path: Path | None = None) -> None:
    """Delete an equipment unit and cascade its history/alerts."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM equipment WHERE id = ?", (equipment_id,))


def insert_monitoring_record(
    equipment_id: int,
    record: dict[str, Any],
    db_path: Path | None = None,
) -> int:
    """Persist a single monitoring reading (simulated or uploaded evaluation)."""
    ts = record.get("timestamp") or utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO monitoring_history (
                equipment_id, timestamp, air_temp_k, process_temp_k,
                rotational_speed_rpm, torque_nm, tool_wear_min, temp_diff_k,
                mechanical_power_w, is_anomaly, anomaly_index, decision_score,
                failure_probability, predicted_failure, health_status,
                assessment_basis, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                equipment_id,
                ts,
                record.get("air_temp_k"),
                record.get("process_temp_k"),
                record.get("rotational_speed_rpm"),
                record.get("torque_nm"),
                record.get("tool_wear_min"),
                record.get("temp_diff_k"),
                record.get("mechanical_power_w"),
                int(bool(record["is_anomaly"])) if record.get("is_anomaly") is not None else None,
                record.get("anomaly_index"),
                record.get("decision_score"),
                record.get("failure_probability"),
                int(record["predicted_failure"]) if record.get("predicted_failure") is not None else None,
                record.get("health_status", "Normal"),
                record.get("assessment_basis", ""),
                int(bool(record.get("is_simulated", True))),
            ),
        )
        conn.execute(
            "UPDATE equipment SET status = ? WHERE id = ?",
            (record.get("health_status", "Normal"), equipment_id),
        )
        return int(cursor.lastrowid)


def get_monitoring_history(
    equipment_id: int | None = None,
    limit: int = 200,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve recent monitoring history joined with equipment metadata."""
    query = """
        SELECT mh.*, e.equipment_code, e.name AS equipment_name, e.profile_id
        FROM monitoring_history mh
        JOIN equipment e ON mh.equipment_id = e.id
    """
    params: list[Any] = []
    if equipment_id is not None:
        query += " WHERE mh.equipment_id = ?"
        params.append(equipment_id)
    query += " ORDER BY mh.id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def insert_anomaly_record(
    equipment_id: int,
    decision_score: float,
    anomaly_index: float,
    sensor_snapshot: dict[str, Any],
    notes: str = "",
    is_simulated: bool = True,
    timestamp: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Persist a detected anomaly snapshot to SQLite."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO anomaly_records (
                equipment_id, timestamp, decision_score, anomaly_index,
                sensor_snapshot_json, notes, is_simulated
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                equipment_id,
                timestamp or utc_now_iso(),
                float(decision_score),
                float(anomaly_index),
                json.dumps(sensor_snapshot),
                notes,
                int(bool(is_simulated)),
            ),
        )
        return int(cursor.lastrowid)


def get_anomaly_records(
    equipment_id: int | None = None,
    limit: int = 200,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve persisted anomaly records."""
    query = """
        SELECT ar.*, e.equipment_code, e.name AS equipment_name
        FROM anomaly_records ar
        JOIN equipment e ON ar.equipment_id = e.id
    """
    params: list[Any] = []
    if equipment_id is not None:
        query += " WHERE ar.equipment_id = ?"
        params.append(equipment_id)
    query += " ORDER BY ar.id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def insert_alert(
    equipment_id: int,
    severity: str,
    category: str,
    title: str,
    message: str,
    timestamp: str | None = None,
    db_path: Path | None = None,
) -> int:
    """Create an alert record in SQLite."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO alerts (
                equipment_id, timestamp, severity, category, title, message, status
            ) VALUES (?, ?, ?, ?, ?, ?, 'Active')
            """,
            (
                equipment_id,
                timestamp or utc_now_iso(),
                severity,
                category,
                title,
                message,
            ),
        )
        return int(cursor.lastrowid)


def get_alerts(
    status: str | None = None,
    severity: str | None = None,
    equipment_id: int | None = None,
    limit: int = 200,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query alerts with optional status, severity, and equipment filters."""
    query = """
        SELECT a.*, e.equipment_code, e.name AS equipment_name
        FROM alerts a
        JOIN equipment e ON a.equipment_id = e.id
        WHERE 1=1
    """
    params: list[Any] = []
    if status and status != "All":
        query += " AND a.status = ?"
        params.append(status)
    if severity and severity != "All":
        query += " AND a.severity = ?"
        params.append(severity)
    if equipment_id is not None:
        query += " AND a.equipment_id = ?"
        params.append(equipment_id)

    query += " ORDER BY a.id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def acknowledge_alert(alert_id: int, db_path: Path | None = None) -> None:
    """Mark an alert as acknowledged with UTC timestamp."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE alerts SET status = 'Acknowledged', acknowledged_at = ? WHERE id = ?",
            (utc_now_iso(), alert_id),
        )


def acknowledge_all_alerts(db_path: Path | None = None) -> int:
    """Acknowledge all currently active alerts and return count updated."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE alerts SET status = 'Acknowledged', acknowledged_at = ? WHERE status = 'Active'",
            (utc_now_iso(),),
        )
        return int(cursor.rowcount)


def clear_monitoring_history(equipment_id: int | None = None, db_path: Path | None = None) -> None:
    """Clear monitoring history (optionally scoped to one equipment unit)."""
    with get_connection(db_path) as conn:
        if equipment_id is not None:
            conn.execute("DELETE FROM monitoring_history WHERE equipment_id = ?", (equipment_id,))
        else:
            conn.execute("DELETE FROM monitoring_history")


def get_all_settings(db_path: Path | None = None) -> dict[str, str]:
    """Load all persisted application settings."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: row["value"] for row in rows}


def update_setting(key: str, value: str, db_path: Path | None = None) -> None:
    """Upsert a user-configurable setting in SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, str(value), utc_now_iso()),
        )


def get_audit_logs(limit: int = 50) -> list[dict]:
    import sqlite3
    conn = sqlite3.connect("database/smartequip.db")
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM governance_audit_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []
    finally:
        conn.close()


def log_audit_event(actor: str, role: str, action: str, target: str = "", details: str = "") -> None:
    import sqlite3
    from datetime import datetime, timezone
    conn = sqlite3.connect("database/smartequip.db")
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS governance_audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                actor TEXT,
                role TEXT,
                action TEXT,
                target TEXT,
                details TEXT
            )
        """)
        conn.execute(
            "INSERT INTO governance_audit_logs (timestamp, actor, role, action, target, details) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), actor, role, action, target, details),
        )
        conn.commit()
    finally:
        conn.close()

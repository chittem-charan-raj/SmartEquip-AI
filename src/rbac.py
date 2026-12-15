from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import Header, HTTPException

from src.database import get_connection


def init_audit_table(db_path=None) -> None:
    """Ensure the audit_logs table exists in SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT NOT NULL,
                details TEXT DEFAULT ''
            )
            """
        )
        conn.commit()


def require_engineer_role(
    x_role: str = Header(default="Operator"),
    x_actor: str = Header(default="anonymous"),
) -> Dict[str, str]:
    """Dependency enforcing Reliability Engineer or Admin privileges for governance changes."""
    normalized = x_role.strip()
    if normalized not in {"Reliability Engineer", "Admin"}:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{normalized}' is not authorized to modify thresholds or promote models.",
        )
    return {"role": normalized, "actor": x_actor.strip() or "anonymous"}


def record_audit_event(
    actor: str,
    role: str,
    action: str,
    target: str,
    details: str = "",
    db_path=None,
) -> Dict[str, Any]:
    """Insert an immutable governance audit log record into SQLite."""
    init_audit_table(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (timestamp, actor, role, action, target, details)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, actor, role, action, target, details),
        )
        conn.commit()
        row_id = cur.lastrowid

    return {
        "id": row_id,
        "timestamp": ts,
        "actor": actor,
        "role": role,
        "action": action,
        "target": target,
        "details": details,
    }


def list_audit_events(limit: int = 50, db_path=None) -> List[Dict[str, Any]]:
    """Retrieve recent audit trail entries ordered newest-first."""
    init_audit_table(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, actor, role, action, target, details
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": r[0],
            "timestamp": r[1],
            "actor": r[2],
            "role": r[3],
            "action": r[4],
            "target": r[5],
            "details": r[6],
        }
        for r in rows
    ]


def can_perform_action(role: str, action: str) -> bool:
    return bool(require_engineer_role(role, action))

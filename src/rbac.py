"""Lightweight Role-Based Access Control (RBAC) and SQLite audit logging."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import Header, HTTPException
from src.database import get_connection

VALID_ROLES = {"Operator", "Reliability Engineer", "Admin"}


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


def record_audit_event(
    actor: str,
    role: str,
    action: str,
    target: str,
    details: str = "",
    db_path=None,
) -> Dict[str, Any]:
    """Persist an auditable operator/engineer action into SQLite."""
    init_audit_table(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
                "INSERT INTO audit_logs (timestamp, actor, role, action, target, details) VALUES (?, ?, ?, ?, ?, ?)",
                (ts, actor or "system", role or "Reliability Engineer", action, target, details),
            )
            conn.commit()
            return {
                "id": cur.lastrowid,
                "timestamp": ts,
                "actor": actor or "system",
                "role": role or "Reliability Engineer",
                "action": action,
                "target": target,
                "details": details,
            }


def list_audit_events(limit: int = 100, db_path=None) -> List[Dict[str, Any]]:
    """Return recent RBAC audit trail records."""
    init_audit_table(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
                "SELECT id, timestamp, actor, role, action, target, details FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]


def require_engineer_role(
    x_role: Optional[str] = Header(default="Reliability Engineer"),
    x_actor: Optional[str] = Header(default="lead-engineer"),
) -> Dict[str, str]:
    """FastAPI dependency enforcing Reliability Engineer / Admin privileges for write/admin actions."""
    role = (x_role or "Reliability Engineer").strip()
    if role not in {"Reliability Engineer", "Admin"}:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{role}' is read-only/operator-scoped. Reliability Engineer or Admin role required.",
        )
    return {"actor": (x_actor or "lead-engineer").strip(), "role": role}

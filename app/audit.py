"""SQLite-backed enterprise audit trail and telemetry store."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_DB = Path(__file__).resolve().parent.parent / "data" / "enterprise_audit.db"


class AuditStore:
    """Thread-safe SQLite store for compliance audit logs and agent telemetry."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_AUDIT_DB
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    intent TEXT,
                    latency_ms REAL NOT NULL,
                    rag_backend TEXT,
                    tools_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_audit(
        self,
        actor_id: str,
        actor_role: str,
        action: str,
        target_id: str | None = None,
        status: str = "success",
        details: dict[str, Any] | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = json.dumps(details or {}, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (timestamp, actor_id, actor_role, action, target_id, status, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, actor_id, actor_role, action, target_id, status, payload),
            )
            conn.commit()

    def log_telemetry(
        self,
        endpoint: str,
        latency_ms: float,
        intent: str | None = None,
        rag_backend: str | None = None,
        tools_used: list[str] | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tools_payload = json.dumps(tools_used or [])
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_events (timestamp, endpoint, intent, latency_ms, rag_backend, tools_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, endpoint, intent, round(float(latency_ms), 2), rag_backend, tools_payload),
            )
            conn.commit()

    def get_recent_audits(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            result.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "actor_id": r["actor_id"],
                    "actor_role": r["actor_role"],
                    "action": r["action"],
                    "target_id": r["target_id"],
                    "status": r["status"],
                    "details": json.loads(r["details_json"]),
                }
            )
        return result

    def get_telemetry_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM telemetry_events
                """
            ).fetchone()
            last_row = conn.execute(
                "SELECT rag_backend FROM telemetry_events WHERE rag_backend IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            audit_count = conn.execute("SELECT COUNT(*) AS c FROM audit_logs").fetchone()["c"]
        return {
            "total_api_calls": int(row["total_calls"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 2),
            "last_rag_backend": last_row["rag_backend"] if last_row else None,
            "total_audit_events": int(audit_count),
        }


_default_audit_store: AuditStore | None = None


def get_audit_store() -> AuditStore:
    """Return the singleton AuditStore instance."""
    global _default_audit_store
    if _default_audit_store is None:
        _default_audit_store = AuditStore()
    return _default_audit_store

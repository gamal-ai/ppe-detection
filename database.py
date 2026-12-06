"""SQLite persistence for sessions, worker observations, and potential violations."""
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Callable, Iterable

from config import DATABASE_PATH

_DB_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str = DATABASE_PATH) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize(self) -> None:
        with _DB_LOCK, self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS monitoring_sessions (
                    session_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    workers_detected INTEGER NOT NULL DEFAULT 0,
                    violations_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    worker_id INTEGER,
                    worker_key TEXT,
                    violation_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL,
                    timestamp TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    session_id TEXT,
                    evidence_path TEXT,
                    FOREIGN KEY(session_id) REFERENCES monitoring_sessions(session_id)
                );
                CREATE TABLE IF NOT EXISTS worker_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    worker_key TEXT NOT NULL,
                    worker_id INTEGER,
                    status TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    UNIQUE(session_id, worker_key),
                    FOREIGN KEY(session_id) REFERENCES monitoring_sessions(session_id)
                );
                CREATE INDEX IF NOT EXISTS idx_violations_timestamp ON violations(timestamp);
                CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type);
                CREATE INDEX IF NOT EXISTS idx_observations_session ON worker_observations(session_id);
                """
            )
            # Migrate databases created by an earlier version of this project.
            violation_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(violations)")
            }
            if "worker_key" not in violation_columns:
                connection.execute("ALTER TABLE violations ADD COLUMN worker_key TEXT")

    def start_session(self, source_type: str, session_id: str | None = None) -> str:
        session_id = session_id or str(uuid.uuid4())
        with _DB_LOCK, self._connect() as connection:
            connection.execute(
                "INSERT INTO monitoring_sessions(session_id, source_type, started_at) VALUES (?, ?, ?)",
                (session_id, source_type, _now()),
            )
        return session_id

    def finish_session(
        self,
        session_id: str,
        frames_processed: int = 0,
        workers_detected: int = 0,
    ) -> None:
        with _DB_LOCK, self._connect() as connection:
            connection.execute(
                """UPDATE monitoring_sessions SET ended_at=?, frames_processed=?,
                   workers_detected=?, violations_count=(SELECT COUNT(*) FROM violations WHERE session_id=?)
                   WHERE session_id=?""",
                (_now(), int(frames_processed), int(workers_detected), session_id, session_id),
            )

    def save_observations(
        self,
        session_id: str,
        observations: Iterable[dict],
    ) -> None:
        values = [
            (
                session_id,
                str(item["worker_key"]),
                item.get("worker_id"),
                str(item["status"]),
                _now(),
            )
            for item in observations
        ]
        if not values:
            return
        with _DB_LOCK, self._connect() as connection:
            connection.executemany(
                """INSERT INTO worker_observations
                   (session_id, worker_key, worker_id, status, observed_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(session_id, worker_key) DO UPDATE SET
                     worker_id=excluded.worker_id, status=excluded.status,
                     observed_at=excluded.observed_at""",
                values,
            )

    def record_violation(
        self,
        worker_id: int | None,
        violation_type: str,
        confidence: float,
        source_type: str,
        session_id: str,
        worker_key: str | None = None,
        evidence_path_factory: Callable[[], str | None] | None = None,
        cooldown_seconds: int = 30,
    ) -> int | None:
        """Insert an event unless the same worker and violation were just recorded."""
        timestamp = _now()
        cutoff = (datetime.now().astimezone() - timedelta(seconds=cooldown_seconds)).isoformat(
            timespec="seconds"
        )
        with _DB_LOCK, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = connection.execute(
                """SELECT id FROM violations
                   WHERE session_id=? AND source_type=? AND violation_type=?
                     AND worker_id IS ? AND worker_key IS ? AND timestamp >= ?
                   ORDER BY id DESC LIMIT 1""",
                (session_id, source_type, violation_type, worker_id, worker_key, cutoff),
            ).fetchone()
            if duplicate:
                connection.rollback()
                return None
            evidence_path = evidence_path_factory() if evidence_path_factory else None
            cursor = connection.execute(
                """INSERT INTO violations
                   (worker_id, worker_key, violation_type, status, confidence, timestamp,
                    source_type, session_id, evidence_path)
                   VALUES (?, ?, ?, 'Potential Violation', ?, ?, ?, ?, ?)""",
                (
                    worker_id,
                    worker_key,
                    violation_type,
                    float(confidence),
                    timestamp,
                    source_type,
                    session_id,
                    evidence_path,
                ),
            )
            return int(cursor.lastrowid)

    def get_violations(self, limit: int | None = None) -> list[dict]:
        query = "SELECT * FROM violations ORDER BY timestamp DESC, id DESC"
        params = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (int(limit),)
        with _DB_LOCK, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_observations(self) -> list[dict]:
        with _DB_LOCK, self._connect() as connection:
            rows = connection.execute(
                """SELECT o.*, s.source_type, s.started_at
                   FROM worker_observations o
                   JOIN monitoring_sessions s USING(session_id)
                   ORDER BY o.observed_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def get_sessions(self) -> list[dict]:
        with _DB_LOCK, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM monitoring_sessions ORDER BY started_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> dict:
        with _DB_LOCK, self._connect() as connection:
            violations = connection.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
            sessions = connection.execute("SELECT COUNT(*) FROM monitoring_sessions").fetchone()[0]
            workers = connection.execute("SELECT COUNT(*) FROM worker_observations").fetchone()[0]
            compliant = connection.execute(
                "SELECT COUNT(*) FROM worker_observations WHERE status='Compliant'"
            ).fetchone()[0]
            assessable = connection.execute(
                "SELECT COUNT(*) FROM worker_observations WHERE status <> 'Uncertain'"
            ).fetchone()[0]
        return {
            "total_violations": int(violations),
            "total_sessions": int(sessions),
            "total_workers": int(workers),
            "compliance_rate": (100.0 * compliant / assessable) if assessable else None,
        }

    def clear_history(self) -> None:
        """Clear monitoring records; output evidence files are kept."""
        with _DB_LOCK, self._connect() as connection:
            connection.execute("DELETE FROM violations")
            connection.execute("DELETE FROM worker_observations")
            connection.execute("DELETE FROM monitoring_sessions")


def get_database() -> Database:
    return Database()

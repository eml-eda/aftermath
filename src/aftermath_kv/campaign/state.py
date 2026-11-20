"""Durable SQLite state for long-running autonomous campaigns."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TERMINAL_TASK_STATES = {
    "succeeded",
    "failed_recoverable",
    "failed_fatal",
    "skipped_gate",
    "skipped_budget",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class CampaignState:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only
        if read_only:
            uri = f"file:{path.resolve()}?mode=ro"
            self.connection = sqlite3.connect(uri, uri=True)
            self.connection.row_factory = sqlite3.Row
            self.connection.execute("PRAGMA query_only=ON")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        # WAL shared-memory locking is unreliable on common HPC network filesystems.
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL,
                name TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                started_at TEXT,
                finished_at TEXT,
                elapsed_seconds REAL,
                return_code INTEGER,
                message TEXT
            );
            CREATE INDEX IF NOT EXISTS tasks_stage_status ON tasks(stage, status);
            CREATE TABLE IF NOT EXISTS decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                stage TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def set_metadata(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, sort_keys=True)
        self.connection.execute(
            "INSERT INTO metadata(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, encoded),
        )
        self.connection.commit()

    def get_metadata(self, key: str, default: Any = None) -> Any:
        row = self.connection.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def source_identity(self) -> str | None:
        identity = self.get_metadata("source_sha256")
        if identity is None and self.get_metadata("git_commit") is not None:
            raise ValueError("Legacy campaign provenance: resume with the original checkout, or use a fresh release output root")
        return identity

    def register_task(self, task: Any) -> None:
        payload = task.to_dict() if hasattr(task, "to_dict") else asdict(task)
        self.connection.execute(
            "INSERT OR IGNORE INTO tasks(task_id, stage, name, spec_json, status) "
            "VALUES(?, ?, ?, ?, 'pending')",
            (task.task_id, task.stage, task.name, json.dumps(payload, sort_keys=True)),
        )
        self.connection.commit()

    def recover_running(self) -> int:
        cursor = self.connection.execute(
            "UPDATE tasks SET status='pending', message='recovered after interruption' "
            "WHERE status='running'"
        )
        self.connection.commit()
        return int(cursor.rowcount)

    def status(self, task_id: str) -> str | None:
        row = self.connection.execute(
            "SELECT status FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        return None if row is None else str(row["status"])

    def task(self, task_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return None if row is None else dict(row)

    def tasks(self, *, stage: str | None = None) -> list[dict[str, Any]]:
        if stage is None:
            rows = self.connection.execute("SELECT * FROM tasks ORDER BY rowid").fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM tasks WHERE stage=? ORDER BY rowid", (stage,)
            ).fetchall()
        return [dict(row) for row in rows]

    def claim(self, task_id: str) -> int:
        row = self.connection.execute(
            "SELECT attempts FROM tasks WHERE task_id=?", (task_id,)
        ).fetchone()
        attempts = 1 if row is None else int(row["attempts"]) + 1
        self.connection.execute(
            "UPDATE tasks SET status='running', attempts=?, started_at=?, finished_at=NULL, "
            "return_code=NULL, message=NULL WHERE task_id=?",
            (attempts, utc_now(), task_id),
        )
        self.connection.commit()
        return attempts

    def finish(
        self,
        task_id: str,
        status: str,
        *,
        elapsed_seconds: float = 0.0,
        return_code: int | None = None,
        message: str | None = None,
    ) -> None:
        if status not in TERMINAL_TASK_STATES:
            raise ValueError(f"Invalid terminal task state {status!r}")
        self.connection.execute(
            "UPDATE tasks SET status=?, finished_at=?, elapsed_seconds=?, return_code=?, "
            "message=? WHERE task_id=?",
            (status, utc_now(), elapsed_seconds, return_code, message, task_id),
        )
        self.connection.commit()

    def record_decision(self, stage: str, rule_version: str, payload: Any) -> None:
        self.connection.execute(
            "INSERT INTO decisions(created_at, stage, rule_version, payload_json) "
            "VALUES(?, ?, ?, ?)",
            (utc_now(), stage, rule_version, json.dumps(payload, sort_keys=True)),
        )
        self.connection.commit()

    def decisions(self) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.connection.execute(
                "SELECT * FROM decisions ORDER BY decision_id"
            ).fetchall()
        ]

    def summary(self) -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT status, COUNT(*) AS count FROM tasks GROUP BY status"
        ).fetchall()
        return {str(row["status"]): int(row["count"]) for row in rows}


@contextmanager
def open_campaign_state(path: Path) -> Iterator[CampaignState]:
    state = CampaignState(path)
    try:
        yield state
    finally:
        state.close()

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class InvestigationQueue:
    """Fila persistente em SQLite com suporte a retomada (resume) e metricas operacionais."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.output_dir / "investigation_queue.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hypothesis_id TEXT NOT NULL UNIQUE,
                    data_path TEXT NOT NULL,
                    replication_data_path TEXT,
                    seed INTEGER NOT NULL DEFAULT 42,
                    status TEXT NOT NULL DEFAULT 'pending',
                    current_stage TEXT NOT NULL DEFAULT 'preregistered',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    evidence TEXT,
                    adversarial_confirmed INTEGER,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    preregistration_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def enqueue(
        self,
        preregistration: dict[str, Any],
        data_path: str | Path,
        *,
        replication_data_path: str | Path | None = None,
        seed: int = 42,
        max_attempts: int = 3,
    ) -> dict[str, Any]:
        hid = str(preregistration["hypothesis_id"])
        now = self._now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM jobs WHERE hypothesis_id = ?", (hid,)
            ).fetchone()
            if existing is not None:
                return dict(existing)

            conn.execute(
                """
                INSERT INTO jobs (
                    hypothesis_id, data_path, replication_data_path, seed,
                    status, current_stage, attempts, max_attempts,
                    preregistration_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', 'preregistered', 0, ?, ?, ?, ?)
                """,
                (
                    hid,
                    str(data_path),
                    str(replication_data_path) if replication_data_path is not None else None,
                    int(seed),
                    int(max_attempts),
                    json.dumps(preregistration, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM jobs WHERE hypothesis_id = ?", (hid,)).fetchone()
            return dict(row)

    def next_resumable(self, *, include_budget_paused: bool = False) -> dict[str, Any] | None:
        statuses = ("pending", "running", "budget_paused") if include_budget_paused else ("pending", "running")
        placeholders = ",".join("?" for _ in statuses)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM jobs WHERE status IN ({placeholders}) ORDER BY job_id ASC LIMIT 1",
                statuses,
            ).fetchone()
            return dict(row) if row is not None else None

    def update_stage(self, hypothesis_id: str, *, status: str, stage: str, increment_attempts: bool = False) -> None:
        now = self._now()
        with self._connect() as conn:
            if increment_attempts:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, attempts = attempts + 1, updated_at = ?
                    WHERE hypothesis_id = ?
                    """,
                    (status, stage, now, hypothesis_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, current_stage = ?, updated_at = ?
                    WHERE hypothesis_id = ?
                    """,
                    (status, stage, now, hypothesis_id),
                )
            conn.commit()

    def mark_completed(
        self,
        hypothesis_id: str,
        *,
        evidence: str,
        adversarial_confirmed: bool,
        cost_usd: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'completed',
                    current_stage = 'completed',
                    evidence = ?,
                    adversarial_confirmed = ?,
                    cost_usd = ?,
                    error_message = NULL,
                    updated_at = ?
                WHERE hypothesis_id = ?
                """,
                (evidence, int(bool(adversarial_confirmed)), float(cost_usd), self._now(), hypothesis_id),
            )
            conn.commit()

    def mark_budget_paused(self, hypothesis_id: str, reason: str, *, cost_usd: float = 0.0) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'budget_paused',
                    cost_usd = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE hypothesis_id = ?
                """,
                (float(cost_usd), reason, self._now(), hypothesis_id),
            )
            conn.commit()

    def mark_failed(self, hypothesis_id: str, reason: str, *, cost_usd: float = 0.0) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    cost_usd = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE hypothesis_id = ?
                """,
                (float(cost_usd), reason, self._now(), hypothesis_id),
            )
            conn.commit()

    def requeue_paused(self) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = 'pending', updated_at = ? WHERE status = 'budget_paused'",
                (self._now(),),
            )
            conn.commit()
            return int(cur.rowcount)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY job_id ASC").fetchall()
            return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        jobs = self.list_jobs()
        counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0, "budget_paused": 0}
        for job in jobs:
            st = job["status"]
            counts[st] = counts.get(st, 0) + 1

        completed = [j for j in jobs if j["status"] == "completed"]
        confirmed_count = sum(1 for j in completed if j["adversarial_confirmed"])
        approval_rate = round(confirmed_count / len(completed), 4) if completed else 0.0
        total_cost = round(sum(float(j["cost_usd"] or 0.0) for j in jobs), 6)
        avg_cost = round(total_cost / len(completed), 6) if completed else 0.0

        return {
            "total_jobs": len(jobs),
            "counts": counts,
            "completed": len(completed),
            "adversarial_confirmed_count": confirmed_count,
            "adversarial_approval_rate": approval_rate,
            "total_cost_usd": total_cost,
            "avg_cost_per_completed_usd": avg_cost,
        }

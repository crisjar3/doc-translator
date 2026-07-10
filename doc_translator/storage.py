from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import ProgressSnapshot, QaFinding, Segment, TranslationJob, TranslationResult


FINAL_JOB_STATUSES = {"exported", "needs_review", "failed_final", "archived"}
ACTIVE_JOB_STATUSES = {"queued", "translating", "composing", "qa"}


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  input_path TEXT NOT NULL,
  output_dir TEXT NOT NULL,
  output_path TEXT,
  provider_mode TEXT NOT NULL,
  provider_model TEXT DEFAULT '',
  target_language TEXT NOT NULL,
  status TEXT NOT NULL,
  workspace_dir TEXT,
  input_fingerprint TEXT DEFAULT '',
  config_fingerprint TEXT DEFAULT '',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS segments (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  text TEXT NOT NULL,
  location TEXT NOT NULL,
  page INTEGER,
  bbox TEXT,
  segment_order INTEGER NOT NULL,
  kind TEXT NOT NULL,
  context TEXT NOT NULL,
  source_hash TEXT NOT NULL,
  status TEXT DEFAULT 'pending',
  translated_text TEXT,
  UNIQUE(job_id, id)
);
CREATE TABLE IF NOT EXISTS translation_cache (
  source_hash TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  glossary_version TEXT NOT NULL,
  translated_text TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY(source_hash, provider, model, prompt_version, glossary_version)
);
CREATE TABLE IF NOT EXISTS qa_findings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  severity TEXT NOT NULL,
  kind TEXT NOT NULL,
  page INTEGER,
  bbox TEXT,
  message TEXT NOT NULL,
  action TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_runs (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  pid INTEGER,
  status TEXT NOT NULL,
  started_at TEXT DEFAULT CURRENT_TIMESTAMP,
  heartbeat_at TEXT DEFAULT CURRENT_TIMESTAMP,
  finished_at TEXT
);
CREATE TABLE IF NOT EXISTS job_progress (
  job_id TEXT PRIMARY KEY,
  phase TEXT NOT NULL,
  current_step TEXT NOT NULL,
  percent_global REAL NOT NULL,
  percent_phase REAL NOT NULL,
  segments_done INTEGER NOT NULL,
  segments_total INTEGER NOT NULL,
  segments_pending INTEGER NOT NULL,
  segments_failed INTEGER NOT NULL,
  batches_done INTEGER NOT NULL,
  batches_total INTEGER NOT NULL,
  batches_pending INTEGER NOT NULL,
  batches_failed INTEGER NOT NULL,
  batch_current INTEGER NOT NULL,
  cache_hits INTEGER NOT NULL,
  api_calls INTEGER NOT NULL,
  retry_count INTEGER NOT NULL,
  elapsed_seconds REAL NOT NULL,
  eta_seconds REAL,
  last_error TEXT NOT NULL,
  last_retry_reason TEXT NOT NULL,
  next_retry_at TEXT NOT NULL,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  run_id TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  phase TEXT NOT NULL,
  level TEXT NOT NULL,
  event_type TEXT NOT NULL,
  message TEXT NOT NULL,
  data_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  batch_order INTEGER NOT NULL,
  segment_ids TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  glossary_version TEXT NOT NULL,
  char_count INTEGER NOT NULL,
  segment_count INTEGER NOT NULL,
  status TEXT NOT NULL,
  retries INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT '',
  next_retry_at TEXT NOT NULL DEFAULT '',
  started_at TEXT,
  finished_at TEXT,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS provider_attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  attempt INTEGER NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  status TEXT NOT NULL,
  error TEXT NOT NULL,
  retryable INTEGER NOT NULL,
  duration_ms INTEGER NOT NULL,
  wait_seconds REAL NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class Storage:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.execute("PRAGMA wal_autocheckpoint=1000")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _migrate(self) -> None:
        self._ensure_column("jobs", "provider_model", "TEXT DEFAULT ''")
        self._ensure_column("jobs", "input_fingerprint", "TEXT DEFAULT ''")
        self._ensure_column("jobs", "config_fingerprint", "TEXT DEFAULT ''")
        self.conn.execute("PRAGMA user_version=2")

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def upsert_job(self, job: TranslationJob) -> None:
        self.conn.execute(
            """
            INSERT INTO jobs (
              id, input_path, output_dir, output_path, provider_mode, provider_model,
              target_language, status, workspace_dir, input_fingerprint, config_fingerprint
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              output_path=excluded.output_path,
              provider_model=excluded.provider_model,
              status=excluded.status,
              workspace_dir=excluded.workspace_dir,
              input_fingerprint=excluded.input_fingerprint,
              config_fingerprint=excluded.config_fingerprint,
              updated_at=CURRENT_TIMESTAMP
            """,
            (
                job.id,
                str(job.input_path),
                str(job.output_dir),
                str(job.output_path) if job.output_path else None,
                job.provider_mode,
                job.provider_model,
                job.target_language,
                job.status,
                str(job.workspace_dir) if job.workspace_dir else None,
                job.input_fingerprint,
                job.config_fingerprint,
            ),
        )
        self.conn.commit()

    def load_job(self, job_id: str) -> TranslationJob | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            return None
        return TranslationJob(
            input_path=Path(row["input_path"]),
            output_dir=Path(row["output_dir"]),
            provider_mode=row["provider_mode"],
            provider_model=row["provider_model"] or "",
            target_language=row["target_language"],
            id=row["id"],
            status=row["status"],
            output_path=Path(row["output_path"]) if row["output_path"] else None,
            workspace_dir=Path(row["workspace_dir"]) if row["workspace_dir"] else None,
            input_fingerprint=row["input_fingerprint"] or "",
            config_fingerprint=row["config_fingerprint"] or "",
        )

    def update_job_status(self, job_id: str, status: str, output_path: Path | None = None) -> None:
        self.conn.execute(
            """
            UPDATE jobs
            SET status=?, output_path=COALESCE(?, output_path), updated_at=CURRENT_TIMESTAMP
            WHERE id=?
            """,
            (status, str(output_path) if output_path else None, job_id),
        )
        self.conn.commit()

    def find_resumable_jobs(
        self,
        input_fingerprint: str,
        provider_mode: str,
        config_fingerprint: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT j.*, p.percent_global, p.current_step, p.segments_done, p.segments_total,
                   p.batches_done, p.batches_total, p.last_error, p.updated_at AS progress_updated_at
            FROM jobs j
            LEFT JOIN job_progress p ON p.job_id = j.id
            WHERE j.input_fingerprint=?
              AND j.provider_mode=?
              AND j.config_fingerprint=?
              AND j.status NOT IN ('exported', 'needs_review', 'failed_final', 'archived')
            ORDER BY j.updated_at DESC
            LIMIT ?
            """,
            (input_fingerprint, provider_mode, config_fingerprint, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def latest_job_id(self) -> str | None:
        row = self.conn.execute("SELECT id FROM jobs ORDER BY created_at DESC, updated_at DESC LIMIT 1").fetchone()
        return row["id"] if row else None

    def save_segments(self, segments: list[Segment]) -> None:
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO segments (
              id, job_id, text, location, page, bbox, segment_order, kind,
              context, source_hash, status, translated_text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(
              (SELECT status FROM segments WHERE id=?), 'pending'
            ), (SELECT translated_text FROM segments WHERE id=?))
            """,
            [
                (
                    s.id,
                    s.job_id,
                    s.text,
                    s.location,
                    s.page,
                    json.dumps(s.bbox) if s.bbox else None,
                    s.order,
                    s.kind,
                    s.context,
                    s.source_hash,
                    s.id,
                    s.id,
                )
                for s in segments
            ],
        )
        self.conn.commit()

    def load_segments(self, job_id: str) -> list[Segment]:
        rows = self.conn.execute(
            "SELECT * FROM segments WHERE job_id=? ORDER BY segment_order", (job_id,)
        ).fetchall()
        return [self._row_to_segment(row) for row in rows]

    def untranslated_segments(self, job_id: str) -> list[Segment]:
        rows = self.conn.execute(
            """
            SELECT * FROM segments
            WHERE job_id=? AND (translated_text IS NULL OR status != 'translated')
            ORDER BY segment_order
            """,
            (job_id,),
        ).fetchall()
        return [self._row_to_segment(row) for row in rows]

    def _row_to_segment(self, row: sqlite3.Row) -> Segment:
        return Segment(
            id=row["id"],
            job_id=row["job_id"],
            text=row["text"],
            location=row["location"],
            page=row["page"],
            bbox=tuple(json.loads(row["bbox"])) if row["bbox"] else None,
            order=row["segment_order"],
            kind=row["kind"],
            context=row["context"],
            source_hash=row["source_hash"],
        )

    def set_translation(self, result: TranslationResult) -> None:
        self.conn.execute(
            """
            UPDATE segments
            SET translated_text=?, status='translated'
            WHERE id=?
            """,
            (result.translated_text, result.segment_id),
        )
        self.conn.commit()

    def translations_for_job(self, job_id: str) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT id, translated_text FROM segments WHERE job_id=? AND translated_text IS NOT NULL",
            (job_id,),
        ).fetchall()
        return {row["id"]: row["translated_text"] for row in rows}

    def segment_status_counts(self, job_id: str) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, COUNT(*) AS c FROM segments WHERE job_id=? GROUP BY status", (job_id,)
        ).fetchall()
        return {row["status"]: row["c"] for row in rows}

    def get_cache(
        self,
        source_hash: str,
        provider: str,
        model: str,
        prompt_version: str = "v1",
        glossary_version: str = "default",
    ) -> str | None:
        row = self.conn.execute(
            """
            SELECT translated_text FROM translation_cache
            WHERE source_hash=? AND provider=? AND model=? AND prompt_version=? AND glossary_version=?
            """,
            (source_hash, provider, model, prompt_version, glossary_version),
        ).fetchone()
        return row["translated_text"] if row else None

    def put_cache(
        self,
        source_hash: str,
        provider: str,
        model: str,
        translated_text: str,
        prompt_version: str = "v1",
        glossary_version: str = "default",
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO translation_cache (
              source_hash, provider, model, prompt_version, glossary_version, translated_text
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (source_hash, provider, model, prompt_version, glossary_version, translated_text),
        )
        self.conn.commit()

    def add_finding(self, job_id: str, finding: QaFinding) -> None:
        self.conn.execute(
            """
            INSERT INTO qa_findings (job_id, severity, kind, page, bbox, message, action)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                finding.severity,
                finding.kind,
                finding.page,
                json.dumps(finding.bbox) if finding.bbox else None,
                finding.message,
                finding.action,
            ),
        )
        self.conn.commit()

    def load_findings(self, job_id: str) -> list[QaFinding]:
        rows = self.conn.execute(
            "SELECT * FROM qa_findings WHERE job_id=? ORDER BY id", (job_id,)
        ).fetchall()
        return [
            QaFinding(
                severity=row["severity"],
                kind=row["kind"],
                page=row["page"],
                bbox=tuple(json.loads(row["bbox"])) if row["bbox"] else None,
                message=row["message"],
                action=row["action"],
            )
            for row in rows
        ]

    def start_run(self, job_id: str) -> str:
        run_id = uuid.uuid4().hex
        self.conn.execute(
            """
            INSERT INTO job_runs (id, job_id, pid, status)
            VALUES (?, ?, ?, 'running')
            """,
            (run_id, job_id, os.getpid()),
        )
        self.conn.commit()
        return run_id

    def heartbeat_run(self, run_id: str) -> None:
        self.conn.execute(
            "UPDATE job_runs SET heartbeat_at=CURRENT_TIMESTAMP WHERE id=? AND status='running'",
            (run_id,),
        )
        self.conn.commit()

    def finish_run(self, run_id: str, status: str) -> None:
        self.conn.execute(
            """
            UPDATE job_runs
            SET status=?, finished_at=CURRENT_TIMESTAMP, heartbeat_at=CURRENT_TIMESTAMP
            WHERE id=?
            """,
            (status, run_id),
        )
        self.conn.commit()

    def mark_stale_jobs(self, max_age_seconds: int = 120) -> list[str]:
        threshold = datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)
        rows = self.conn.execute(
            """
            SELECT j.id, MAX(r.heartbeat_at) AS heartbeat_at
            FROM jobs j
            LEFT JOIN job_runs r ON r.job_id = j.id
            WHERE j.status IN ('queued', 'translating', 'composing', 'qa')
            GROUP BY j.id
            """
        ).fetchall()
        stale: list[str] = []
        for row in rows:
            heartbeat = _parse_timestamp(row["heartbeat_at"])
            if heartbeat is None or heartbeat < threshold:
                stale.append(row["id"])
        for job_id in stale:
            self.update_job_status(job_id, "stale")
            self.record_event(job_id, "stale", "warning", "job_stale", "Job appears interrupted or stale.")
        return stale

    def upsert_progress(self, snapshot: ProgressSnapshot) -> None:
        self.conn.execute(
            """
            INSERT INTO job_progress (
              job_id, phase, current_step, percent_global, percent_phase,
              segments_done, segments_total, segments_pending, segments_failed,
              batches_done, batches_total, batches_pending, batches_failed, batch_current,
              cache_hits, api_calls, retry_count, elapsed_seconds, eta_seconds,
              last_error, last_retry_reason, next_retry_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
              phase=excluded.phase,
              current_step=excluded.current_step,
              percent_global=excluded.percent_global,
              percent_phase=excluded.percent_phase,
              segments_done=excluded.segments_done,
              segments_total=excluded.segments_total,
              segments_pending=excluded.segments_pending,
              segments_failed=excluded.segments_failed,
              batches_done=excluded.batches_done,
              batches_total=excluded.batches_total,
              batches_pending=excluded.batches_pending,
              batches_failed=excluded.batches_failed,
              batch_current=excluded.batch_current,
              cache_hits=excluded.cache_hits,
              api_calls=excluded.api_calls,
              retry_count=excluded.retry_count,
              elapsed_seconds=excluded.elapsed_seconds,
              eta_seconds=excluded.eta_seconds,
              last_error=excluded.last_error,
              last_retry_reason=excluded.last_retry_reason,
              next_retry_at=excluded.next_retry_at,
              updated_at=CURRENT_TIMESTAMP
            """,
            (
                snapshot.job_id,
                snapshot.phase,
                snapshot.current_step,
                snapshot.percent_global,
                snapshot.percent_phase,
                snapshot.segments_done,
                snapshot.segments_total,
                snapshot.segments_pending,
                snapshot.segments_failed,
                snapshot.batches_done,
                snapshot.batches_total,
                snapshot.batches_pending,
                snapshot.batches_failed,
                snapshot.batch_current,
                snapshot.cache_hits,
                snapshot.api_calls,
                snapshot.retry_count,
                snapshot.elapsed_seconds,
                snapshot.eta_seconds,
                snapshot.last_error,
                snapshot.last_retry_reason,
                snapshot.next_retry_at,
            ),
        )
        self.conn.commit()

    def touch_progress(self, job_id: str) -> None:
        self.conn.execute("UPDATE job_progress SET updated_at=CURRENT_TIMESTAMP WHERE job_id=?", (job_id,))
        self.conn.commit()

    def load_progress(self, job_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM job_progress WHERE job_id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def record_event(
        self,
        job_id: str,
        phase: str,
        level: str,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> int:
        data_json = json.dumps(data or {}, ensure_ascii=False)
        cursor = self.conn.execute(
            """
            INSERT INTO job_events (job_id, run_id, phase, level, event_type, message, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (job_id, run_id, phase, level, event_type, message, data_json),
        )
        event_id = int(cursor.lastrowid)
        self.conn.commit()
        self._append_event_jsonl(job_id, event_id, phase, level, event_type, message, data or {}, run_id)
        return event_id

    def load_events(self, job_id: str, after_id: int | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if after_id is None:
            rows = self.conn.execute(
                """
                SELECT * FROM job_events
                WHERE job_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
            return [self._event_row_to_dict(row) for row in reversed(rows)]
        rows = self.conn.execute(
            """
            SELECT * FROM job_events
            WHERE job_id=? AND id>?
            ORDER BY id ASC
            LIMIT ?
            """,
            (job_id, after_id, limit),
        ).fetchall()
        return [self._event_row_to_dict(row) for row in rows]

    def _event_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        event = dict(row)
        try:
            event["data"] = json.loads(event.pop("data_json") or "{}")
        except json.JSONDecodeError:
            event["data"] = {}
        return event

    def _append_event_jsonl(
        self,
        job_id: str,
        event_id: int,
        phase: str,
        level: str,
        event_type: str,
        message: str,
        data: dict[str, Any],
        run_id: str | None,
    ) -> None:
        row = self.conn.execute("SELECT workspace_dir FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not row or not row["workspace_dir"]:
            return
        path = Path(row["workspace_dir"]) / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id": event_id,
            "job_id": job_id,
            "run_id": run_id,
            "created_at": utc_now(),
            "phase": phase,
            "level": level,
            "event_type": event_type,
            "message": message,
            "data": data,
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def upsert_batches(self, rows: list[dict[str, Any]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO batches (
              id, job_id, batch_order, segment_ids, provider, model,
              prompt_version, glossary_version, char_count, segment_count, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              segment_ids=excluded.segment_ids,
              provider=excluded.provider,
              model=excluded.model,
              prompt_version=excluded.prompt_version,
              glossary_version=excluded.glossary_version,
              char_count=excluded.char_count,
              segment_count=excluded.segment_count,
              updated_at=CURRENT_TIMESTAMP
            """,
            [
                (
                    row["id"],
                    row["job_id"],
                    row["batch_order"],
                    json.dumps(row["segment_ids"], ensure_ascii=False),
                    row["provider"],
                    row["model"],
                    row["prompt_version"],
                    row["glossary_version"],
                    row["char_count"],
                    row["segment_count"],
                    row.get("status", "queued"),
                )
                for row in rows
            ],
        )
        self.conn.commit()

    def update_batch_status(
        self,
        batch_id: str,
        status: str,
        retries: int | None = None,
        last_error: str | None = None,
        next_retry_at: str | None = None,
    ) -> None:
        now_expr = "CURRENT_TIMESTAMP"
        self.conn.execute(
            f"""
            UPDATE batches
            SET status=?,
                retries=COALESCE(?, retries),
                last_error=COALESCE(?, last_error),
                next_retry_at=COALESCE(?, next_retry_at),
                started_at=CASE WHEN ?='running' AND started_at IS NULL THEN {now_expr} ELSE started_at END,
                finished_at=CASE WHEN ? IN ('translated', 'failed_retryable', 'failed_final') THEN {now_expr} ELSE finished_at END,
                updated_at=CURRENT_TIMESTAMP
            WHERE id=?
            """,
            (status, retries, last_error, next_retry_at, status, status, batch_id),
        )
        self.conn.commit()

    def mark_running_batches_retryable(self, job_id: str, message: str) -> None:
        self.conn.execute(
            """
            UPDATE batches
            SET status='failed_retryable', last_error=?, updated_at=CURRENT_TIMESTAMP
            WHERE job_id=? AND status IN ('running', 'retry_wait')
            """,
            (message, job_id),
        )
        self.conn.commit()

    def record_provider_attempt(
        self,
        job_id: str,
        batch_id: str,
        attempt: int,
        provider: str,
        model: str,
        status: str,
        error: str = "",
        retryable: bool = False,
        duration_ms: int = 0,
        wait_seconds: float = 0.0,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO provider_attempts (
              job_id, batch_id, attempt, provider, model, status, error,
              retryable, duration_ms, wait_seconds
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                batch_id,
                attempt,
                provider,
                model,
                status,
                error,
                1 if retryable else 0,
                duration_ms,
                wait_seconds,
            ),
        )
        self.conn.commit()

    def provider_attempt_stats(self, job_id: str) -> dict[str, int]:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS api_calls,
                   SUM(CASE WHEN status='failed' AND retryable=1 THEN 1 ELSE 0 END) AS retry_count
            FROM provider_attempts
            WHERE job_id=?
            """,
            (job_id,),
        ).fetchone()
        return {
            "api_calls": int(row["api_calls"] or 0),
            "retry_count": int(row["retry_count"] or 0),
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)

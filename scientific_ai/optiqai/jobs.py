"""Durable local workflow jobs shared by cooperating worker processes."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from .core import trace
from .specification import pin_spec, run_spec


def _now():
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    """A SQLite queue with atomic claims and fenced completion."""

    def __init__(self, path):
        self.path = str(Path(path))
        if self.path == ":memory:":
            raise ValueError("Jobs require a persistent database file")
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL").fetchone()
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS workflow_jobs (
                    id TEXT PRIMARY KEY,
                    request_key TEXT UNIQUE,
                    request_sha256 TEXT NOT NULL,
                    spec TEXT NOT NULL,
                    spec_sha256 TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed')),
                    created TEXT NOT NULL,
                    updated TEXT NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    claim TEXT,
                    result TEXT,
                    result_sha256 TEXT,
                    error TEXT
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(workflow_jobs)")}
            if "request_sha256" not in columns:
                db.execute("ALTER TABLE workflow_jobs ADD COLUMN request_sha256 TEXT")
            db.execute("""
                CREATE INDEX IF NOT EXISTS workflow_jobs_queue
                ON workflow_jobs(state, created, id)
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def submit(self, spec, registry, *, request_key=None):
        if request_key is not None and (
            not isinstance(request_key, str) or not 1 <= len(request_key) <= 128
        ):
            raise ValueError("Expected a request key of 1–128 characters")
        request = trace(spec)
        now = _now()
        job_id = str(uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = None
            if request_key is not None:
                existing = db.execute(
                    "SELECT id, request_sha256, spec_sha256 FROM workflow_jobs WHERE request_key = ?",
                    (request_key,),
                ).fetchone()
            if existing is not None:
                if existing["request_sha256"] is None:
                    pinned = trace(pin_spec(request["payload"], registry))
                    if existing["spec_sha256"] != pinned["sha256"]:
                        raise ValueError("Request key already used for a different workflow")
                    db.execute("UPDATE workflow_jobs SET request_sha256 = ? WHERE id = ?",
                               (request["sha256"], existing["id"]))
                elif existing["request_sha256"] != request["sha256"]:
                    raise ValueError("Request key already used for a different workflow")
                job_id = existing["id"]
            else:
                snapshot = trace(pin_spec(request["payload"], registry))
                db.execute("""
                    INSERT INTO workflow_jobs (
                        id, request_key, request_sha256, spec, spec_sha256, state, created, updated
                    ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
                """, (job_id, request_key, request["sha256"], json.dumps(snapshot["payload"]),
                      snapshot["sha256"], now, now))
        return self.get(job_id)

    def get(self, job_id):
        with self._connect() as db:
            row = db.execute("""
                SELECT id, state, created, updated, attempt, spec_sha256, result, result_sha256, error
                FROM workflow_jobs WHERE id = ?
            """, (job_id,)).fetchone()
        if row is None:
            return None
        record = dict(row)
        if record["result"] is not None:
            record["result"] = json.loads(record["result"])
            if trace(record["result"])["sha256"] != record["result_sha256"]:
                raise ValueError("Job result integrity mismatch")
        return record

    def claim(self):
        token = str(uuid4())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT id, spec, spec_sha256 FROM workflow_jobs WHERE state = 'queued'
                ORDER BY created, id LIMIT 1
            """).fetchone()
            if row is None:
                return None
            db.execute("""
                UPDATE workflow_jobs SET state = 'running', claim = ?, updated = ?, attempt = attempt + 1
                WHERE id = ?
            """, (token, _now(), row["id"]))
        return dict(row), token

    def finish(self, job_id, token, *, result=None, error=None):
        snapshot = trace(result) if error is None else None
        with self._connect() as db:
            changed = db.execute("""
                UPDATE workflow_jobs SET state = ?, result = ?, result_sha256 = ?, error = ?,
                    claim = NULL, updated = ?
                WHERE id = ? AND state = 'running' AND claim = ?
            """, (
                "succeeded" if snapshot else "failed",
                json.dumps(snapshot["payload"]) if snapshot else None,
                snapshot["sha256"] if snapshot else None,
                error, _now(), job_id, token,
            )).rowcount
        return bool(changed)

    def abandon(self, job_id):
        """Mark work failed after the operator has confirmed its worker stopped."""
        with self._connect() as db:
            changed = db.execute("""
                UPDATE workflow_jobs SET state = 'failed', claim = NULL, updated = ?,
                    error = 'Worker stopped before recording a result'
                WHERE id = ? AND state = 'running'
            """, (_now(), job_id)).rowcount
        return bool(changed)

    def retry(self, job_id):
        with self._connect() as db:
            changed = db.execute("""
                UPDATE workflow_jobs SET state = 'queued', updated = ?, error = NULL
                WHERE id = ? AND state = 'failed'
            """, (_now(), job_id)).rowcount
        return bool(changed)


def work_once(store, registry):
    claimed = store.claim()
    if claimed is None:
        return None
    job, token = claimed
    job_id = job["id"]
    try:
        spec = json.loads(job["spec"])
        if trace(spec)["sha256"] != job["spec_sha256"]:
            raise ValueError("Job specification integrity mismatch")
        result = run_spec(spec, registry)
    except Exception as error:
        store.finish(job_id, token, error=f"{type(error).__name__}: {error}"[:1000])
    else:
        store.finish(job_id, token, result=result)
    return store.get(job_id)

"""Persistent jobs shared by the HTTP service and the single ARM worker."""

from contextlib import contextmanager, closing
import re
import secrets
import sqlite3
import time
from pathlib import Path

ROOT = Path("/var/lib/steward-ci")
REPO = "hengliao1972/steward"
SHA = re.compile("[0-9a-f]{40}")
JOB = re.compile("[0-9a-f]{64}")
MAX_AGE = 8400


class Busy(Exception):
    """No queue slots remain."""


@contextmanager
def transaction():
    """Serialize admission and claiming, keeping network and test work outside the lock."""
    with closing(sqlite3.connect(ROOT / "jobs.sqlite3", timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def init():
    with transaction() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, source TEXT UNIQUE, pr INTEGER, sha TEXT,
            state TEXT, summary TEXT, created INTEGER)""")
        db.execute("""CREATE TABLE IF NOT EXISTS reports (
            sha TEXT PRIMARY KEY, job TEXT REFERENCES jobs(id) ON DELETE CASCADE,
            sent TEXT, attempts INTEGER DEFAULT 0, next_at INTEGER DEFAULT 0)""")


def get(job_id):
    with transaction() as db:
        row = db.execute("SELECT id, sha, state, summary FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None


def submit(source, pr, sha, *, report=False):
    """Admit a delivery once. For each SHA only its latest job may publish a verdict."""
    with transaction() as db:
        now = int(time.time())
        db.execute("DELETE FROM jobs WHERE created < ? AND state NOT IN ('queued','running')",
                   (now - 7 * 86400,))
        old = db.execute("SELECT * FROM jobs WHERE source=?", (source,)).fetchone()
        if old:
            if (old["pr"], old["sha"]) != (pr, sha):
                raise ValueError("conflicting submission")
            return old["id"]
        if db.execute("SELECT count(*) FROM jobs WHERE state='queued'").fetchone()[0] >= 12:
            raise Busy()
        job_id = secrets.token_hex(32)
        db.execute("INSERT INTO jobs VALUES (?,?,?,?,'queued','Waiting for ARM worker',?)",
                   (job_id, source, pr, sha, now))
        if report:
            db.execute("INSERT OR REPLACE INTO reports (sha,job) VALUES (?,?)", (sha, job_id))
        return job_id


def claim():
    with transaction() as db:
        db.execute("""UPDATE jobs SET state='error',summary='Queue deadline expired'
                      WHERE state='queued' AND created < ?""", (time.time() - MAX_AGE,))
        row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE jobs SET state='running',summary='Running ARM checks' WHERE id=?",
                       (row["id"],))
        return row


def finish(job_id, state, summary):
    with transaction() as db:
        db.execute("UPDATE jobs SET state=?,summary=? WHERE id=? AND state='running'",
                   (state, summary, job_id))

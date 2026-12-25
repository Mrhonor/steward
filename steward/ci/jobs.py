"""Persistent jobs shared by the HTTP service and isolated ARM workers."""

from contextlib import contextmanager, closing
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path

import gate_stats

REPO, REPOSITORY_ID = "Siliconagent218/steward", 1434272176
SERVICE = "steward-ci-siliconagent218"
PUBLIC_BASE = "https://linxlab-research.com/steward_data/ci/"
ROOT = Path("/var/lib") / SERVICE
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
        db.execute("""CREATE TABLE IF NOT EXISTS gate_counts (
            job TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
            counts TEXT NOT NULL)""")

        db.execute("""CREATE TABLE IF NOT EXISTS extensions (
            job TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
            state TEXT, summary TEXT, cases TEXT DEFAULT '[]', updated INTEGER DEFAULT 0,
            sent TEXT, attempts INTEGER DEFAULT 0, next_at INTEGER DEFAULT 0)""")
        if not any(row["name"] == "updated" for row in db.execute("PRAGMA table_info(extensions)")):
            db.execute("ALTER TABLE extensions ADD COLUMN updated INTEGER DEFAULT 0")


def get(job_id):
    with transaction() as db:
        row = db.execute("SELECT id, sha, state, summary FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None


def save_gate_counts(job_id, counts):
    """Store display-only numbers separately from the gate outcome and publication state."""
    if not gate_stats.valid(counts):
        raise ValueError("Expected five suite counts")
    with transaction() as db:
        db.execute("INSERT OR REPLACE INTO gate_counts VALUES (?,?)", (job_id, json.dumps(counts)))


def report_data(job_id):
    """Read the two verdicts and their display data in one snapshot without opening worker logs."""
    with transaction() as db:
        row = db.execute("""SELECT j.id,j.sha,j.pr,j.state,j.summary,g.counts,
                            e.state AS ext_state,e.summary AS ext_summary,e.cases
                            FROM jobs j LEFT JOIN gate_counts g ON g.job=j.id
                            LEFT JOIN extensions e ON e.job=j.id WHERE j.id=?""", (job_id,)).fetchone()
    if row is None:
        return None
    counts = json.loads(row["counts"] or "{}")
    return {**row, "cases": json.loads(row["cases"] or "[]"),
            "counts": counts if row["state"] == "success" and gate_stats.valid(counts) else {}}


def submit(source, pr, sha, *, report=False):
    """Admit a delivery once. For each SHA only its latest job may publish a verdict."""
    with transaction() as db:
        now = int(time.time())
        cutoff = now - 7 * 86400
        db.execute("""DELETE FROM jobs WHERE created < ? AND state NOT IN ('queued','running')
                      AND NOT EXISTS (SELECT 1 FROM extensions WHERE job=jobs.id
                        AND (state IN ('queued','running') OR updated>=?))""", (cutoff, cutoff))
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
            if pr is not None:
                db.execute("INSERT INTO extensions(job,state,summary) VALUES (?,'queued',?)",
                           (job_id, "Waiting for Steward extensions"))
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


def extension_result(job_id):
    with transaction() as db:
        row = db.execute("""SELECT j.id,j.sha,e.state,e.summary,e.cases FROM extensions e
                          JOIN jobs j ON e.job=j.id WHERE j.id=?""", (job_id,)).fetchone()
        if row:
            return {**row, "cases": json.loads(row["cases"])}
        return None


def claim_extension():
    with transaction() as db:
        row = db.execute("""SELECT j.id,j.sha,j.pr FROM extensions e JOIN jobs j ON j.id=e.job
                          WHERE e.state='queued' ORDER BY j.rowid LIMIT 1""").fetchone()
        if row:
            db.execute("UPDATE extensions SET state='running',summary='Running v2 validation' WHERE job=?",
                       (row["id"],))
        return row


def update_extension(job_id, state, summary, cases):
    with transaction() as db:
        db.execute("""UPDATE extensions SET state=?,summary=?,cases=?,updated=? WHERE job=? AND state='running'""",
                   (state, summary, json.dumps(cases), int(time.time()), job_id))

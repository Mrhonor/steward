"""Publish pending and terminal commit statuses without exposing credentials to jobs."""

from contextlib import closing
from http.client import HTTPSConnection
import json
import logging
import os
from pathlib import Path
import time

from github_app import GitHubApp
import details
import jobs

CONTEXT = "steward checks passed"
EXTENSIONS = "Steward extensions"
BASE = jobs.PUBLIC_BASE + "reports/"


class StatusRejected(RuntimeError):
    """Only the HTTP status is safe to record from a failed publication."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"GitHub returned HTTP {status}")


def post(token, job):
    """Send only server-owned text to GitHub. HTTP redirects never receive the token."""
    if not jobs.SHA.fullmatch(job["sha"]) or not jobs.JOB.fullmatch(job["id"]):
        raise ValueError("Invalid status destination")
    optional = job.get("extensions", False)
    payload = {
        "state": job["state"], "context": EXTENSIONS if optional else CONTEXT,
        "target_url": BASE + job["id"] + ("#extensions" if optional else ""),
        "description": job["summary"][:140],
    }
    with closing(HTTPSConnection("api.github.com", timeout=15)) as connection:
        connection.request("POST", f"/repos/{jobs.REPO}/statuses/{job['sha']}",
                           json.dumps(payload).encode(), {
                               "User-Agent": "steward-ci",
                               "Authorization": "Bearer " + token,
                               "Accept": "application/vnd.github+json",
                               "Content-Type": "application/json",
                           })
        with connection.getresponse() as response:
            if response.status != 201:
                raise StatusRejected(response.status)


def _publish(app: GitHubApp, job):
    """Refresh once on an explicit authentication rejection. The queue owns all other retries."""
    for attempt in range(2):
        try:
            post(app.token(), job)
            return
        except StatusRejected as exc:
            if exc.status != 401:
                raise
            app.invalidate()
            if attempt:
                raise


def publish_next(app: GitHubApp, *, extensions=False):
    """One publisher retries the latest state per SHA, including after restarts."""
    now = int(time.time())
    table = "extensions" if extensions else "reports"
    check = "r" if extensions else "j"
    timestamp = 'MAX(j.created, r.updated)' if extensions else 'j.created'
    results = "r.cases" if extensions else "NULL"
    cutoff = now - (3 if extensions else 1) * 86400
    with jobs.transaction() as db:
        job = db.execute(f"""
            SELECT j.id, j.sha, {check}.summary, r.attempts, {results} AS cases,
                   CASE WHEN {check}.state IN ('queued','running') THEN 'pending' ELSE {check}.state END AS verdict
            FROM {table} r JOIN jobs j ON r.job=j.id JOIN reports current ON current.job=j.id
            WHERE r.next_at<=? AND {timestamp}>=? AND r.sent IS NOT verdict
            ORDER BY r.next_at, j.rowid LIMIT 1
        """, (now, cutoff)).fetchone()
    if job is None:
        return False
    try:
        summary = job["summary"]
        if extensions and job["verdict"] != "pending":
            summary = details.extension_summary(json.loads(job["cases"]), summary)
        _publish(app, {"id": job["id"], "sha": job["sha"], "summary": summary,
                       "extensions": extensions, "state": job["verdict"]})
    except Exception as exc:
        # Authentication and transport exceptions may include credentials.
        reason = str(exc) if isinstance(exc, StatusRejected) else type(exc).__name__
        logging.error("Cannot publish status for %s (%s). Check repository access", job["sha"], reason)
        delay = min(600, 10 * 2 ** min(6, job["attempts"]))
        with jobs.transaction() as db:
            db.execute(f"UPDATE {table} SET attempts=attempts+1,next_at=? WHERE job=?",
                       (int(time.time()) + delay, job["id"]))
    else:
        with jobs.transaction() as db:
            db.execute(f"UPDATE {table} SET sent=?,attempts=0,next_at=0 WHERE job=?",
                       (job["verdict"], job["id"]))
        logging.info("Published %s on %s", job["verdict"], job["sha"])
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    heartbeat = jobs.ROOT / "reporter"
    heartbeat.unlink(missing_ok=True)
    try:
        app = GitHubApp(Path(os.environ["CREDENTIALS_DIRECTORY"]), jobs.REPO, jobs.REPOSITORY_ID)
        while True:
            # Keep the installation grant current even while both queues are idle.
            app.token()
            heartbeat.touch()
            if not publish_next(app) and not publish_next(app, extensions=True):
                time.sleep(3)
    except Exception as exc:
        raise SystemExit(f"GitHub status publisher stopped ({type(exc).__name__}). "
                         "Check GitHub App credentials and the job database") from None
    finally:
        heartbeat.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

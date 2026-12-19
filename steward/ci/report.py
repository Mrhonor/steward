"""Publish pending and terminal commit statuses without exposing credentials to jobs."""

from contextlib import closing
from http.client import HTTPSConnection
import json
import logging
import os
from pathlib import Path
import time

import jobs

CONTEXT = "steward checks passed"
BASE = "https://linxlab-research.com/steward_data/ci/jobs/"


def post(token, job):
    """Send only server-owned text to GitHub. HTTP redirects never receive the token."""
    if not jobs.SHA.fullmatch(job["sha"]) or not jobs.JOB.fullmatch(job["id"]):
        raise ValueError("Invalid status destination")
    payload = {
        "state": job["state"], "context": CONTEXT, "target_url": BASE + job["id"],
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
                raise RuntimeError(f"GitHub returned HTTP {response.status}")


def publish_next(token):
    """One publisher retries the latest state per SHA, including after restarts."""
    now = int(time.time())
    with jobs.transaction() as db:
        job = db.execute("""
            SELECT j.id, j.sha, j.summary, r.attempts,
                   CASE WHEN j.state IN ('queued','running') THEN 'pending' ELSE j.state END AS verdict
            FROM reports r JOIN jobs j ON r.job=j.id
            WHERE r.next_at<=? AND j.created>=? AND r.sent IS NOT verdict
            ORDER BY r.next_at, j.rowid LIMIT 1
        """, (now, now - 86400)).fetchone()
    if job is None:
        return False
    try:
        post(token, {**job, "state": job["verdict"]})
    except Exception as exc:
        # Never print an exception from header construction with the token in it.
        reason = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        logging.error("Cannot publish status for %s (%s). Check repository access", job["sha"], reason)
        delay = min(600, 10 * 2 ** min(6, job["attempts"]))
        with jobs.transaction() as db:
            db.execute("UPDATE reports SET attempts=attempts+1,next_at=? WHERE job=?",
                       (now + delay, job["id"]))
    else:
        with jobs.transaction() as db:
            db.execute("UPDATE reports SET sent=?,attempts=0,next_at=0 WHERE job=?",
                       (job["verdict"], job["id"]))
        logging.info("Published %s on %s", job["verdict"], job["sha"])
    return True


def main():
    logging.basicConfig(level=logging.INFO)
    token = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "status-token").read_text().strip()
    heartbeat = jobs.ROOT / "reporter"
    if not token:
        heartbeat.unlink(missing_ok=True)
        logging.warning("GitHub reporting inactive. Configure status-token and restart steward-ci-report")
        return
    while True:
        heartbeat.touch()
        if not publish_next(token):
            time.sleep(3)


if __name__ == "__main__":
    main()

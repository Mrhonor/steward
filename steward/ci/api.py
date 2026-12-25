"""Accept signed GitHub deliveries without access to Docker or the GitHub App private key."""

import hashlib
import hmac
import os
from pathlib import Path
import re
import time

from flask import Flask, abort, make_response, redirect, render_template, request

import details
import jobs

DELIVERY = re.compile("[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


def available(name):
    try:
        return time.time() - (jobs.ROOT / name).stat().st_mtime < 60
    except FileNotFoundError:
        return False


def target(event, data):
    """Select an immutable PR head or the synthetic commit GitHub queued for master."""
    repo = data.get("repository")
    if not isinstance(repo, dict) or (repo.get("id"), repo.get("full_name")) != (jobs.REPOSITORY_ID, jobs.REPO):
        abort(403)
    if event == "pull_request":
        if data.get("action") not in ("opened", "reopened", "synchronize", "ready_for_review"):
            return None
        pr = data["pull_request"]
        if pr["base"]["ref"] != "master":
            return None
        number = data["number"]
        if type(number) is not int or not 0 < number < 2**31 or pr["number"] != number:
            abort(400)
        sha = pr["head"]["sha"]
    elif event == "merge_group":
        if data.get("action") != "checks_requested" or data["merge_group"]["base_ref"] != "refs/heads/master":
            return None
        number, sha = None, data["merge_group"]["head_sha"]
    else:
        return None
    if not isinstance(sha, str) or not jobs.SHA.fullmatch(sha):
        abort(400)
    return number, sha


def create_app(secret=None, installation=None):
    if secret is None:
        credentials = Path(os.environ["CREDENTIALS_DIRECTORY"])
        secret = (credentials / "webhook").read_bytes().strip()
        installation = int((credentials / "github-installation-id").read_text(encoding="ascii"))
    if type(installation) is not int or installation < 1:
        raise ValueError("Configure the repository's GitHub App installation ID")
    if len(secret) < 32:
        raise ValueError("Configure a webhook secret of at least 32 bytes")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get("/health")
    def health():
        online = available("heartbeat")
        return {"worker": "ok" if online else "unavailable",
                "reporter": "ready" if available("reporter") else "unavailable"}, 200 if online else 503

    @app.post("/webhook")
    def webhook():
        raw = request.get_data()
        expected = "sha256=" + hmac.new(secret, raw, hashlib.sha256).hexdigest()
        supplied = request.headers.get("X-Hub-Signature-256", "")
        if not supplied.isascii() or not hmac.compare_digest(expected, supplied):
            abort(401)
        delivery = request.headers.get("X-GitHub-Delivery", "")
        if not DELIVERY.fullmatch(delivery):
            abort(400)
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400)
        event = request.headers.get("X-GitHub-Event")
        # An app ping need not refer to a repository or installation.
        if event == "ping":
            return {"status": "pong"}
        if event not in ("pull_request", "merge_group"):
            return {"status": "ignored"}
        grant = data.get("installation")
        if (not isinstance(grant, dict) or type(grant.get("id")) is not int
                or grant["id"] != installation):
            abort(403)
        try:
            ref = target(event, data)
        except (KeyError, TypeError):
            abort(400)
        if ref is None:
            return {"status": "ignored"}
        if not available("heartbeat"):
            abort(503)
        try:
            job_id = jobs.submit("github/" + delivery, *ref, report=True)
        except jobs.Busy:
            abort(429)
        except ValueError:
            abort(409)
        return jobs.get(job_id), 202

    def result_response(data, fragment=""):
        """Old status links open a report in browsers. Default and explicit JSON requests stay machine-readable."""
        if not data:
            abort(404)
        preferred = request.accept_mimetypes.best_match(["application/json", "text/html"])
        if preferred == "text/html" and request.args.get("format") != "json":
            response = redirect(jobs.PUBLIC_BASE + "reports/" + data["id"] + fragment)
        else:
            response = make_response(data)
        response.vary.add("Accept")
        response.cache_control.no_store = True
        return response

    @app.get("/jobs/<job_id>")
    def result(job_id):
        if not jobs.JOB.fullmatch(job_id):
            abort(404)
        return result_response(jobs.get(job_id))

    @app.get("/jobs/<job_id>/extensions")
    def extensions(job_id):
        if not jobs.JOB.fullmatch(job_id):
            abort(404)
        return result_response(jobs.extension_result(job_id), "#extensions")

    @app.get("/reports/<job_id>")
    def report(job_id):
        if not jobs.JOB.fullmatch(job_id):
            abort(404)
        job = jobs.report_data(job_id)
        if job is None:
            abort(404)
        benchmark = request.args.get("benchmark", "")
        outcome = request.args.get("outcome", "")
        outcomes = {"passed": "通过", "incomplete": "未完成", "error": "异常"}
        if (benchmark and benchmark not in details.BENCHMARKS) or (outcome and outcome not in outcomes):
            abort(400)
        active = any(job[key] in ("queued", "running") for key in ("state", "ext_state"))
        response = make_response(render_template(
            "details.html", repo=jobs.REPO, job=job, active=active,
            raw=jobs.PUBLIC_BASE + "jobs/" + job_id,
            benchmark=benchmark, benchmarks=details.BENCHMARKS, outcome=outcome, outcomes=outcomes,
            stats=details.statistics(job["cases"]), rows=list(details.visible_rows(job["cases"], benchmark, outcome)),
        ))
        response.cache_control.no_store = True
        response.headers.update({
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
                                       "base-uri 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })
        return response

    return app

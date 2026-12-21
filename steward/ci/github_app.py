"""GitHub App credentials for one repository's commit status publisher."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from http.client import HTTPException, HTTPSConnection
import json
from pathlib import Path
import re
import time

import jwt


_MAX_RESPONSE = 256 * 1024
_REFRESH_EARLY = 60


def _check_repo(repo: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo) or repo.split("/")[1] in {".", ".."}:
        raise ValueError("Invalid repository name")


def _signed_jwt(credentials: Path) -> str:
    try:
        client = (credentials / "github-client-id").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", client):
            raise ValueError("Invalid client ID")
        key = (credentials / "github-app-key.pem").read_bytes()
        now = int(time.time())
        return jwt.encode({"iss": client, "iat": now - 60, "exp": now + 480}, key, algorithm="RS256")
    except Exception:
        # Signing backends can include credential bytes in their error descriptions.
        raise RuntimeError("Cannot sign GitHub App JWT. Check client ID and private key") from None


def _request(credentials: Path, path: str, payload: dict | None = None) -> dict:
    headers = {"User-Agent": "steward-ci", "Accept": "application/vnd.github+json",
               "Authorization": "Bearer " + _signed_jwt(credentials)}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode()
    expected = 200 if body is None else 201
    try:
        with closing(HTTPSConnection("api.github.com", timeout=15)) as connection:
            connection.request("GET" if body is None else "POST", path, body, headers)
            with connection.getresponse() as response:
                if response.status != expected:
                    raise RuntimeError(f"GitHub App returned HTTP {response.status}")
                raw = response.read(_MAX_RESPONSE + 1)
    except (HTTPException, OSError, ValueError):
        raise RuntimeError("GitHub App request failed") from None
    try:
        data = json.loads(raw) if len(raw) <= _MAX_RESPONSE else None
    except (ValueError, RecursionError):
        raise RuntimeError("Invalid GitHub App JSON response") from None
    if not isinstance(data, dict):
        raise RuntimeError("Invalid GitHub App response")
    return data


def lookup_installation(credentials: Path, repo: str) -> int:
    """Find this app's installation on the base repository before configuring the publisher."""
    _check_repo(repo)
    installation = _request(credentials, f"/repos/{repo}/installation").get("id")
    if type(installation) is not int or installation < 1:
        raise RuntimeError("Invalid GitHub App installation ID")
    return installation


class GitHubApp:
    """Cache a repository-scoped installation token in the single publisher process."""

    def __init__(self, credentials: Path, repo: str, repo_id: int):
        _check_repo(repo)
        if type(repo_id) is not int or repo_id < 1:
            raise ValueError("Invalid repository ID")
        try:
            installation = (credentials / "github-installation-id").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            raise RuntimeError("Cannot read GitHub App installation ID") from None
        if not re.fullmatch(r"[1-9][0-9]*", installation):
            raise ValueError("Invalid GitHub App installation ID")
        self._credentials = credentials
        self._repo = repo
        self._repo_id = repo_id
        self._path = f"/app/installations/{installation}/access_tokens"
        self.invalidate()

    def invalidate(self) -> None:
        """Discard a rejected credential so the next publication requests a new one."""
        self._token = ""
        self._refresh_at = 0.0

    def token(self) -> str:
        """Return a token for the configured repository, refreshing before expiration."""
        if self._token and time.time() < self._refresh_at:
            return self._token
        self.invalidate()
        data = _request(self._credentials, self._path, {
            "repository_ids": [self._repo_id], "permissions": {"statuses": "write"},
        })
        if "repositories" in data:
            repos = data["repositories"]
            if (not isinstance(repos, list) or len(repos) != 1 or not isinstance(repos[0], dict)
                    or repos[0].get("id") != self._repo_id
                    or repos[0].get("full_name", self._repo) != self._repo):
                raise RuntimeError("Unexpected GitHub App repository scope")
        permissions = data.get("permissions", {"statuses": "write"})
        if permissions not in ({"statuses": "write"}, {"statuses": "write", "metadata": "read"}):
            raise RuntimeError("Unexpected GitHub App permissions")
        token = data.get("token")
        expiry = data.get("expires_at")
        if not isinstance(token, str) or not re.fullmatch(r"[!-~]+", token) or not isinstance(expiry, str):
            raise RuntimeError("Invalid GitHub App token response")
        try:
            expires = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                raise ValueError("Missing timezone")
            refresh_at = expires.timestamp() - _REFRESH_EARLY
        except (ValueError, OverflowError, OSError):
            raise RuntimeError("Invalid GitHub App token expiry") from None
        if time.time() >= refresh_at:
            raise RuntimeError("GitHub App token expired or expires too soon")
        self._token, self._refresh_at = token, refresh_at
        return token

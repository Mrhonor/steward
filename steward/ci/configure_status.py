"""Verify a GitHub App installation or install the model secret from an interactive SSH terminal."""

import argparse
import getpass
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

import jobs


def save(root, name, value):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / name
        with staged.open("x", encoding="ascii") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(value)
        staged.replace(root / name)


def configure_app(root):
    """Validate the root-owned inputs and test the installation grant before activating it."""
    from github_app import GitHubApp, lookup_installation

    for name in ("github-client-id", "github-app-key.pem", "webhook-secret"):
        info = (root / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
            raise SystemExit(f"Expected root-only credential file: {name}")
    if len((root / "webhook-secret").read_bytes().strip()) < 32:
        raise SystemExit("Webhook secret must have at least 32 bytes")
    grant = lookup_installation(root, jobs.REPO)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)
        for name in ("github-client-id", "github-app-key.pem"):
            (staged / name).symlink_to(root / name)
        save(staged, "github-installation-id", str(grant))
        GitHubApp(staged, jobs.REPO, jobs.REPOSITORY_ID).token()
        (staged / "github-installation-id").replace(root / "github-installation-id")
    return ["api", "report"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--deepseek", action="store_true", help="Install the optional validation API key")
    args.add_argument("--github-app", action="store_true", help="Verify the app and activate status reporting")
    options = parser.parse_args()
    root = Path("/etc") / jobs.SERVICE
    if options.github_app:
        services = configure_app(root)
    else:
        if not sys.stdin.isatty() or not os.isatty(sys.stderr.fileno()):
            raise SystemExit("Connect over SSH with a terminal. Do not pipe credentials.")
        token = getpass.getpass("DeepSeek API key: ")
        if not token.isascii() or not token.isprintable() or " " in token or len(token) < 20:
            raise SystemExit("Invalid credential format. The existing file is unchanged.")
        save(root, "deepseek-key", token)
        services = ["extensions"]
    units = [f"{jobs.SERVICE}-{role}.service" for role in services]
    subprocess.run(["systemctl", "restart", *units], check=True)
    print(f"Configured {jobs.REPO}. Check service health and verify the next PR status.")


if __name__ == "__main__":
    main()

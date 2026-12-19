"""Install the repository's status credential from a private, interactive SSH terminal."""

import getpass
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    if not sys.stdin.isatty() or not os.isatty(sys.stderr.fileno()):
        raise SystemExit("Connect over SSH with a terminal. Do not pipe credentials.")
    token = getpass.getpass("GitHub token for hengliao1972/steward (Commit statuses: write): ")
    if not token.isascii() or not token.isprintable() or " " in token or len(token) < 20:
        raise SystemExit("Invalid credential format. The existing file is unchanged.")
    path = Path("/etc/steward-ci/status-token")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("x", encoding="ascii") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(token)
        staged.replace(path)
    subprocess.run(["systemctl", "restart", "steward-ci-report.service"], check=True)
    print("Credential installed. Verify the next PR status and the reporter journal.")


if __name__ == "__main__":
    main()

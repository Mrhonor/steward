# Steward CI server

English | [中文](README.zh.md)

The server receives signed GitHub webhooks, runs the [required suites](../README.md) and publishes the `steward checks passed` commit status. The automatic path needs no Actions workflow, runner or repository secret.

## Connect the repository

1. Before merging the switch, a repository administrator adds an active [webhook](https://github.com/hengliao1972/steward/settings/hooks) for `https://linxlab-research.com/steward_data/ci/webhook`. Select `application/json`, enable SSL verification and subscribe to **Pull requests**. Use the value of `/etc/steward-ci/webhook-secret` from a private server terminal. The signed ping must return HTTP 200 with `pong`.
2. Give a fine-grained GitHub token access to this repository only with **Commit statuses** set to **Read and write**. On the server, run `sudo python3 /opt/steward-ci/configure_status.py` in an interactive terminal and paste the token at the hidden prompt. The command replaces the root-only credential and restarts the publisher. Never put either credential in a command argument, log or PR.
3. Check [health](https://linxlab-research.com/steward_data/ci/health) for worker `ok` and reporter `ready`. This checks process availability. Verify write access separately by updating a PR and confirming the status on its latest SHA. Keep `steward checks passed` required on `master` and allow the publishing account as its source. Avoid simultaneously requiring a check pinned to GitHub Actions.

If you enable a merge queue, first configure a [GitHub App webhook](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group) with read access to merge queues to deliver `merge_group` events to the same URL. Repository webhooks alone cover PRs.

## Execution and recovery

The [HTTP service](api.py) verifies the SHA-256 signature over the raw body, the repository name and numeric ID. It accepts master PRs on opening, synchronization, reopening or readiness for review, and merge groups on `checks_requested`. A PR runs its head SHA and a merge group runs its synthetic SHA. Each delivery ID enters the SQLite queue once. Redeliver failed HTTP requests in GitHub. For a new test run, reopen or update the PR.

The [worker](worker.py) downloads the archive from the fixed public repository. It runs one job at a time, with room for 12 waiting jobs. The container has 8 CPUs, 16 GiB memory, a read-only root, temporary storage, loopback networking, no credentials and no accelerator devices. Tests have up to 120 minutes within a 140-minute job budget. A worker restart marks interrupted runs as errors.

The [test script](run.sh) uses Mesa on ARM64, runs the complete USD test file under userspace x86-64 emulation and runs the remaining core cases, toy suite and CPU texture tests natively. The worker sends a fixed image to the live SAM endpoint once per job. Inside the container the PR client must construct the same request, decode that fresh response and pass the mask assertions. The job fails on a service outage or dependency file mismatch.

The [publisher](report.py) sends pending and final states to the GitHub Statuses API. Only the newest job for each SHA can update its reporting record. It retries failed writes with backoff for up to one day. Inspect the journal for `steward-ci-api`, `steward-ci-worker` and `steward-ci-report`. The worker logs each job ID. The status link shows a summary. Test output stays in `/var/cache/steward-ci/<id>.log`. New jobs prune records and logs older than seven days.

## Server maintenance

Keep the trusted code under `/opt/steward-ci`. The API uses a virtual environment with [pinned dependencies](api.lock). The three systemd units use the shared `steward-ci` group for `/var/lib/steward-ci`. Only the worker accesses Docker and its private cache. The [Nginx include](steward-ci.location.conf) routes the CI prefix to loopback and uses the existing dataset connection limits. The dataset route stays read-only.

After reviewing dependency changes, run `bash build.sh /path/to/reviewed/steward` from the trusted CI directory while the worker is idle. Use a Linux ARM64 host with Docker, Python 3.11 slim image, curl, tar and xz. The build verifies Node 24 and the locked wheels, prepares the USD loader links and generates the SAM input. Never rebuild from an unreviewed PR. Run `venv/bin/python -B -m unittest -v test_api test_report test_sam` to test admission and reporting with temporary databases and no GitHub writes.

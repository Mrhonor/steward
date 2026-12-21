# Steward CI server

English | [中文](README.zh.md)

The server receives signed webhooks from a private GitHub App, runs the [required suites](../README.md) and publishes the `steward checks passed` commit status as that app. It needs no GitHub Actions workflow, runner or repository secret.

## Connect the repository

The default instance serves `hengliao1972/steward`. For `Mrhonor/steward`, apply the instance settings below before connecting the app.

1. Install `PyJWT[crypto]` 2.x for the server’s `/usr/bin/python3`. Store a random secret of at least 32 bytes in `/etc/steward-ci/webhook-secret`. Restrict credential files to root.
2. Create a private GitHub App. Grant **Pull requests** read access and **Commit statuses** write access. Subscribe to `pull_request`, enable SSL verification and set the app’s webhook URL to `https://linxlab-research.com/steward_data/ci/webhook`. Use the same webhook secret. A signed ping should return HTTP 200 with `pong`.
3. Install the app on this repository only and generate a private key. In a private server terminal, run `sudo python3 /opt/steward-ci/configure_status.py --github-app`. The [setup tool](configure_status.py) uses the client ID and PEM key to look up the installation and verify access. Keep credentials out of command arguments, logs and PRs.
4. Check [health](https://linxlab-research.com/steward_data/ci/health) for worker `ok` and reporter `ready`. Update a PR and verify that the app posts the status on its latest SHA. On `master`, require `steward checks passed` and select the app as its source.

For a merge queue, also grant the app read access to merge queues and subscribe to [merge_group](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group).

## Mrhonor instance

Set `Environment=STEWARD_CI_INSTANCE=mrhonor` in all four systemd units to select the repository name, numeric ID and public URL in [jobs.py](jobs.py). Use the `steward-ci-mrhonor-` unit prefix and separate `steward-ci-mrhonor` directories under `/opt`, `/var/lib`, `/var/cache` and `/etc`.

Bind the API to `127.0.0.1:18764` and proxy `/steward_data/ci-mrhonor/` to it in Nginx. Configure this instance’s app with `https://linxlab-research.com/steward_data/ci-mrhonor/webhook` and its own secret. Run `sudo env STEWARD_CI_INSTANCE=mrhonor python3 /opt/steward-ci-mrhonor/configure_status.py --github-app`. Keep the same environment and path for `--deepseek`.

## Optional live validation

For each signed PR delivery, [Steward extensions](optional.py) runs [18 validation cases](cases.py) independently of the required check. Keep `Steward extensions` optional in branch protection.

Using [Steward’s scene labels](../src/steward/world/scene_taxonomy.json), these cases cover all 11 task types present across the three v2 validation groups. The worker checks the split digest, task identifiers and coverage before each episode. Indices start at zero.

| Benchmark | Validation indices | Coverage |
| --- | --- | --- |
| RoboTwin | 0, 1, 2, 3, 6, 7 | Press a bell, hand over a microphone, lift two bottles, arrange a meal, match a mouse to its pad and shake a bottle. These cover all five task types. |
| LIBERO | 1, 10, 11, 21, 22, 24 | Move two moka pots, store butter and close a drawer, lift a pan onto a cabinet, turn on a stove, select milk and locate a bowl between objects. Six task types span all five suites. |
| RoboCasa | 6, 9, 11, 16, 41, 48 | Select a measuring cup, close a fridge drawer, serve a mug, wash produce, use a spatula and slide an oven rack. Six areas use distinct kitchen layouts with seeds 0, 1, 6, 10, 2, 4 in order. |

On the server, run `sudo python3 /opt/steward-ci/configure_status.py --deepseek` in a private terminal and enter a dedicated DeepSeek API key. This restarts the optional service. A missing key produces an extension error. Update or reopen the PR after setup. PRs from forks can incur API charges. The [relay](relay.py) forwards the project’s DeepSeek Flash output and thinking budgets unchanged. It allows one active model request per episode and uses the provider’s 300-second stream idle timeout. CI imposes no extra token budget, request interval, total stream duration or per-episode request count. SAM uses the project’s timeout, concurrency and batch size.

The [episode script](episode.sh) runs each case in a fresh container with native Ego tools and CPU rendering. Only the host holds the credential. The container receives a placeholder key and no accelerator devices. Segmentation requests go to one existing SAM replica on loopback port 18100. Cases run sequentially. The [CI adapter](driver.py) passes the v2 catalog's exact selectors to the [external benchmark driver](../rsi/src/steward_rsi/bench_driver.py), including the RoboCasa `pretrain` split. The driver waits up to 240 seconds each for the simulator and Ego to start. The agent then has 1800 seconds. A 45-minute container watchdog covers setup and teardown and reports an infrastructure failure if the driver stalls.

Check `GET /steward_data/ci/jobs/<id>/extensions` for the current case, service response counts, simulator steps and official limit. A pass requires an official success and responses from both services. The driver also ends the episode when the simulator finishes or reaches its step limit (`horizon_done`), the agent finishes without success (`agent_done`) or the agent runs out of time (`timeout`). These count as unsuccessful attempts. Missing responses, startup failures and crashes are reported separately. Detailed logs stay under `/var/cache/steward-ci/extensions`. A new delivery ID reruns the cases. Redelivery of the same ID reuses its results.

## Execution and recovery

The [HTTP service](api.py) verifies the SHA-256 signature over the raw body, the repository name and numeric ID. It accepts master PRs on opening, synchronization, reopening or readiness for review, and merge groups on `checks_requested`. A PR runs its head SHA and a merge group runs its synthetic SHA. Each delivery ID enters the SQLite queue once. Redeliver failed HTTP requests in GitHub. For a new test run, reopen or update the PR.

The [worker](worker.py) downloads the archive from the fixed public repository. It runs one job at a time, with room for 12 waiting jobs. The container has 8 CPUs, 16 GiB memory, a read-only root, temporary storage, loopback networking, no credentials and no accelerator devices. Tests have up to 120 minutes within a 140-minute job budget. A worker restart marks interrupted runs as errors.

The [test script](run.sh) uses Mesa on ARM64, runs the complete USD test file under userspace x86-64 emulation and runs the remaining core cases, toy suite and CPU texture tests natively. The worker sends a fixed image once per job to the same local SAM replica as the extensions. Inside the container the PR client must construct the same request, decode that fresh response and pass the mask assertions. The job fails on a service outage or dependency file mismatch.

The [publisher](report.py) sends pending and final states with a short-lived [installation token](github_app.py) scoped to commit status writes on this repository. It refreshes the token before expiry and retries once with a new token on HTTP 401. Only the newest job for each SHA can update its reporting record. It retries failed writes with backoff for up to one day from delivery for required checks and three days from the latest progress update for extensions.

Inspect the journal for `steward-ci-api`, `steward-ci-worker` and `steward-ci-report`. The worker logs each job ID. The status link shows a summary. Test output stays in `/var/cache/steward-ci/<id>.log`. New jobs prune records and logs older than seven days. Waiting and running matrices retain their queue records.

## Server maintenance

Keep the trusted code under `/opt/steward-ci`. In `/etc/steward-ci`, systemd `LoadCredential` reads `webhook-secret` for the API and `github-client-id`, `github-app-key.pem` and `github-installation-id` for the publisher.

The API uses a virtual environment with [pinned dependencies](api.lock). The four systemd units use the shared `steward-ci` group for `/var/lib/steward-ci`. Only the two workers access Docker and its private cache. The [Nginx include](steward-ci.location.conf) routes the CI prefix to loopback and uses the existing dataset connection limits. The dataset route stays read-only.

After reviewing dependency changes, run `bash build.sh /path/to/reviewed/steward` from the trusted CI directory while the worker is idle. Use a Linux ARM64 host with Docker, Python 3.11 slim image, curl, tar and xz. The build verifies Node 24 and the locked wheels, prepares the USD loader links and generates the SAM input. Never rebuild from an unreviewed PR.

Install `PyJWT[crypto]` 2.x in the test environment, then run `venv/bin/python -B -m unittest -v test_api test_github_app test_report test_sam test_optional test_relay` to test admission and reporting with temporary databases and no GitHub writes.

Before starting `steward-ci-extensions.service`, run `bash build-extensions.sh /path/to/reviewed/steward` after the required image build. It uses the trusted ARM64 libraries and pinned data archives under `/mnt/sfs_steward/steward-benchmarks`. Keep the extension worker idle while rebuilding. Each job compiles the submitted Harness against offline dependencies. Changes to locked dependencies require a reviewed rebuild.

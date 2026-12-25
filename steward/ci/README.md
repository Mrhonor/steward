# Steward CI server

English | [中文](README.zh.md)

The server receives signed webhooks from a private GitHub App, runs the [required suites](../README.md) and publishes the `steward checks passed` commit status as that app. It needs no GitHub Actions workflow, runner or repository secret.

## Connect the repository

The [repository configuration](jobs.py) binds this deployment to `Siliconagent218/steward` (ID `1434272176`). It has separate credentials, queue and logs.

1. Install `PyJWT[crypto]` 2.x for the server’s `/usr/bin/python3`. Store a random secret of at least 32 bytes in `/etc/steward-ci-siliconagent218/webhook-secret`. Restrict credential files to root.
2. Create a private GitHub App. Grant **Pull requests** read access and **Commit statuses** write access. Subscribe to `pull_request`, enable SSL verification and set the app’s webhook URL to `https://linxlab-research.com/steward_data/ci/webhook`. Use the same webhook secret. A signed ping should return HTTP 200 with `pong`.
3. Install the app only on this repository. Save the client ID and the downloaded PEM in the credential directory as `github-client-id` and `github-app-key.pem`. Run `sudo /usr/bin/python3 /opt/steward-ci-siliconagent218/configure_status.py --github-app`. The [setup tool](configure_status.py) verifies the grant before saving the installation ID and restarting the API and publisher. Keep secrets out of command arguments, logs and PRs.
4. Check [health](https://linxlab-research.com/steward_data/ci/health) for worker `ok` and reporter `ready`. Update a PR and verify that the app posts the status on its latest SHA. On `master`, require `steward checks passed` and select the app as its source.

For a merge queue, also grant the app read access to merge queues and subscribe to [merge_group](https://docs.github.com/en/webhooks/webhook-events-and-payloads#merge_group).

## Optional live validation

For each signed PR delivery, [Steward extensions](optional.py) runs [18 validation cases](cases.py) independently of the required check. Keep `Steward extensions` optional in branch protection.

Using [Steward’s scene labels](../src/steward/world/scene_taxonomy.json), these cases cover all 11 task types present across the three v2 validation groups. The worker checks the split digest, task identifiers and coverage before each episode. Indices start at zero.

| Benchmark | Validation indices | Coverage |
| --- | --- | --- |
| RoboTwin | 0, 1, 2, 3, 6, 7 | Press a bell, hand over a microphone, lift two bottles, arrange a meal, match a mouse to its pad and shake a bottle. These cover all five task types. |
| LIBERO | 1, 10, 11, 21, 22, 24 | Move two moka pots, store butter and close a drawer, lift a pan onto a cabinet, turn on a stove, select milk and locate a bowl between objects. Six task types span all five suites. |
| RoboCasa | 6, 9, 11, 16, 41, 48 | Select a measuring cup, close a fridge drawer, serve a mug, wash produce, use a spatula and slide an oven rack. Six areas use distinct kitchen layouts with seeds 0, 1, 6, 10, 2, 4 in order. |

On the server, run `sudo python3 /opt/steward-ci-siliconagent218/configure_status.py --deepseek` in a private terminal and enter a dedicated DeepSeek API key. This restarts the optional service. A missing key produces an extension error. Update or reopen the PR after setup. PRs from forks can incur API charges. The [relay](relay.py) forwards the project’s DeepSeek Flash output and thinking budgets unchanged. It allows one active model request per episode and uses the provider’s 300-second stream idle timeout. CI imposes no extra token budget, request interval, total stream duration or per-episode request count. SAM uses the project’s timeout, concurrency and batch size.

The [extension worker](optional.py) runs the v2 validation cases serially using `splitV2` and the matching 18 entries in the current scene taxonomy. Each episode isolates the simulator from the [Universal client](driver.py). The [renderer](t2_ci.py) uses NPU 0 and SAM uses NPU 1 over loopback port 18100. The client starts only after receiving an actual `npu_tex` frame. A failed probe reports an error with no CPU fallback. The PR container has read-only score access and cannot access the render socket, devices or credentials. The agent gets 1800 seconds. The container wait limit is 45 minutes.

Check `GET /steward_data/ci/jobs/<id>/extensions` for the current case, service response counts, simulator steps and official limit. A pass requires an official success and responses from both services. The driver also ends the episode when the simulator finishes or reaches its step limit (`horizon_done`), the agent finishes without success (`agent_done`) or the agent runs out of time (`timeout`). These count as unsuccessful attempts. Missing responses, startup failures and crashes are reported separately. Detailed logs stay under `/var/cache/steward-ci-siliconagent218/extensions`. A new delivery ID reruns the cases. Redelivery of the same ID reuses its results.

## Execution and recovery

The [API](api.py) checks the SHA-256 signature over the raw request, the installation ID, the repository name and its numeric ID. Opening, synchronizing, reopening or marking a PR ready for `master` selects its head SHA. A merge group uses its synthetic SHA on `checks_requested`. Each delivery ID enters the SQLite queue once. Redeliver failed requests in GitHub. Reopen or update a PR for a new run.

The [worker](worker.py) downloads the archive from the fixed public repository. It runs one job at a time, with room for 12 waiting jobs. The container has 8 CPUs, 16 GiB memory, a read-only root, temporary storage, loopback networking, no credentials and no accelerator devices. Tests have up to 120 minutes within a 140-minute job budget. A worker restart marks interrupted runs as errors.

The [test script](run.sh) uses Mesa on ARM64, runs the complete USD test file under userspace x86-64 emulation and runs the remaining core cases, toy suite and CPU texture tests natively. The worker sends a fixed image once per job to the same local SAM replica as the extensions. Inside the container the PR client must construct the same request, decode that fresh response and pass the mask assertions. The job fails on a service outage or dependency file mismatch.

The [publisher](report.py) sends pending and final states with a short-lived [installation token](github_app.py) scoped to commit status writes on this repository. It refreshes the token before expiry and retries once with a new token on HTTP 401. Only the newest job for each SHA can update its reporting record. It retries failed writes with backoff for up to one day from delivery for required checks and three days from the latest progress update for extensions.

Both commit statuses link to the [HTML report](templates/details.html) at `GET /steward_data/ci/reports/<id>`. It refreshes every 30 seconds while either job is active. A complete successful ARM log supplies the per-suite counts. Otherwise the original verdict stands without a breakdown. A finished matrix reports passes by dataset. Filtering affects only the case table. A dash indicates an unrecorded count. No Checks API permission is needed.

The job and extension endpoints still return JSON by default. Browsers that prefer HTML follow a redirect to the report. Append `?format=json` to request raw JSON in a browser.

Inspect the journal for `steward-ci-siliconagent218-api`, `steward-ci-siliconagent218-worker` and `steward-ci-siliconagent218-report`. The worker logs each job ID. Test output stays in `/var/cache/steward-ci-siliconagent218/<id>.log`. New jobs prune records and logs older than seven days. Waiting and running matrices retain their queue records.

## Server maintenance

Place reviewed CI code under `/opt/steward-ci-siliconagent218`. Install the four `steward-ci-<role>.service` files as `steward-ci-siliconagent218-<role>.service`. systemd loads credentials from `/etc/steward-ci-siliconagent218` with `LoadCredential`. The API receives the webhook secret and installation ID. The publisher gets the client ID, PEM and installation ID. Only the extension worker receives `deepseek-key`.

The API uses [pinned dependencies](api.lock) in `/opt/steward-ci/venv`. The units share `/var/lib/steward-ci-siliconagent218` through the `steward-ci` group. Only the two workers access Docker and the private cache. Check `127.0.0.1:18765/health` before enabling the [Nginx include](steward-ci.location.conf) for `/steward_data/ci/`.

After reviewing dependency changes, run `bash build.sh /path/to/reviewed/steward` from the trusted CI directory while the worker is idle. Use a Linux ARM64 host with Docker, Python 3.11 slim image, curl, tar and xz. The build verifies Node 24 and the locked wheels, prepares the USD loader links and generates the SAM input. Never rebuild from an unreviewed PR.

Install the API dependencies and `PyJWT[crypto]` 2.x in a trusted checkout. Run `python -B -m unittest discover -s steward/ci -p "test_*.py"` from the repository root to check catalog selection, isolation, admission and reporting. The tests use temporary databases and make no GitHub writes.

Before starting `steward-ci-siliconagent218-extensions.service`, run `bash build-extensions.sh /path/to/reviewed/steward` after the required image build. It uses the trusted ARM64 libraries and pinned data archives under `/mnt/sfs_steward/steward-benchmarks`. Keep the extension worker idle while rebuilding. Each job compiles the submitted Harness against offline dependencies. Changes to locked dependencies require a reviewed rebuild.

On a host with Ascend CANN 8.5.2, install the [T2 launcher](t2/worker.sh), [renderer](t2/render.py) and `t2/sim` under `/opt/steward-ci-t2`. Keep `sim/socket-python` executable. This directory also requires reviewed `npu` sources, `vendor` operators, the `py` environment and `sapien3_renderer.py`. Verify the NPU image with the [camera probe](t2/sim/probe.py).

# Three-role RSI on the repaired Bridge

Use the same [experiment setup](README.md) on both Linux workers and a separate Python 3.11+ controller on Linux or Windows. Each worker needs its own writable checkout and an SSH configuration alias reachable by the controller with batch mode. The two roles can share a server if they have independent directories, device allocations and port ranges. Run commands from `steward/experiments/agentic`.

## What changes during training

* Explorer runs a fresh DeepSeek session per episode. It chooses observations, writes Python and supplies the estimation, planning and motion callbacks. The Bridge can inject `helpers.py` into Python cells and `guards.py` into plugins when the submitted source references a documented `rsi_*` function. A logged reference confirms injection only.
* Evolver uses a fresh Codex CLI session to propose one change to guidance or one shared component and its guidance. The three files together have a 4,000-character budget. Functions pass an AST check and run inside the existing perception or plugin sandbox.
* Verifier independently chooses one to three new counterexamples from the public training catalog. It freezes expectations before execution, retains prior checks and reviews the paired measurements. A separate controller applies the promotion criteria.

The engine stays fixed. The candidate and the empty baseline must match on case digest, reported seed, source digest, step budget and any recorded camera calibration. The independent Robot Port supplies success. Invalid infrastructure attempts allow two retries. Success requires a repeatable gain, no regressions in paired trials or the full 48-task panel, all counterexamples passing, final Verifier approval and no regression across the 12 internal controls. The campaign stops after the first promotion or three proposals. A task with missing evidence cannot pass a required check.

## Check the release offline

```bash
python -B catalog96.py --check
python -B -m unittest test_rsi
```

The catalog rebuild uses the tracked taxonomy and benchmark defaults. For an additional check use `--manifest /path/to/config/benchmark-splits.v2.json`. The tests include a synthetic three-role campaign, queue deduplication, rejection on regression and an independent scoring mismatch. They make no model, SSH, SAM or NPU calls.

The public training catalog contains 337 selectors, including all 48 entries of `train_v2.json`. The remaining 12 selectors in `verifier_only_v2.json` belong to the same v2 training split. Their identities are available to repository readers. The controller excludes them from the model inputs and selects them only for the final gate. Do not treat them as an external blind benchmark. The validation split does not participate in training.

## Configure and start each worker

Finish the [DSH setup](TOOLS.md) and the worker, renderer, benchmark, SAM and DeepSeek configuration described in the [experiment README](README.md). Put the following exports in the trusted, untracked `agentic.local.sh` on each worker. Use only assigned device IDs. The example shows one device. Choose the appropriate role for each host.

```bash
export STEWARD_EGO_ENGINE=bridge
export RSI_WORKER_ROLE=robotwin
export SAM_CARDS=0
export SAM_PORT_BASE=36800
export RSI_PORT_BASE=37100
```

Use `robotwin` for RoboTwin and `kitchen` for LIBERO plus RoboCasa. The queue worker uses a block of 100 ports starting at `RSI_PORT_BASE + 100 * device` for the port and Bridge. SAM uses `SAM_PORT_BASE + device`. Protect the configuration file with `chmod 600 agentic.local.sh`. Do not set `RSI_REV` or `RSI_CASE` manually. The worker supplies those values per job.

Stage each worker once, before starting the controller. Run one lane per assigned device in separate terminals, substituting the allocated device number. Staging checks the queue for existing baseline tags. A lane starts and probes SAM as needed. Wait for a ready message or the first running job on each worker.

```bash
bash boot.sh lane.py stage
bash boot.sh lane.py 0 >lane-0.log 2>&1
```

## Start the controller

Install the `jsonschema` package into the controller's Python environment and ensure the authenticated Codex CLI is on its PATH. Verify that both SSH aliases can use noninteractive authentication and reach their isolated worker directories. The controller uses the worker's default `agentic.local.sh` through `boot.sh`. For each role, configure the alias and the absolute POSIX path to its `agentic` directory. The following example uses Bash. Set the same four variables with `$env:NAME = "value"` in PowerShell.

```bash
export RSI_ROBOTWIN_HOST=robotwin-worker
export RSI_ROBOTWIN_DIR=/srv/robotwin/steward/experiments/agentic
export RSI_KITCHEN_HOST=kitchen-worker
export RSI_KITCHEN_DIR=/srv/kitchen/steward/experiments/agentic
python -B campaign96.py
```

Optional variables are `RSI_CODEX_MODEL`, `RSI_CODEX_TIMEOUT_S` (600 by default) and `RSI_STATE_DIR` (defaults to `state/`). Use standard Python without optimization so the integrity assertions are active. The first round reads the measured baseline for LIBERO 85 and 86 and RoboCasa 37. Later rounds target observed failures and select successful tasks as regression checks. Each round compares against the same frozen baseline.

For a live dashboard run `python -B link96.py` in a separate controller terminal with the same environment. Open the generated `live.html` locally. Dispatch uses JSON over SSH. Worker logs stay on the worker. Per-round proposals, reviews, comparisons and the optional `approved.json` stay in the controller state directory.

Resume a paused campaign with the same controller command, state and worker directories after resolving the cause. Inspect the lane logs and queue state first, especially any job remaining under `active/` after a worker crash. Check for surviving processes before attempting recovery. New campaigns need new worker directories and fresh controller state. Completion writes each worker's `DRAIN` marker after the baseline is collected. Keep local state, logs, credentials, generated policies, models and run data out of version control.

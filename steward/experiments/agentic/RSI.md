# Universal RSI worker and promotion guide

Start with the [Universal RSI commands](../../rsi/README.md). The compatibility command `python -B campaign96.py` below reads environment settings directly and keeps one public control unless `RSI_CONTROL_VOTES=3` is set. The unified `evolve` command defaults to three public controls, three rounds and research mode. Use its `--worker-env` output before staging workers. Keep SSH, credentials, device IDs and policy paths local.

For three controls, the controller accepts the first three valid slots in a fixed order with up to three replacement attempts for infrastructure failures. It records the votes and the first agreeing run under `control-votes/`. Baseline votes are reused throughout the campaign. Independently scored failures count. Only the public baseline uses voting. The candidate, its symmetric retests and the terminal audit keep their original budgets. Legacy control archives cannot certify World-ICL retrieval. Use fresh workers with `--memory v0`.

For the slim Universal Lite campaign with a persistent Evolver workspace, code editing, public RGB-D replay, and independent Explorer probes, see [Research mode](RESEARCH.md).

Use the same [experiment setup](README.md) on both Linux workers and a separate Python 3.11+ controller on Linux or Windows. Each worker needs its own writable checkout and an SSH configuration alias reachable by the controller with batch mode. The two roles can share a server if they have independent directories, device allocations and port ranges. Run commands from `steward/experiments/agentic`.

## What changes during training

* Explorer runs a fresh DeepSeek session per episode. It chooses observations, writes Python and supplies the estimation, planning and motion callbacks. The Bridge can inject `helpers.py` into Python cells and `guards.py` into plugins when the submitted source references a documented `rsi_*` function. A logged reference confirms injection only.
* Evolver uses a fresh Codex CLI session to propose one change to guidance or one shared component and its guidance. The three files together have a 4,000-character budget. Functions pass an AST check and run inside the existing perception or plugin sandbox.
* Verifier coaches Evolver before spending a trial and audits the measured effect afterwards. Each review uses a separate Codex session. [Role instructions and schemas](actors96.py) and [the revision loop](roles96.py) define what each role receives.

## How the Verifier improves a proposal

| Dimension | Before a trial | After a trial |
| --- | --- | --- |
| Abstraction | Remove object and scene names. Identify the observable relation, hidden assumptions and the decision that changes. | Identify any task assumptions still present in the executed policy. |
| Transfer | Specify where the rule applies, when it should abstain, and a positive test on a different skill or platform. | Contrast gains and losses by skill and platform. Distinguish a tested decision from an unobserved trigger. |
| Effectiveness | Predict a measurable improvement in independent task success and describe what would disprove it. | Check matched trials, repeat successes and regressions. Explain limits of attribution and prescribe the next edit. |

A narrow recipe goes back to Evolver once within the same round. The Verifier identifies what to remove, a more general replacement and a test of the replacement. Evolver edits that draft and the Verifier reviews the complete change against the frozen baseline. The original proposal and its review stay separate from the `rewrite-*` records. A second narrow version remains a draft. Prohibited proposals are rejected before execution.

Before dispatch the Verifier freezes one to three distinct probes. At least one must target transfer outside the source examples, across a skill or platform. Regression probes must use measured baseline successes. Boundary probes examine cases where the rule should stay inactive. Previous findings inform the next revision without requiring every earlier trigger to recur. The [controller](campaign96.py) passes the previous proposal and structured feedback to the next round, while keeping the comparison baseline fixed.

A diagnostic `unknown` means a risk was inconclusive. It contributes no credit, penalty or veto. A diagnostic `fail` informs repair. Keep all valid port outcomes in the raw paired counts, including losses of uncertain origin. Require the same case digest, seed, engine sources, step limit and recorded calibration across the pair and the repeat. Invalid infrastructure attempts allow two retries. Missing or invalid evidence cannot stand in for a valid repeat.

The full review includes behavior summaries for each public baseline, candidate and available repeat. These include termination, step budget, false completion, command count, interventions and shared component references and decision markers when recorded. Check unchanged failures as well as new successes. A cell's recommendation alone cannot establish that Explorer followed it. Missing fields remain unknown.

## Promotion rules

The [transfer-v4 calculations](promotion96.py) use unique paired tasks. Verifier verdicts and model votes never enter the score. Compare each candidate with the same frozen controls. On every task whose binary outcome changed in either direction, run the frozen candidate once more in a fresh session. Reuse matching pilot repeats on the full panel. Do not rerun unchanged controls.

| Baseline | First candidate | Candidate repeat | Promotion points when exposed |
| --- | --- | --- | --- |
| Failure | Success | Success | +1 |
| Failure | Success | Failure | 0 |
| Success | Failure | Success | 0 |
| Success | Failure | Failure | −1 |

For a code-only change, compare the syntax trees of individual functions. Require the host to have recorded a reference to a changed function in both candidate trials or in the control (for example, a removed helper). References to unchanged functions in the same file do not qualify. Without this evidence the change earns zero points in either direction.

When the candidate changes Explorer instructions, transfer-v4 measures the delivered policy as a whole. The template and rendered prompt must both differ from the control and match across the two candidate attempts. Missing delivery evidence earns zero in either direction. New instructions can change a route before any changed code executes. Count gains and losses on those routes equally. Keep code traces for diagnosis and preserve both original checks when replaying transfer-v3.

The performance route uses three stages.

1. **Draft.** Preserve the revision and its feedback. A pilot with no new success stays here.
2. **Candidate.** Retain a provisional candidate after a new pilot success with exposure to the change. Expand only after at least one gain earns a point. Additional probes do not change the 48-task denominator.
3. **Shared.** A positive point balance on the fixed 48 tasks qualifies for independent assessment. One gain with zero losses and two gains with one loss both qualify. A tie does not. Report skill, platform and gains outside the original examples to show the scope of the evidence. When code and instructions change together, check both the exposed code and the whole policy. Apply the same repeat and exposure rules to 12 private controls once. A nonnegative private balance permits promotion. Only aggregate statistics leave the private assessment. End the campaign after that assessment or the configured round limit, whichever comes first.

The controller records the rule in `protocol.json`. Resumption and offline review preserve the recorded version. Historical `transfer-v3` additionally required net gains in at least two skill categories or platforms and a replicated gain outside all original examples.

### Verified correctness repairs

New Lite research campaigns also record `correctness = invariant-v1` alongside `transfer-v4`. Existing campaigns keep their registered protocol. The [controller checks](correctness96.py) allow a tie with zero replicated gains and zero replicated losses to advance under the following conditions.

1. Isolate a reproducible contract violation in the robot source relative to the frozen baseline. Keep instructions, helpers, guards and core rules fixed. Remove unrelated inherited edits. A change of tactics belongs on the performance route.
2. Before dispatch, Verifier independently writes the challenge, identifies an external reference for the expected result and defines an unaffected control and tolerance. The controller runs the same program twice per version in fresh CPU sandboxes on synthetic data or frozen public inputs. Each execution must return only the numeric arrays `observed`, `reference`, `control` and `control_reference` as a JSON object. The original must fail and the repair must pass. Repeats must agree exactly. Both references and the passing control must remain unchanged.
3. Verifier checks the entire change and the measurements after the pilot and again after all 48 public pairs. The controller binds each review to its inputs and the archived results. The usual repeat and exposure rules still apply. An inconclusive probe remains neutral. A reproduced loss blocks the correctness route, even if balanced by a gain.
4. The same single independent assessment on 12 private controls must have no replicated losses. The controller records `promotion_route` as `correctness` or `performance` in `approved.json`. No test or review adds task points. A verified repair with a positive performance score can still qualify under the original rules.

Keep the first-pass success counts separate from promotion points. Repeating only the candidate filters out some execution variability. It cannot establish causality or measure the baseline's own variability.

## Reuse an approved baseline

Each campaign starts with an empty policy unless `RSI_BASELINE` points to an absolute local path to a trusted previous `approved.json` on the controller **and both workers**. Use the same content on each. Set it in the controller environment and each worker's `agentic.local.sh` before staging. Only `stage=shared` with a matching digest and valid components is accepted. The worker pins a copy under `revisions/selected/base`. A running campaign never replaces its own baseline. Use fresh worker and state directories to start with another policy. A legacy campaign cannot resume under these rules.

## Check the release offline

```bash
python -B catalog96.py --check
python -B -m unittest test_rsi test_baseline
```

The catalog rebuild uses the tracked taxonomy and benchmark defaults. For an additional check use `--manifest /path/to/config/benchmark-splits.v2.json`. The tests include a synthetic three-role campaign, queue deduplication, revision feedback, inconclusive probes, partial regressions, baseline reuse and an independent scoring mismatch. They make no model, SSH, SAM or NPU calls.

For a read-only mechanical audit of a previous campaign with `pairs.csv` and its per-round JSON reports, run `python -B audit_pilots.py /path/to/run96/reports`. This reevaluates the pilot counts only. It cannot establish that an old policy would pass the new abstraction review or qualify for sharing.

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

Stage each worker once, before starting the controller. To reuse public baseline measurements across campaigns, set `RSI_CONTROL_ARCHIVE` to the absolute path of the corresponding completed worker directory on that host before staging. Keep this setting in the worker's local configuration. Select a compatible archive before examining candidate outcomes. Use the same model, sensor stack and external dependencies. The legacy logs cannot prove the exact remote model build or every external dependency. `RSI_BASELINE` selects policy code independently.

Staging freezes accepted summaries and their original run identifiers in `baseline-reuse/index.json`. It uses the first valid attempt in normal retry order, including failures. Matching controls are not queued again. Worker receipts, policy and source hashes, task selectors, recorded camera calibration and independent scores are checked. Pairing also checks the seed and step limit. The archive is never edited. The controller reads the cached measurements through the ordinary snapshot and evidence interfaces. The dashboard excludes reused frames from current NPU consumption. Candidates, extra tasks outside the fixed panel and private assessments do not inherit these controls.

Run one lane per assigned device in separate terminals, substituting the allocated device number. A lane starts and probes SAM as needed. Wait for a ready message or the first running job on each worker.

```bash
bash boot.sh lane.py stage
bash boot.sh lane.py 0 >lane-0.log 2>&1
```

### Lane recovery

Use the lane command directly. An external launcher that insists on the first port pair being free will abort before rotation can run. The lane checks both loopback ports before claiming work. It skips busy pairs within its 50 assigned pairs and checks again in the trial before startup. If all pairs are busy at claim time, work stays queued. SAM keeps its configured port. A standalone trial uses the requested pair only.

`lane-N.pid` identifies the Linux supervisor holding the card lock and `lane-N.worker.pid` identifies its executor. After an executor exits unexpectedly the supervisor waits for any running trial to finish, cleans up its descendants and preserves any saved report. A missing report becomes an infrastructure error eligible for the ordinary two controller retries. The supervisor restarts the executor up to `RSI_LANE_RESTARTS` times in succession (default 3, range 0–20), with an increasing delay. A completed episode without an infrastructure error resets this counter. Creating `DRAIN` prevents new claims and restarts.

If the supervisor itself exits, check the lane log, active jobs and live processes before relaunching the allocated lane. The controller reports `lost_lanes` and stops collection after 180 seconds if all registered supervisors needed for a pending role are gone and that role has no live trial. Resume with the same state after recovery.

### Optional second worker on one NPU

When memory permits, run `bash boot.sh lane.py 0 --secondary 26000 >>lane-0-extra.log 2>&1` in another process after the primary on device 0 is ready. Provide an unused base such that each 100-port block is separate from every role, the primary and SAM. Each secondary owns its own supervisor, log, lock, process markers and claim IDs. It shares the primary’s SAM service and never starts or stops it. The default secondary renderer limit is 0.25, configurable with `RSI_SECONDARY_MEMORY_FRACTION`. A `DRAIN-0-extra` marker drains only that secondary after its current trial. A global `DRAIN` ends both workers. Track the secondary PID separately from primary lane health and check memory and service queueing before adding concurrency.

## Start the controller

Install the `jsonschema` package into the controller's Python environment and ensure the authenticated Codex CLI is on its PATH. Verify that both SSH aliases can use noninteractive authentication and reach their isolated worker directories. The controller uses the worker's default `agentic.local.sh` through `boot.sh`. For each role, configure the alias and the absolute POSIX path to its `agentic` directory. The following example uses Bash. Set the same four variables with `$env:NAME = "value"` in PowerShell.

```bash
export RSI_ROBOTWIN_HOST=robotwin-worker
export RSI_ROBOTWIN_DIR=/srv/robotwin/steward/experiments/agentic
export RSI_KITCHEN_HOST=kitchen-worker
export RSI_KITCHEN_DIR=/srv/kitchen/steward/experiments/agentic
python -B campaign96.py
```

Optional variables are `RSI_CODEX_MODEL`, `RSI_CODEX_TIMEOUT_S` (600 by default) and `RSI_STATE_DIR` (defaults to `state/`). Use standard Python without optimization so the integrity assertions are active. The controller measures the 48-task baseline once before choosing the failure to improve and successful controls. Every subsequent draft compares against that same baseline. Per-round `draft`, `candidate`, `transfer` and `decision` files record how far each version advanced. Only a shared policy creates `approved.json`.

For a live dashboard run `python -B link96.py` in a separate controller terminal with the same environment. Open the generated `live.html` locally. Dispatch uses JSON over SSH. Worker logs stay on the worker. Per-round proposals, reviews, comparisons and the optional `approved.json` stay in the controller state directory.

Resume a paused campaign with the same controller command, state and worker directories after resolving the cause. Inspect the lane logs and queue state first, especially any job remaining under `active/` after a worker crash. Check for surviving processes before attempting recovery. New campaigns need new worker directories and fresh controller state. Completion writes each worker's `DRAIN` marker after the baseline is collected. Keep local state, logs, credentials, generated policies, models and run data out of version control.

# Four-role dataset round

English | [中文](README.zh.md)

## Run a multi-round experiment

From the repository root, use the Steward Python environment with `steward-rsi` installed. Start with [the iteration plan](../iteration.example.toml) and set the Advisor in `steward/rsi/rsi.toml`. The example uses two seeds and a [scored subset of the existing splits](../iteration-scenes.json), with 10 training, 8 validation and 3 test scenarios.

```sh
python -m steward_rsi --config steward/rsi/rsi.toml iterate --plan steward/rsi/iteration.example.toml --dry-run
```

Remove `--dry-run` to start the experiment. Repeat the same command after interruption to resume from `state.json` and completed round artifacts. Incomplete attempts still consume budget. Use a new output directory for a changed plan. Git references such as `HEAD` are resolved to a full commit when loading the plan. Use the original full hash when changing branches before a resume.

| Stage | What runs |
| --- | --- |
| Explorer | Run the training split on the accepted baseline and collect World checks and session references. |
| Verifier | Start from a failed training check, then vary robot start position or approved distractors. Exercise both seeds. Contradictory holding requirements form a certified impossible probe. A pass freezes the experiment. An unsupported hypothesis remains `UNKNOWN`. |
| Creator | Build a variant with fewer objects and require the same World check to fail across seeds before involving Evolver. A shared check supplies observable reproduction evidence. |
| Evolver | Select editable source windows from the shipped allowlist using training evidence, or use operator-specified `edit_sources`. Retain candidate commits under local RSI refs. Duplicate trees and oversized changes exit the round before regression runs. |
| Promotion | Run paired training and validation jobs on each seed, and require the candidate to pass both generated probes. Check the code diff and increases in observed tool calls for scenarios both versions pass. Run the test split only for candidates that reach promotion, with a separate `max_test_checks` budget. |

The accepted commit in `state.json` becomes the next round's baseline. The working branch stays in place. Rejected candidates and training findings remain available for review. Advisor prompts receive training evidence and recent training findings. Validation and test outcomes stay in local artifacts. An atomic checkpoint and an OS lock protect the experiment state. Budget exhaustion, repeated rounds without promotion, and certified impossible successes stop the experiment.

The native evaluator freezes a copy of the World source and starting Ego profile, selects each commit's Python Ego code for its own process, and builds separate Harness dependencies and profiles when the DSH tree changes. Native execution is for a trusted local environment. For hard isolation, set `evaluator` to an operator-owned command array with an absolute executable. The runner appends a request JSON path and a result JSON path. The evaluator receives `commit`, `seed`, `timeoutS`, `workers`, `splits` and `variants`, and returns a Steward batch summary with the requested commit and `toolCalls` on scored rows. The external evaluator owns containment of candidate code, the trusted World, and result storage.

## Run one round from recorded evidence

Run `collaborate` from the Git repository root with the `summary.json` from a training-only `steward batch --splits train` run. Explorer imports the recorded outcomes and retains session IDs and output locations when present. Verifier selects one scored failure and proposes a harder task and world variant. Creator describes a minimal reproducer with an observable check for the same failure mechanism. Evolver proposes one change in reuse → compose → repair → generalize → create order and estimates its effect on Skill, Harness, and plan complexity.

```sh
python -m steward_rsi --config steward/rsi/rsi.toml collaborate --summary <summary.json> --baseline-commit <full-git-hash> --use-advisor --out round.json
```

Add repeatable `--source` arguments for tracked Skill or Harness files at the baseline commit. Use `--trace-digests` to supply a JSON object that maps training scene IDs to summaries of actions and state changes. This mode sends the selected source and training evidence to the configured advisor in at most three requests. Input length and output tokens are bounded per request by `--max-input-chars` and `--max-tokens`, and request time comes from the provider config. For local replay, replace `--use-advisor` with `--responses <file.json>`, a JSON object keyed by `verifier`, `creator`, and `evolver` containing the corresponding role outputs.

Verifier proposals start as `UNKNOWN`. An impossible hypothesis pauses the round pending solvability evidence. For a known impossible case, pass a trusted JSON object with `--impossible-evidence`. Each key is a training scene ID and each value provides `variable`, `minimum`, `maximum`, and `reference`. The verifier checks whether the two bounds on the same variable contradict each other. The author of the evidence is responsible for deriving the bounds from the specified scene. A scored success on a certified impossible case freezes the round or gate.

## Evolver code edits

Pass `--apply-edits` to `collaborate` and select one or more writable files with `--edit-source`. The example permits one text replacement within lines 1 through 60 of `pose_ekf.py`. Omit the line range to select a whole source file.

```sh
python -m steward_rsi --config steward/rsi/rsi.toml collaborate --summary <summary.json> --baseline-commit <full-git-hash> --use-advisor --apply-edits --edit-source steward/src/steward/ego/pose_ekf.py@1:60 --out round.json
```

| Area | Writable examples |
| --- | --- |
| ES (Ego-State) | Robot pose fusion, grasp identity, session observation and memory |
| EH (Ego Runtime behavior policy) | Motion recovery, navigation escape, observation timeouts and reflection policy |
| Skill | Grasping, placement, assembly and wiping skills and selected planning and execution modules |
| Harness | Existing TypeScript reflection and continuation source under `dsh-ego-reflection/src/` |

Paths must match both the round selection and the [source allowlist](../src/steward_rsi/candidate.py). The World simulator, scenes and assets, Observer, scorer, dataset, tests, and RSI code are read-only. Shared robot and World code such as `scene/`, `estimator.py` and calibration is also read-only. The Ego API, tool execution entry points, safety plugin and Harness permissions are protected.

Evolver submits text replacements through a tool-free model request. The runner checks replacement positions, Python syntax and the complete Git diff, then builds a candidate from the baseline in a private Git index. Each file must be existing regular source and can contain one replacement. `candidate.commit` in `round.json` records the commit, retained by a local ref under `refs/steward-rsi/candidates/`. The current branch, checkout and index remain intact. This step creates the candidate. Review and run the resulting code in a separate evaluation environment.

## A/B evaluation

Run [Steward A/B](../../README.md) on the baseline and candidate using the same seed, timeout, and Ego profile as the training run. Select the full training and held-out validation splits from the same trusted manifest. Use a manifest in which every selected scene has a World goal score.

```sh
python -m steward_rsi gate --round round.json --report <report.json> --manifest <scene-splits.json> --candidate-commit <full-git-hash> --out decision.json
```

The gate reads validation results locally. Review eligibility requires the original failure to pass, at least one held-out failure to pass, no losses of prior passes or new violations, and scored results for both commits on every selected scene. The gate applies the same source allowlist and checks the candidate hash when the round created one. Results of `blocked` and `frozen` exit with code 2.

The operator materializes task variants and minimal reproducers. `eligible_for_review` records the automatic checks passed and leaves merging to the operator. The existing A/B runner requires matching `steward/dsh` trees. It evaluates Python changes with the installed Harness. Candidates that edit Harness source require a separate build and evaluation. Use new output filenames for each run.

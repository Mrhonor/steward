# Python perception in the Ego Harness

The native `ego_run_python` tool acquires an RGB-D sample on the shared Ego Runtime and runs an agent-authored Python program. The normal Ego bundle registers the tool when the runtime advertises `perceptionPython` on `GET /ego/control`. Existing prediction receipts and skill execution control robot motion.

## Install the worker

From the `steward/` project, build the CPU worker image on the Linux host running the Ego Runtime. Its Docker daemon must be accessible to that process.

```sh
docker build -t steward-perception-python:1 docker/perception-python
(cd dsh && pnpm run build)
```

Set `STEWARD_PERCEPTION_PYTHON_IMAGE` before starting Steward to use another local tag. For a local SAM deployment, set `STEWARD_PERCEPTION_SERVICES` to a services TOML with the same schema as `config/perception-services.toml`. The `phase1-sam` RGB-D pipeline uses the configured SAM service. An unavailable SAM request returns an error.

## Measured geometry in correction mode

The non-assembly correction runtime defaults to `STEWARD_RGBD_ESTIMATOR=measured`.
Read `rgbdEstimator` on the control endpoint. Set the environment variable to `classic`
before starting a session to compare against the previous estimator. Python-only
and the assembly profile retain their previous observation paths.

The map still handles large surfaces. Below the existing small-object threshold
(0.30 m horizontal extent), use only the latest uncut measured volume. The visible
box may be a partial surface. No category prototype fills in the other side.
Two increasing capture times must agree on a clear detector label. An ambiguous
or missing label stays unknown. Optional plugins may supply additional priors.
Python-owned fields take precedence, and the usual conflict and release checks apply.

Read `geometrySource` and `needsPythonBeforePick` on objects. If an unlabeled
or overlapping patch needs review, use RGB-D to measure the intended target
and submit both `center_m` and `size_m` for its ID via `ego_updates`, or
create a separate, consistently keyed Python object. Gripper occupancy does
not confirm identity. The intended label remains available as `preGraspLabel`.
For ambiguous pickups, inspect a fresh observation of the gripper and source
area and update the held ID's `label` and `size_m` before placement.
That update records a model estimate, not a verified physical identity.
The `place` parameter `on` takes a support ID and accepts an `offset`.
The parameter `at` explicitly selects the floor.

## RGB-D identities and optional policies

The native RGB-D pipeline uses three states. A state describes association evidence, not confidence in the class, shape, pose or grasp. Read the per-field evidence separately.

| State | What the model can do | Default transition |
| --- | --- | --- |
| Candidate | Inspect a private `c:` token, center and size. Request another exposure. | Two accepted box fusions at distinct, increasing sensor times promote it. An unresolved candidate expires after eight missed sensor instants. The pending pool holds at most 96 entries. |
| Confirmed | Use the `e:` ID for prediction, subject to the field, grasp and action checks. | Strong evidence of absence or 60 missed sensor instants moves an unprotected track to Lost. Contents inside a drawer are exempt from the inactivity timeout. |
| Lost | Inspect the last position as a search hint. Acquire new evidence before planning. | Two fresh observations and an unambiguous two-way spatial and size match recover the ID with fresh geometry. An ambiguous match waits. History expires after 240 sensor instants or eviction from the 128-entry pool. |

One pair of synchronized cameras counts once for promotion. New instants at an unchanged viewpoint can confirm a repeatable detection but cannot establish an unseen surface. Invisible objects can leave the active set. A merge backed by shared geometry can still retire a duplicate. Use a new prediction after reacquisition. Reusing an ID never authorizes a stale movement.

Held, carried, pinned, action-protected and Python-owned objects stay outside optional cleanup. Explicit Python commits and structured non-RGB-D detections have their own admission paths. An explicit Python commit can supersede a pending candidate. Native policy selection cannot disable the identity checks. Episode resets clear the selection and the pending and lost pools.

In correction mode, start with `ego_plugin_status` and read `catalog`, `native`, `revision` and `lifecycle`. Use `ego_estimator_inspect` for recent events, candidate and lost examples. Python receives `track_lifecycle_json` beside `ego_objects_json` in the observation archive. The pure Python control receives neither field. The lifecycle detail lists at most 32 entries per pool and 16 recent events. Use the total counts to check for truncation.

The core starts with the optional passes disabled. Select only the assumptions the scene supports. Use `furniture` for cabinet and surface boundaries, `tableware` for vessel and rim fitting, and `household` for drawer contents and household object priors. The model selects a complete set. The host runs selected passes in catalog order on subsequent updates. The selection shares a revision with the sandboxed Python hook. It rejects stale revisions, unknown module names and edits during motion. A change invalidates old predictions. Disabling a pass stops future changes without undoing earlier measurements.

For example, if the status revision is 3, call `ego_plugin_select` with the following arguments.

```json
{"names":["tableware"],"revision":3}
```

Use the returned revision on the next edit. Passing `names=[]` restores the core and leaves any installed Python hook active. `active` reports the sandboxed hook only. Read `native` to identify active built-in policies. Built-ins are imported from a fixed allowlist. Code written during a task still runs in the isolated worker.

## Runtime estimator plugins

Set `STEWARD_PYTHON_BELIEF_MODE=correct-egostate` before starting the robot and rebuild `dsh` after a source change. The correction runtime advertises `estimatorPlugins` on `GET /ego/control`. The default and pure Python profiles do not register these operations. A robot starts without a plugin. An installed bundle processes subsequent native RGB-D exposures automatically, without a model request per frame.

Use `ego_estimator_inspect` to read recent removals, detections, candidate pairs, field ownership and hook signatures. Use `ego_plugin_status` for the revision, active hooks, counters, recent latency and the last error. All operations share `POST /ego/estimator/plugin` with `action` set to `inspect`, `status`, `select`, `test`, `install`, `update`, `rollback` or `remove`.

1. Send `name` and `source` to `ego_plugin_test`. A temporary worker replays the last four captured inputs in order. Set `frames` to 1–8 to change this range. The preview reports proposals against saved candidate lists. It does not feed revised estimates into subsequent frames.
2. Use `ego_plugin_install` with the same source and name, or `ego_plugin_update` to replace that named bundle. Supply the last observed `revision` to reject a stale edit. Installation and updates repeat validation on available frames and start with empty memory. Before the first exposure only module loading can be checked.
3. Inspect counters, actual linked IDs and raw evidence. Compare missed detections as well as track churn. A lower deletion count can also mean that real objects were missed.
4. Use `ego_plugin_rollback` with the current name to restore the previous code and a fresh worker, or `ego_plugin_remove` to unload it. These operations change future perception. They do not undo the physical scene, past map changes or explicit Python corrections. Wait for active skills to finish before editing. Predict again after every revision.

### Example

One bundle can define several hooks and share memory between them. The following experiment asks for a second independent exposure of a small candidate near the same position. A spatial bin can merge adjacent objects or miss a moving object. Test it on the current views before use.

```python
def on_track_create(ctx, d):
    if max(d["size_m"]) > 0.30:
        return True
    first = ctx["state"].setdefault("first", {})
    key = tuple(np.rint(np.array(d["center_m"]) / 0.03).astype(int))
    stamp = ctx["stamp"]
    if key not in first or stamp - first[key] > 2:
        first[key] = stamp
    return stamp > first[key]
```

### Callback inputs and results

Each callback receives a worker-local dictionary `ctx`. It contains `stamp`, `camera`, `fresh` (a new timestamp for this camera), `state`, `rgb`, `depth_mm`, `K`, `T_odom_camera`, `detections`, `tracks` by ID, `pairs` as [cost, detection index, ID] and `events`. Images have a maximum side of 320 pixels and matching intrinsics. A detection includes `index`, `scores`, `center_m`, `size_m`, `yaw_deg`, `border`, `deferred` and up to 128 map-frame points in meters. NumPy is available as `np`. Use `ego_run_python` for original-resolution inputs and SAM masks.

| Callback | Permitted proposal |
|---|---|
| `on_frame(ctx)` | Update worker memory and optionally return a short note. |
| `on_detection(ctx, d)` | Return `False` to skip a detection. |
| `on_association(ctx, d, track, cost)` | Add a number from −1 to 1 to a native candidate cost. Lower costs win the native one-to-one assignment. |
| `on_track_create(ctx, d)` | Return `False` to defer an unmatched region before allocating a permanent ID. Native admission checks still apply. |
| `on_measurement(ctx, d, track_or_none)` | Return a dictionary of `center_m`, `size_m` or `yaw_deg`. Component changes must stay within 20 mm and axis changes within 15°. A conflicting fused box, failed ingestion, held, carried, pinned or program-managed track prevents application. |
| `on_merge(ctx)` | Return pairs of current track IDs or integer detection indices to keep separate for this frame during duplicate, surface, same-place and same-spot merges. |
| `on_grasp(ctx, event)`, `on_review(ctx, event)` | Read completed pick outcomes and required reviews at the next exposure. Return a note of up to 512 characters. Only the explicit review path can close a ticket. |

Omit unused callbacks or return `None` for native behavior. The host checks a complete proposal before applying any part. Raw measurements, gripper identity verification, motion and risk checks stay under runtime control. Use `ego_run_python` to update protected fields.

A persistent container uses the sensor worker image with no host filesystem mount or network. Source and replies are limited to 64 KiB each. A failed preview leaves the live bundle unchanged. A live callback error, invalid response or 250 ms exchange timeout disables the bundle and resumes native processing for that frame. Check `last_error` and update or roll back. Sensor mode changes, episode resets and shutdown discard the program and memory. The runtime records code, image digest, revisions and decisions in `estimator-plugins.jsonl` inside its output directory.

### Verification

Run `STEWARD_TEST_PLUGIN_DOCKER=1 pytest -q tests/test_estimator_plugins.py` for worker isolation, callbacks, timeout recovery and lifecycle checks. To exercise all seven tools through the built Harness and a local Ego API, set `STEWARD_PLUGIN_REPLAY` to a saved programs directory with `*/data/f0.npz` samples and run `pytest -s tests/test_estimator_plugin_replay.py`. The comparison uses calibrated recorded views and saved SAM masks. It omits body masking because the archive has no joint history. Compare final live tracks along with removals. The check measures plugin operation only, without robot actions or model calls.

## Use a cell

Call `ego_run_python` with a Python string in `source`. Optional arguments are `camera`, `sam`, and `previous`. The primary RGB-D camera is the default. The following example computes a median distance for every segmented region when called with `sam=true`.

```python
import numpy as np

f = np.load(DATA / "f0.npz", allow_pickle=False)
depth, ids = f["depth_mm"], f["sam_mask"]
result = {}
for segment in np.unique(ids[ids > 0]):
    depths = depth[(ids == segment) & (depth > 0)]
    if depths.size:
        result[str(segment)] = {"median_mm": float(np.median(depths)), "pixels": int(depths.size)}
view = f["rgb"].copy()
view[ids > 0] = (view[ids > 0] // 2) + np.array([0, 100, 0], dtype=np.uint8)
```

Each sample contains `rgb` (RGB uint8), `depth_mm` (axial depth, zero is invalid), `K`, `camera`, `stamp` (world seconds), and `T_odom_camera`. This 4×4 matrix maps OpenCV camera coordinates (right, down, forward, metres) into robot odometry using that frame's encoders and odometry. With SAM enabled, `sam_mask` has per-image instance IDs and `labels_json` maps ID strings to category scores. A segment ID can change on the next image.

Each call returns a fresh `frame_id`. To reprocess a previous image, pass its ID in `previous` and read `f1.npz`. Up to four prior images can be supplied in order. The newest 48 handles for this robot episode are addressable. Python globals are fresh per call. Set `result` to finite JSON data and `view` to a PIL image or RGB array to attach the rendered image to the tool response. A failed program returns its error and input frame ID for correction.

Workers have 60 seconds, two CPUs, 1.5 GiB memory, no network, and a read-only mount of the submitted program and selected public samples. The host saves the source, arrays, SHA-256 manifest, results, errors and diagnostic images under the Ego output directory's `perception-python/`. To reproduce a cell with its recorded image digest on an operator machine:

```python
from steward.ego.python_worker import replay_code

result = replay_code("/path/to/perception-python/obs_...")
```

## Using Python measurements in native planning

Set `STEWARD_PYTHON_BELIEF_MODE` before starting the shared Ego Runtime to run one of the object-estimation policies. An unset variable preserves the normal read-only Python cell. In both policies the model-facing tools are the robot state, Python perception, motion prediction, skill execution and status, stop, and problem reporting.

- `python-only` runs body feedback and odometry. The periodic object detector and the skill's automatic fresh-look detector are bypassed. The model-facing state summary contains body and skill status. Python receives sensor arrays, calibration and optional same-frame SAM, with no native object list. Native motion planning uses the tracks its Python has created.
- `correct-egostate` keeps native object perception. In each cell, `json.loads(str(f["ego_objects_json"]))` returns a snapshot of the currently estimated tracks at the estimator's own `belief_stamp`. Their positions, sizes and IDs can be compared with a program's sensor measurements. Fusion continues after a correction.

Set `result["ego_updates"]` to a list of measured tracks. Supply a stable `key`, `label`, `center_m` and `size_m` for a new object. To correct an existing track supply its `id` and the fields to change. The axes for the center are the odometry axes in metres. Dimensions are local box extents in metres. Values can include `yaw_deg`, `sigma_m`, `confidence`, and a list of affordances. Held status and robot joint readings continue to come from the robot. Use the IDs returned under `writes` in `ego_predict`. A rejected batch commits no tracks.

## Correct a track and return it to native fusion

In `correct-egostate`, use the same `id` or `key` across cells. A partial measurement changes only the submitted fields. The object keeps its ID across native visual pruning and duplicate removal. Each entry under `correction.fields` records its value, frame, sensor time, revision and current assessment. The program's confidence is a claim. A new track starts with at most 0.5 existence. Native geometry remains available as separate evidence.

Read `supported` for fields with sufficient current evidence. Other values are planning estimates. `categoryVoteShare` reports the classifier vote fraction. `categoryConfidence` is null because no calibrated probability is available. `self.gripperHolding` is the occupancy signal. `self.holding` names the proposed load and `self.holdingIdentityVerified` reports whether the binding has independent verification.

New complete RGB-D observations can corroborate or dispute a correction. Two disagreements from the same detector and camera at distinct sensor times within the freshness window flag a conflict. The comparison uses 20 mm for center and extent, sensor scores for category, and undirected axes for elongated boxes. A border cut or invalid depth cannot confirm a correction. A held pose follows the gripper. Grasp and release retire the earlier center, yaw and positional precision while preserving corrected dimensions and labels.

Check `correction.requiresRemeasurement` before manipulation. A disputed field with persistent conflict, an absent or stale corrected center, or motion without a new pose blocks actions that depend on that object. Center freshness lasts ten simulation seconds from the write, latest corroboration or a qualifying live depth check. Run `ego_run_python` on the current frame, update the affected fields and predict again. A changed revision invalidates a previous receipt. Keep observations within the current episode and wait for an active skill to finish before editing.

### Recheck a recurring disagreement

If the same source repeatedly disagrees, use a second view of the object and write the measured field again under the same ID or key. The host checks the calibrated depth in both primary frames. It requires distinct frame IDs, increasing sensor times within ten seconds, and at least 20 mm of camera translation. It looks for twelve or more depth points spread over at least two axes of the proposed box. Repeated writes from a paused camera cannot establish a preference.

The host compares two consistent native proposals with two consistent program estimates. The repeat tolerance is 10 mm per coordinate for positions and dimensions, 10 degrees modulo a half turn for elongated axes, and exact agreement for labels. The program and sensor may still disagree with each other. The host marks the corrected field as `python_preferred` when both independent views support the check. This status leaves the field uncertain. Depth in the box alone cannot prove its identity or validate the full shape.

Read `correction.fields` for the source, reference value, evidence frame IDs and count of suppressed discrepancies. A source with `veto` set to zero can keep reporting the same discrepancy without blocking the action. The preference applies to one field of one track in this episode. The reference stays fixed. A changed proposal, another camera or a different field undergoes the usual checks. A recurrent biased center can refresh pose age only with fresh depth points in the corrected box. Motion, observed absence and failed actions clear the affected preferences. A field conflict by itself does not open a second controller review ticket.

### End a correction

Use one of these records in `ego_updates` to end an idle correction.

- `{"key":"corrected","op":"release"}` returns an edited native track to fusion. The last geometry remains a proposal until new evidence arrives.
- `{"key":"part","op":"retire"}` removes a Python-created track and frees its key. A later creation gets a new ID.

The runtime rejects a stale revision, a duplicate key or an invalid batch before publishing any objects. It stores per-episode changes in `python-object-writes.jsonl` and records the planner's target geometry in `python-planner-inputs.jsonl`. See [the correction tests](../tests/test_corrections.py) for the overlap, transport, disagreement and handoff cases.

## What the estimator knows about each field

Each object in the ordinary `ego_state` summary has `fieldTrust` for identity, category, center, dimensions, heading and affordances. A field is `supported` when the available measurements satisfy its evidence and precision criteria, `uncertain` when there is an estimate with insufficient or ambiguous support, and `unknown` when the relevant quantity or correspondence is unavailable. The estimator retains recent RGB-D measurements with their acquisition time, camera, depth completeness, measured extents and available category scores. Supporting multiple measurements requires distinct fresh acquisition times. Replaying a paused frame or reusing pre-release geometry cannot satisfy that criterion. These assessments are conditional on the tracked object and the stated tolerances. Their empirical error rates require held-out evaluation.

Call `ego_state({"entity":"e:19","position_tolerance_mm":5})` to inspect the field evidence for a precision grasp. Optional `size_tolerance_mm` and `max_age_s` apply to the same query. The defaults are 20 mm for center and size and 10 seconds for evidence age. Each field includes a reason, source, timestamp when available, and its own uncertainty representation. Examples include position standard deviations, measured box extent ranges and orientation symmetry. A field's last Python write includes the sensor frame and time. A label correction preserves the native category votes and geometry observation age. The full per-field evidence on the current tracks is also in `ego_objects_json` in the correction mode's Python cell.

The focused reply lists possible nearby track correspondences, different category votes, representative position shifts, size variation from visible measured extents, and alternative headings supported by the estimated symmetry. Identity can remain unknown when two labels agree. A precise square footprint may still have four possible directed headings. A high confidence supplied by Python does not independently confirm a label or dimension. The pure Python condition keeps the native object lists and focused replies hidden.

In `correct-egostate`, `ego_predict` includes `beliefForecast`. An isolated copy of ESim evaluates the same skill and goal under at most ten single-track variations. A critical result identifies which field changes feasibility, risk admission or planned motion beyond a controller tolerance. A stable result covers every listed alternative. An unknown result describes missing coverage, unavailable skills or a difference between the isolated nominal plan and the actual receipt. Task semantics such as the correct picture slot remain outside a geometric motion forecast. The forecast is diagnostic and issues no motion or executable receipts.

To repeat a working visual check, pass the returned `program_id` to `ego_run_python` as `reuse`, in place of `source`. Select `camera` and `previous` as for a new cell. Each execution acquires a fresh primary input and saves outputs separately. The runtime keeps up to 48 successful programs for the episode and displays the eight most recently used in `recent_programs`. A model can switch cameras, compare retained frames and rerun a known check before writing new code.

## When motion requires a Python review

Both Python belief modes use controller outcomes and prediction receipts to decide when the agent must check its perception. A failed skill or a contradicted postcondition opens a review immediately. Two matching rejected predictions in the last six predictions also open a review. The same rule applies separately to two stopped or unverified executions in the last six completed actions. A single unverified release can occur even on a successful placement. The comparison uses the skill, requested parameters and resolved target. Repeated placements require an identifiable load and destination. The detector uses public robot feedback and has no access to task scores or simulator identities.

`ego_state.actionReview` identifies the affected action. An active review blocks manipulation at prediction and at execution, including receipts that were feasible before the incident. Stop and observation remain available. The agent may navigate for another view when navigation itself is not under review. A look-around suppresses internal drawer visits while review is pending.

Use `ego_run_python` to inspect the identified object or destination in the fresh `f0.npz`. Read the ticket with `json.loads(str(f["action_review_json"]))`. Include the following fields in `result["action_review"]`.

| Field | Expected value |
| --- | --- |
| `id` | Current ticket ID |
| `verdict` | `confirmed`, `corrected`, or `inconclusive` |
| `finding` | The agent's interpretation of the measurement and its consequence for the next action |
| `roi` | Integer pixel bounds `[x0,y0,x1,y1]` in the current image, exclusive of the upper bounds |
| `depth_median_mm` or `rgb_mean` | Median over positive ROI depth values, or the three ROI channel means. Every supplied statistic must match the host's recomputation within 0.5 raw units. |

The agent chooses the diagnostic and ROI and can reuse working code. It can include `ego_updates` in the same result when it needs to correct native tracks. A failed measurement or object transaction leaves the ticket open. An inconclusive finding keeps manipulation on hold. A confirmed or corrected finding closes the ticket and requires a new prediction before motion. Another physical anomaly during a cell invalidates that cell's review even if simulation time is paused. Normal cells without a review result can supply information while the ticket stays open.

`python-action-reviews.jsonl` records the trigger, the action receipts, and accepted or inconclusive findings with their input frame IDs. Each cell also retains its program, inputs and result or rejection under `perception-python/`. Pixel checks can validate a reported statistic. Their ability to identify the correct physical object depends on the agent's choice of region and interpretation.

## Minimal object tracking for agent-written perception

Set both STEWARD_PYTHON_BELIEF_MODE=python-only and STEWARD_RGBD_ESTIMATOR=tracks.
The runtime advertises rgbdEstimator=tracks. Ordinary Python-only and correction
runs keep their existing behavior. Automatic object perception, plugin updates,
proximity matching, eviction and merging are off. SAM runs on explicit request.
The agent is responsible for associating its own RGB-D observations over time.

Read json.loads(str(f["program_tracks_json"])) from the current f0.npz. It is
empty at startup. Publish result["ego_updates"] as usual. New rows require
key, label, center_m and size_m. Reuse the key or returned id to update.
Send {"op":"lost","key":"part"} to exclude a record from planning while
preserving its ID. Publish a fresh center_m to reacquire it. Use op retire
to permanently remove a record. IDs are never recycled within a run.
A transaction fails as a whole for stale revisions or invalid edits.
New estimates invalidate outstanding plans that depend on them.
The last reported geometry is a hypothesis. Held indicates unverified
gripper occupancy. Predicted poses after transport need fresh observations.
Body feedback owns a held pose. Release before replacing it or retiring it.
Writes and snapshots expose the effective planner affordances. Explicit lists
replace defaults. Use the exact tokens support-surface, receptacle, graspable
or pourable as appropriate. An empty list disables all. Set affordances=None
on the same ID to restore its defaults without changing geometry or identity.
Records do not expire automatically. Mark missing objects lost explicitly.

### Motion with program tracks

In the non-assembly profile, the combination `STEWARD_PYTHON_BELIEF_MODE=python-only` and `STEWARD_RGBD_ESTIMATOR=tracks` selects the measured pick, ordinary surface placement and navigation feedback path. The runtime advertises `motionPolicy` in the summary. Explicit floor, insertion, flipping, container, alignment and specialized assembly operations keep their own planners. The controller receives only the published geometry and the robot's body feedback.

A measurement describes the physical object. `center_m`, `size_m`, `yaw_deg` and `sigma_m` can appear flat or under `measurement_geometry`. Give each field once. The optional `grasp_offset_m` is an XY displacement in the object's axes in metres. Its origin is the measured centre. A point outside the footprint is rejected. The optional `navigation_geometry` reserves a separate volume for base routing. Its footprint gives full lengths in the same local axes and shares the object's XY centre. The two heights are absolute metres in the measurement frame. A raised, non-graspable support reserves its full footprint down to the floor by default. The measured top remains the manipulation surface. An explicit envelope can describe a differently sized base. Existing visible low obstacles still participate in collision checks. Use `None` to reset either override.

```python
result = {"ego_updates": [
    dict(key="workspace", label="panel", affordances=["support-surface"],
         measurement_geometry=dict(center_m=[0.63, 0.0, 0.735], size_m=[0.9, 0.5, 0.03],
                                   sigma_m=0.003, yaw_deg=0.0),
         navigation_geometry=dict(footprint=[1.0, 0.55], occupied_height=[0.0, 0.75])),
    dict(key="part", label="part", affordances=["graspable"],
         center_m=[0.58, 0.0, 0.754], size_m=[0.058, 0.058, 0.008],
         sigma_m=0.003, grasp_offset_m=[0.005, 0.0]),
]}
```

Predict again after any update or completed action. Each pick permits one closure at the approved point. The XY tolerance is capped at 20 mm and a quarter of the smaller measured side. The pick also respects the distance to the edge and competing grasp candidates. Missing targets, excessive errors and misses stop execution. Successful contact leaves identity unverified. For surface placement, `on` selects a measured support and `offset` gives the requested XY in its axes. Omit the offset to let the planner choose a free spot. An explicit conflicting or overhanging spot fails. A pre-release gripper error outside tolerance keeps the load in hand.

Read `job.postcondition` or `summary.lastMotion` for the action outcome. In the next Python cell use `json.loads(str(f["last_motion_json"]))` with the current frame. Navigation residuals are odometry estimates. Gripper residuals are computed from odometry and encoders. A completed release leaves the object at a predicted pose. Publish a fresh `center_m` for the same key or ID to receive `writes[].placement_check` with expected and measured XY, error in metres and the tolerance. If `requires_measurement` is true, measure before targeting that object again. Follow any pending `actionReview` instructions. The run directory stores controller reports in `python-motion-feedback.jsonl` and remeasurement checks in `python-object-writes.jsonl`.

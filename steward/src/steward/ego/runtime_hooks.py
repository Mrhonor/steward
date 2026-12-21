"""Episode-local Python extensions. Only the host can approve and command motion."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import math
import threading

import numpy as np

from steward.ego.motion_errors import SkillStopped
from steward.ego.planner import Box2D, astar, path_clearance

HOOKS = {"on_estimate", "on_plan", "on_motion"}
API = (
    "Optional Python hooks in one bundle, all sharing ctx['state']. ctx includes stamp, fresh, rgb, "
    "depth_mm, K, T_odom_camera, robot, skill, params, world, history, execution, remaining_path. "
    "skill is the top-level request. Even place, pick, drawer and assembly skills may drive, "
    "turn, dock and retreat with a load. Monitor every skill, including the swept load, not just base XY. "
    "At prediction execution is empty. During motion execution has stamp (sim s), stage, base_motion "
    "(turn, translate or unknown), job, started, replans, auto_replan and sweep_known. "
    "target_xy (base XY in odometry m) and target_yaw (rad) are current primitive goals when present. "
    "Stages may include approach, dock, align, place, release and retreat. These are sampled intents, "
    "never proof of actual movement, stillness or success. Compare robot.odometry across samples. "
    "remaining_path begins at the base and covers only the current drive or translation. "
    "Use sweep_m only when sweep_known is true. Automatic obstacle checks on the remaining path "
    "and automatic replanning are navigate-only. For other skills pause or request_agent if unsafe. "
    "Preview uses a synthetic navigate request (execution.preview), not a live route test. "
    "on_estimate(ctx) returns {'obstacles': [[x,y,width,height], ...]} in odometry XY metres, "
    "a complete extra footprint layer for this sample. Return {} to keep for up to 0.6 sim seconds. "
    "Optional note (string up to 240 characters) is visible in the runtime report. "
    "Store arbitrary additional estimates inside ctx['state']. Skip double-counting if not fresh. "
    "on_plan(ctx) may return {'reject': reason}, {'via': [[x,y], ...]} for navigation, "
    "{'top_grasp': True} for pick or {'offset': [dx,dy], 'yaw': radians} for place. "
    "on_motion(ctx) returns {'action': 'continue'|'pause'|'request_agent'|'slow_down'|'replan'|"
    "'update_target', 'reason': str}. slow_down has scale 0.25..1 on base translation. "
    "update_target requires target_xy within 0.20m of the original navigation goal. "
    "Pause holds position and ends the job, predict again to resume. Replanning is navigation only. "
    "New hooks sample the primary RGB-D camera on prediction and during skills. No robot I/O."
)
# Planning runs in the calling thread, never in a plugin worker. No cross-robot state.
route_context = ContextVar("steward_route", default=None)


def _number(x, limit=30):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > limit:
        raise ValueError("invalid plugin number")
    return float(x)


def _xy(a, limit=30):
    if not isinstance(a, list) or len(a) != 2:
        raise ValueError("expected [x, y]")
    return [_number(v, limit) for v in a]


def checked(hook, result, skill):
    """Reject unknown keys and non-finite values before applying any proposal."""
    if result is None:
        return {}
    if not isinstance(result, dict):
        raise ValueError("hook must return a dictionary")
    if not result:
        return {}
    if hook == "on_estimate" and set(result) <= {"obstacles", "note"}:
        if not isinstance(result.get("note", ""), str) or len(result.get("note", "")) > 240:
            raise ValueError("expected short observation note")
        items = result.get("obstacles", [])
        if not isinstance(items, list) or len(items) > 128:
            raise ValueError("expected at most 128 extra obstacles")
        for v in items:
            if not isinstance(v, list) or len(v) != 4:
                raise ValueError("expected [x,y,width,height]")
            _xy(v[:2])
            if min(_xy(v[2:], 10)) < .005:
                raise ValueError("empty obstacle")
    elif hook == "on_plan":
        if set(result) == {"reject"}:
            if not isinstance(result["reject"], str) or not 1 <= len(result["reject"]) <= 240:
                raise ValueError("expected short reason")
        elif skill == "navigate" and set(result) == {"via"}:
            via = result["via"]
            if not isinstance(via, list) or len(via) > 12:
                raise ValueError("expected at most 12 intermediate points")
            for point in via:
                _xy(point)
        elif skill == "place" and set(result) <= {"offset", "yaw"}:
            if "offset" in result:
                _xy(result["offset"], 1)
            if "yaw" in result:
                _number(result["yaw"], 2*math.pi)
        elif skill == "pick" and set(result) == {"top_grasp"} and result["top_grasp"] is True:
            pass
        else:
            raise ValueError("unsupported planner proposal for this skill")
    elif hook == "on_motion":
        action = result.get("action")
        reason = result.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 240:
            raise ValueError("invalid motion reason")
        extra = set(result) - {"action", "reason"}
        if action == "slow_down" and extra <= {"scale"}:
            if not .25 <= _number(result.get("scale", .5)) <= 1:
                raise ValueError("invalid slow_down scale")
        elif action == "update_target" and extra == {"target_xy"}:
            _xy(result["target_xy"])
        elif extra or action not in ("continue", "pause", "request_agent", "replan"):
            raise ValueError("unsupported motion proposal")
    else:
        raise ValueError("unsupported plugin output")
    return result


@dataclass
class Route:
    obstacles: list
    via: list
    radius: float = 0.

    def boxes(self):
        return [Box2D(f"extra-{i}", x, y, 0., w/2, h/2)
                for i, (x, y, w, h) in enumerate(self.obstacles)]

    def through(self, grid, start, goal, boxes):
        path = [start]
        for point in [*self.via, goal]:
            segment = astar(grid, path[-1], tuple(point), start_clear=0.)
            if not segment:
                return None
            path.extend(segment[1:])
        if path_clearance(path, boxes) < self.radius:
            return None
        return path


def exposure(runtime):
    """Same calibrated public packet as ego_run_python. Downsample before IPC."""
    from steward.ego.perception_python import public_frame
    episode, frame = public_frame(runtime, None, False)
    if episode != runtime._episode:
        raise ValueError("RGB-D episode changed")
    depth = frame["depth_mm"]
    step = max(1, math.ceil(max(depth.shape) / 320))
    image, z = frame["rgb"][::step, ::step], depth[::step, ::step]
    K = frame["K"].copy()
    K[:2] /= step
    return (dict(stamp=float(frame["stamp"]), camera=str(frame["camera"]),
                 K=K.tolist(), T_odom_camera=frame["T_odom_camera"].tolist(),
                 image_shape=list(z.shape)), image.tobytes()+z.astype("<u2", copy=False).tobytes())


def invoke(worker, hook, data, pixels):
    return checked(hook, worker.call(dict(data, phase=hook), pixels), data["skill"])


def preview(worker, sample):
    meta, pixels = sample
    meta = {k: meta[k] for k in ("stamp", "camera", "image_shape", "K", "T_odom_camera")}
    data = dict(meta, fresh=True, skill="navigate", params={"x": .5, "y": 0., "yaw": 0.},
                robot={"odometry": dict(x=0., y=0., yaw=0.), "joints": {}, "gripper": {}},
                world={"obstacles": [], "stamp": None},
                execution=dict(preview=True, replans=0, job="preview", started=meta["stamp"], stamp=meta["stamp"],
                               stage="approach", base_motion="translate", target_xy=[.5, 0.], target_yaw=0.,
                               sweep_m=0., sweep_known=False, auto_replan=False),
                remaining_path=[[0., 0.], [.5, 0.]], history=[])
    outputs = {}
    for hook in ("on_estimate", "on_plan", "on_motion"):
        if hook in worker.hooks:
            out = invoke(worker, hook, data, pixels)
            if hook == "on_estimate" and "obstacles" in out:
                data["world"].update(out, stamp=meta["stamp"])
            outputs[hook] = out
    return outputs


class Pipeline:
    """One worker per bundle. Motion never waits for the estimator's scene lock."""
    def __init__(self, manager):
        self.manager = manager
        self.runtime = manager.runtime
        # Native callbacks share this lock only while accessing the worker.
        # Never acquire runtime._lock from a motion callback.
        self.lock = threading.RLock()
        self.reset()

    def reset(self):
        self.world = {"obstacles": [], "stamp": None}
        self.history = []
        self.fault = None
        self.last = None

    @property
    def active(self):
        worker = self.manager.worker
        return bool(worker and HOOKS.intersection(worker.hooks))

    def run(self, phase, skill, params, *, state=None, remaining=(), execution=None, revision=None):
        rt, m = self.runtime, self.manager
        with self.lock:
            if self.fault:
                raise ValueError(self.fault)
            if revision is not None and revision != m.revision:
                raise ValueError("plugin revision changed")
            if not self.active:
                return {}
            if phase == "on_motion" and not {"on_estimate", "on_motion"}.intersection(m.worker.hooks):
                return {}
            try:
                meta, pixels = exposure(rt)
                st = rt.link.sensors() if state is None else state
                stamp = meta["stamp"]
                age = st["stamp"] - stamp
                if (st.get("episode", rt._episode) != rt._episode or not -.04 <= age <= .24
                        or self.last and stamp < self.last["stamp"]):
                    raise ValueError("unexpected sensor timestamp or episode")
                odom = st["odometry"]
                grip = st.get("gripper") or {}
                robot = dict(odometry={k: odom[k] for k in ("x", "y", "yaw")},
                             joints=st.get("joints", {}),
                             gripper={k: grip[k] for k in ("state", "opening", "holding") if k in grip})
                fresh = self.last is None or stamp > self.last["stamp"]
                data = dict(meta, fresh=fresh, skill=skill, params=params, robot=robot, world=self.world,
                            history=self.history, execution=execution or {}, remaining_path=remaining)
                updates = {}
                if "on_estimate" in m.worker.hooks:
                    updates = invoke(m.worker, "on_estimate", data, pixels)
                    m.counts["on_estimate"] += 1
                    if "obstacles" in updates:
                        self.world = dict(obstacles=updates["obstacles"], stamp=stamp)
                    elif self.world["stamp"] is not None and stamp-self.world["stamp"] > .6:
                        raise ValueError("plugin obstacle observation expired")
                    data["world"] = self.world
                out = {}
                if phase in m.worker.hooks:
                    out = invoke(m.worker, phase, data, pixels)
                    m.counts[phase] += 1
                self.last = dict(phase=phase, stamp=stamp, fresh=fresh, skill=skill, proposal=out,
                                 note=updates.get("note", ""),
                                 obstacles=len(self.world["obstacles"]), revision=m.revision)
                if execution:
                    self.last["execution"] = execution
                self.history = (self.history + [self.last])[-8:]
                m._audit(event="runtime", decision=self.last, xy=[odom["x"], odom["y"]],
                         world=self.world, job=(execution or {}).get("job"))
                return out
            except Exception as exc:
                reason = f"{phase}: {type(exc).__name__}: {exc}"[:400]
                m.counts["errors"] += 1
                m._detach()
                self.fault = m.last_error = reason
                m._audit(event="runtime_fault", reason=reason)
                raise ValueError(reason) from exc

    def plan(self, skill, params, revision):
        with self.lock:
            proposal = self.run("on_plan", skill, params, revision=revision)
            obstacles = self.world["obstacles"]
        if "reject" in proposal:
            raise ValueError("planner veto: "+proposal["reject"])
        adjusted = dict(params)
        if "top_grasp" in proposal:
            adjusted["topGrasp"] = True
        for k in ("offset", "yaw"):
            if k in proposal:
                adjusted[k] = proposal[k]
        return adjusted, Route(obstacles, proposal.get("via", []))


class ChangeRoute(Exception):
    pass


class Motion:
    """One running job. A proposal cannot outlive its receipt or escape a cancellation."""
    def __init__(self, pipeline, executor, job, receipt):
        self.pipeline, self.executor, self.job = pipeline, executor, job
        self.revision = receipt["runtimeRevision"]
        self.params = dict(receipt["params"])
        self.original = dict(self.params)
        self.remaining = []
        self.replans = 0
        self.scale = 1.
        self.next_sample = -math.inf
        self.radius = receipt.get("runtimeRadius", 0.)
        self.intent = dict(stage="prepare", base_motion="unknown")

    def hold(self, st):
        base = st["odometry"]
        command = {"base": [base[k] for k in ("x", "y", "yaw")]}
        # Freeze only joints the skill is currently driving. Never open the gripper.
        for joint in getattr(self.executor, "_setpoints", {}):
            if joint in st.get("joints", {}) and joint in ("lift", "reach", "wrist_pitch", "wrist_yaw"):
                command[joint] = st["joints"][joint]
        self.executor._command(command)

    def stop(self, reason):
        self.job.log.append(reason)
        raise SkillStopped(reason)

    def tick(self, st):
        if self.executor._stop.is_set():
            raise SkillStopped()
        if self.pipeline.fault or self.pipeline.manager.revision != self.revision:
            self.hold(st)
            self.stop(self.pipeline.fault or "plugin revision changed")
        if st["stamp"] < self.next_sample:
            return
        self.next_sample = st["stamp"] + .10
        o = st["odometry"]
        path = [[o["x"], o["y"]], *[list(p[:2]) for p in self.remaining]]
        # Publish one immutable-by-replacement sample for the worker, job status and audit.
        # The base may still translate with no route points, e.g. precise docking or backoff.
        execution = dict(self.intent, stamp=st["stamp"], job=self.job.id, replans=self.replans,
                         started=self.job.started, sweep_m=self.radius, sweep_known=bool(self.radius > 0),
                         auto_replan=self.job.skill == "navigate")
        self.job.last_motion = execution
        visible_path = path
        if len(path) == 1 and "target_xy" in execution:
            visible_path = [path[0], execution["target_xy"]]
        try:
            proposal = self.pipeline.run(
                "on_motion", self.job.skill, self.params, revision=self.revision, state=st,
                remaining=visible_path, execution=execution)
            if self.executor._stop.is_set():
                raise SkillStopped()
            action = proposal.get("action", "continue")
            # A freshly observed obstruction also invalidates a previously accepted path.
            if action in ("continue", "slow_down") and self.job.skill == "navigate" and len(path)>1:
                boxes = Route(self.pipeline.world["obstacles"], []).boxes()
                if boxes and path_clearance(path, boxes) <= self.radius:
                    action = "replan"
                    proposal = {"reason": "remaining path intersects updated obstacle layer"}
            self.scale = float(proposal.get("scale", .5)) if action == "slow_down" else 1.
            if action in ("continue", "slow_down"):
                return
        except SkillStopped:
            raise
        except Exception as exc:
            self.hold(st)
            self.stop(f"plugin fault, inspect before continuing: {exc}")
        self.hold(st)
        why = f"plugin {action}: {proposal.get('reason', '')}"[:300]
        if action in ("pause", "request_agent") or self.job.skill != "navigate":
            self.stop(why + " (held, predict again)")
        if self.replans >= 2:
            self.stop("plugin replan budget exhausted")
        if action == "update_target":
            x, y = proposal["target_xy"]
            if math.hypot(x-self.original["x"], y-self.original["y"]) > .20:
                self.stop("target change exceeds 0.20 m, ask agent")
            self.params.update(x=x, y=y)
        self.job.log.append(why)
        raise ChangeRoute()

    def navigate(self, plan):
        while True:
            self.remaining = plan["path"][1:]
            try:
                self.tick(self.executor._state())
                return self.executor._follow_plan(self.job, plan)
            except ChangeRoute:
                self.replans += 1
                rt = self.pipeline.runtime
                try:
                    if self.executor._stop.is_set():
                        raise SkillStopped()
                    if rt.belief_mode == "python-only":
                        rt._poll_once()
                    new = rt.predict("navigate", self.params)
                    if new.get("runtimeRevision") != self.revision:
                        self.stop("plugin changed during replan")
                    self.params = dict(new["params"])
                    plan = rt._consume_receipt(new)
                    self.radius = new["runtimeRadius"]
                    self.job.log.append(f"accepted replan {new['id']} ({len(plan['path'])} points)")
                    self.next_sample = -math.inf
                except SkillStopped:
                    raise
                except Exception as exc:
                    self.stop(f"plugin replan rejected: {exc}")

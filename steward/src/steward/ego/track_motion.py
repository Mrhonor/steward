"""Motion primitives for agent-measured tracks. No visual inference or object templates."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from steward.ego.esim import PredictionError
from steward.ego.planner import Box2D, entity_box, rects_overlap
from steward.scene.schema import Est


GUIDE = (
    "One pick at the measured centre. Optional grasp_offset_m=[x,y] in object axes. "
    "Optional navigation_geometry={footprint:[length,width],occupied_height:[minZ,maxZ]} "
    "in metres for base collision checks. Use on + offset for exact surface placement. "
    "Remeasure after moving. Read writes[].placement_check and lastMotion."
)


def normalize(row):
    """Keep the original flat measurement format available."""
    if not isinstance(row, dict) or "measurement_geometry" not in row:
        return row
    row = row.copy()
    geometry = row.pop("measurement_geometry")
    if (not isinstance(geometry, dict) or set(geometry) - {"center_m", "size_m", "yaw_deg", "sigma_m"}
            or row.keys() & geometry.keys()):
        raise ValueError("measurement_geometry should contain only non-duplicated measurement fields")
    return {**row, **geometry}


def pair(raw, name):
    if (not isinstance(raw, (list, tuple)) or len(raw) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in raw)):
        raise ValueError(f"{name} needs two finite numbers")
    return list(raw)


def navigation(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"source"} != {"footprint", "occupied_height"}:
        raise ValueError("navigation_geometry needs footprint [length,width] and occupied_height [bottom,top] in metres")
    length, width = pair(raw["footprint"], "footprint")
    bottom, top = pair(raw["occupied_height"], "occupied_height")
    if not (.001 <= min(length, width) <= max(length, width) <= 15 and -30 <= bottom < top <= 30):
        raise ValueError("invalid navigation dimensions or vertical interval")
    return dict(footprint=[length, width], occupied_height=[bottom, top])


def envelope(t):
    if t.python_navigation is not None:
        return {**t.python_navigation, "source": "program"}
    # A raised supporting plane does not establish free space beneath it.
    if "support-surface" in t.affordances and "graspable" not in t.affordances:
        return dict(footprint=t.size[:2].tolist(), occupied_height=[min(0., t.bottom()), t.top()],
                    source="support_projection")
    return None


def decorate(scene, tracks):
    for ent in scene.entities:
        t = tracks.get(ent.id)
        if t is None:
            continue
        ent.state_vars["measurement"] = Est(value=dict(size_m=t.size.tolist(),
            grasp_offset_m=t.python_grasp_offset, needs_pose=t.python_needs_pose), src="inferred")
        nav = envelope(t)
        if nav and not t.held and not t.carried:
            ent.state_vars["navigation"] = Est(value=nav, src="inferred")


def measured_box(ent):
    box, bottom, top = entity_box(ent)
    measurement = ent.state_vars.get("measurement")
    if measurement:
        x, y, _ = measurement.value["size_m"]
        box = replace(box, hx=x / 2, hy=y / 2)
    return box, bottom, top


def position_limit(size):
    return float(min(.020, .25 * min(size)))


def local_xy(box, offset):
    x, y = offset
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    return (box.cx + c*x - s*y, box.cy + s*x + c*y)


def pick(planner, es, params):
    target = es.find(params.get("target", ""))
    if target is None or "measurement" not in target.state_vars:
        raise PredictionError("Pick needs an active measured target. Use ego_run_python.")
    if planner._held(es) is not None:
        raise PredictionError("Gripper already occupied.")
    if not planner._affords(target, "graspable"):
        raise PredictionError(f"{target.id} has no graspable affordance. Check its measurement and affordances.")
    if target.existence < planner.config.min_target_existence:
        raise PredictionError(f"{target.id} needs a higher-confidence observation.")
    data = target.state_vars["measurement"].value
    if data["needs_pose"]:
        raise PredictionError(f"{target.id} was moved. Remeasure center_m with ego_run_python before picking.")
    box, low, high = measured_box(target)
    offset = data["grasp_offset_m"] or [0., 0.]
    xy = local_xy(box, offset)
    z = float(target.pose.value["p"][2])
    support = planner._support_of(es, target)
    if support is None:
        candidates = []
        for ent in es.entities:
            if ent.id in (es.self_id, target.id) or not planner._affords(ent, "support-surface"):
                continue
            base, _, top = measured_box(ent)
            if base.contains(*xy) and abs(top-low) <= max(.02, 2*planner._sigma_xy(target)):
                candidates.append((top, ent))
        if candidates:
            support = max(candidates, key=lambda x: x[0])[1]
    if support and (support.state_vars.get("measurement") is None or
                    support.state_vars["measurement"].value["needs_pose"]):
        raise PredictionError("Remeasure the supporting surface with ego_run_python before picking.")
    if support is None and low > .05:
        raise PredictionError("Unknown support. Measure the supporting surface and its navigation_geometry.")
    anchor = planner._anchor(es, support) if support else target
    limit = min(position_limit([2*box.hx, 2*box.hy]), box.hx-abs(offset[0]), box.hy-abs(offset[1]))
    for other in es.entities:
        if other.id in (es.self_id, target.id, anchor.id) or (support and other.id == support.id):
            continue
        ob, lo, hi = measured_box(other)
        if lo >= high or hi <= low or not planner._affords(other, "graspable"):
            continue
        # Enclosing receptacles do not compete at their empty centre.
        if planner._affords(other, "receptacle") and ob.contains(*xy):
            continue
        if ob.contains(*xy):
            raise PredictionError(f"{target.id} grasp overlaps {other.id}. Reobserve or choose grasp_offset_m.")
        limit = min(limit, .4 * math.hypot(xy[0]-ob.cx, xy[1]-ob.cy))
    if limit < .001:
        raise PredictionError("No grasp margin inside the measured target. Update grasp_offset_m.")
    lift = max(planner.lift_min, z)
    carry = lift + .10
    if support:
        carry = max(carry, entity_box(support)[2] + (high-low)/2 + planner.config.rim_clearance)
    if carry > planner.lift_max:
        raise PredictionError("Insufficient lift clearance for the measured target.")
    approach = planner._approach(es, anchor, xy, lift, {target.id},
                                 load=target if support is None else None, lifts=[carry, lift])
    plan = dict(approach, target=target.id, support=support.id if support else "floor",
                targetP=list(target.pose.value["p"]), lift=lift, carryLift=carry,
                graspOffset=[xy[0]-box.cx, xy[1]-box.cy], captureRadius=limit,
                protectGraspFrame=True, strictTarget=True, gentle=planner._affords(target,"pourable"))
    if support:
        plan["approachLift"] = carry
    sigma = math.hypot(planner._sigma_xy(target), planner._sigma_xy(planner._self(es)))
    issues = []
    if sigma > limit:
        issues.append(f"Position uncertainty {sigma*1000:.1f} mm exceeds grasp margin {limit*1000:.1f} mm; remeasure.")
    risk = max(1.-target.existence, math.exp(-limit**2/(2*sigma**2)) if sigma else 0.)
    return planner._receipt(es, "pick", params, risk, issues, plan)


def surface_request(planner, es, params):
    """Keep explicit insertion, rolling, alignment and container skills on their own paths."""
    if "on" not in params or params.get("flip") or params.get("alignHoles"):
        return False
    if any(params.get(k) is not None for k in ("roll", "alignTo", "hole", "mate", "insert")):
        return False
    dest = es.find(params["on"])
    return "offset" in params or dest is None or not planner._affords(dest, "receptacle")


def place(planner, es, params):
    held = planner._held(es)
    if not held:
        raise PredictionError("No held object.")
    support = es.find(params.get("on",""))
    if not support or support.id == held.id or not planner._affords(support,"support-surface"):
        raise PredictionError("Choose a measured support-surface. Use ego_run_python to check affordances.")
    measurement = support.state_vars.get("measurement")
    if not measurement or measurement.value["needs_pose"]:
        raise PredictionError("Remeasure the support with ego_run_python before placing.")
    if "at" in params:
        raise PredictionError("Use on with a support offset or at for floor placement, never both.")
    box, low, high = measured_box(held)
    area, _, top = measured_box(support)
    yaw = params.get("yaw")
    clear = params.get("clearance", .015)
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in [clear, *([] if yaw is None else [yaw])]) or clear < 0:
        raise PredictionError("Invalid yaw or clearance.")
    if "offset" in params:
        try:
            offset = pair(params["offset"], "offset")
        except ValueError as exc:
            raise PredictionError(str(exc)) from exc
        spot = local_xy(area, offset)
    else:
        spot, _ = planner._choose_spot(es, support, area, held, box, None, yaw, clear)
    height = top + (high-low)/2 + planner._hold_dz(es, held) + (.002 if params.get("closeRelease") else .02)
    def wrist(heading):
        if yaw is None:
            return 0.
        return planner._wrist_for(es, held, yaw, heading) - planner._arm_joints(es).get("wrist_yaw", 0.)
    def issue(heading):
        try:
            wrist(heading)
        except PredictionError as exc:
            return str(exc)
        return None
    approach, grip = planner._grip_approach(es, planner._anchor(es, support), held, spot, height,
                                            wrist, False, issue)
    final_yaw = yaw if yaw is not None else box.yaw + approach["yaw"] - planner._robot_xy_yaw(es)[2]
    ex, ey = planner._turned_half(box, final_yaw, area.yaw)
    margin = planner._edge_margin(area, spot, ex, ey)
    if margin < 0:
        raise PredictionError(f"Requested footprint overhangs {support.id} by {-1000*margin:.1f} mm. Change offset.")
    occupied = Box2D(held.id, *spot, final_yaw, box.hx + clear, box.hy + clear)
    for other in es.entities:
        if other.id in (es.self_id, support.id, held.id):
            continue
        ob, lo, hi = measured_box(other)
        if hi > top and lo < top + high-low and rects_overlap(occupied, ob):
            raise PredictionError(f"Requested spot conflicts with {other.id}. Remeasure or change offset; no automatic shift.")
    plan = dict(approach, object=held.id, support=support.id, spot=list(spot), gripSpot=list(grip),
                lift=height, supportBox=vars(area).copy(), heldHalf=max(box.hx,box.hy),
                releaseHalfXY=[ex,ey], placementToleranceM=position_limit([2*box.hx, 2*box.hy]), strictTarget=True)
    if yaw is not None:
        plan["wristYaw"] = planner._wrist_for(es, held, yaw, approach["yaw"])
        plan["placementTarget"] = dict(yawRad=yaw, sizeM=[2*box.hx,2*box.hy,high-low],
                                       support=support.id, planar=True, partCategory=held.category.value)
    risk = .4 if margin < 2*planner._sigma_xy(support) + .03 else .02
    issues = [f"Only {margin*1000:.1f} mm to support edge"] if risk > .02 else []
    return planner._receipt(es, "place", params, risk, issues, plan)


def measured_xy(actual, xy):
    if not all(math.isfinite(n) for n in actual):
        return None, None
    return list(map(float, actual)), math.dist(actual, xy)


def drive(executor, job, plan):
    """Compare the requested goal (not a grid cell) with the robot's odometry."""
    from steward.ego.skills import SkillFailed
    goal = plan["goalXYM"]
    try:
        executor._drive(job, plan["path"], plan["yaw"])
    finally:
        o = executor._state()["odometry"]
        actual, error = measured_xy([o["x"], o["y"]], goal)
        yaw = o["yaw"]
        dyaw = abs(math.remainder(yaw-plan["yaw"], 2*math.pi)) if math.isfinite(yaw) else None
        ok = (error is not None and error <= executor.config.position_tol and
              dyaw is not None and dyaw <= executor.config.yaw_tol)
        job.postcondition = dict(expectedXYM=goal, actualXYM=actual, deltaXYM=error,
                                 actualYawRad=yaw if math.isfinite(yaw) else None,
                                 expectedYawRad=plan["yaw"], deltaYawRad=dyaw,
                                 limitM=executor.config.position_tol, limitYawRad=executor.config.yaw_tol,
                                 ok=bool(ok), status="consistent" if ok else "mismatch")
    if not ok:
        raise SkillFailed("Odometry outside requested navigation tolerance. Reobserve before replanning.")


def guard_release(executor, job, plan, grip):
    from steward.ego.skills import SkillFailed
    actual, error = measured_xy(executor._gripper_xy(), grip)
    limit = plan["placementToleranceM"]
    job.postcondition = dict(gripTargetM=list(grip), gripXYM=actual, gripErrorM=error, limitM=limit)
    if error is None or error > limit:
        raise SkillFailed("Release position outside target tolerance. Keeping the load. Reobserve with ego_run_python.")


def approach_and_close(executor, job, plan):
    """Use the approved point or stop. Do not run the legacy search or retarget at dock."""
    from steward.ego.skills import SkillFailed
    executor._dock(job, plan)
    target = executor._state()["entities"].get(plan["target"])
    if target is None or not np.allclose(target["p"], plan["targetP"], rtol=0., atol=1e-6):
        raise SkillFailed("Measured target changed during docking. Remeasure before closing.")
    xy = [x+d for x, d in zip(plan["targetP"], plan["graspOffset"])]
    executor._align_lateral(xy, tol=min(.004, plan["captureRadius"]/3))
    executor._reach_over(plan, xy, plan["lift"])
    executor._wait(executor.config.settle_s)
    guarded_close(executor, job, plan, xy)


def guarded_close(executor, job, plan, xy):
    """One closure at the requested point, no lateral or vertical search."""
    from steward.ego.skills import SkillFailed
    actual, error = measured_xy(executor._gripper_xy(), xy)
    limit = plan["captureRadius"]
    evidence = dict(target=plan["target"], expectedXYM=list(xy), actualXYM=actual,
                    deltaXYM=error, limitM=limit, identityVerified=False, attempts=0)
    job.postcondition = evidence
    if error is None:
        raise SkillFailed("Invalid gripper odometry. Did not close.")
    if error > limit:
        raise SkillFailed(f"Gripper off target by {error*1000:.1f} mm (limit {limit*1000:.1f}). "
                          "Did not close. Remeasure with ego_run_python.")
    executor._command({"gripper":"close"})
    executor._wait(executor.config.grasp_wait_s)
    evidence["attempts"] = 1
    evidence["contact"] = bool(executor._state()["gripper"]["holding"])
    if not evidence["contact"]:
        executor._command({"gripper":"open"})
        executor._wait(executor.config.grasp_wait_s)
        raise SkillFailed(f"Missed {plan['target']} at measured point. No offset retries. "
                          "Inspect the target and its neighbours with ego_run_python.")
    contact, delta = measured_xy(executor._gripper_xy(), xy)
    evidence.update(contactXYM=contact, contactErrorM=delta)
    if delta is None or delta > limit:
        raise SkillFailed("Contact outside requested target. Check gripper occupancy and source in RGB-D.")
    job.log.append("Contact at requested point; verify identity with RGB-D.")


def feedback(robot, job, receipt):
    """Publish action evidence, never a claim that contact established identity."""
    plan = receipt.get("plan") or {}
    post = dict(job.postcondition or {})
    if post.get("holdingAfterLift") is False and robot.estimator.held_id == plan.get("target"):
        robot.estimator.release_held()
    if job.state != "succeeded":
        post.update(status="failed", ok=False, reason=job.message)
    elif job.skill == "pick":
        post.update(status="unverified", ok=None, identityVerified=False, target=plan.get("target"),
                    reason="Check source and gripper in RGB-D before relying on the intended ID.")
    elif job.skill == "place" and post.get("ok") is not False:
        post.update(status="unverified", ok=None, target=plan.get("object"),
                    expectedXYM=plan.get("spot"), limitM=plan.get("placementToleranceM"),
                    reason="Release is not a measured pose. Publish a fresh center_m to check placement.")
        job.message = post["reason"]
    if job.skill in ("pick","place"):
        ref = plan.get("target") if job.skill=="pick" else plan.get("object")
        t = robot.estimator.tracks.get(ref)
        if t and not t.held:
            t.python_needs_pose = True
            if job.skill == "place":
                t.python_navigation = None
    if post:
        job.postcondition = post
    robot.registry.revision += 1
    robot.registry.last_action = dict(job=job.id, skill=job.skill, state=job.state, detail=post,
                                      message=job.message, stamp=job.finished)
    robot._audit("python-motion-feedback.jsonl", robot.registry.last_action)

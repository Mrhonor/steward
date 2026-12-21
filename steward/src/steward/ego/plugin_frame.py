"""Public RGB-D snapshots and validation of per-exposure estimator proposals."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from steward.math3d import matrix_from_quat


def public_track(t, measured=False):
    obj = dict(id=t.id, state="Confirmed", label=str(t.category), center_m=t.pos.tolist(), size_m=t.size.tolist(),
                yaw_deg=math.degrees(t.yaw), observations=int(t.observations), held=bool(t.held),
                carried=bool(t.carried), pinned=bool(t.pinned), corrected=bool(t.python_fields))
    if measured:
        from steward.ego import measured_geometry
        return measured_geometry.public(t, obj)
    return obj


def capture(est, frame, cam, measurements, pairs, events, fresh):
    """Only explicit public fields. Never forward native headers, simulator masks or IDs."""
    depth = frame["depth"]
    h, w = depth.shape
    stride = max(1, math.ceil(max(h, w) / 320))
    rgb = np.ascontiguousarray(frame["rgb"][::stride, ::stride], dtype=np.uint8)
    # decode_rgbd converts the original uint16 millimeters to floating-point meters.
    meters = np.nan_to_num(depth[::stride, ::stride], nan=0., posinf=0., neginf=0.)
    z = np.rint(meters.clip(0., 65.535)*1000.).astype("<u2")
    if rgb.shape != (*z.shape, 3):
        raise ValueError("invalid plugin RGB-D frame")
    focal = h/(2*math.tan(math.radians(float(frame["fovy"]))/2))
    K = [[focal/stride, 0, (w-1)/(2*stride)], [0, focal/stride, (h-1)/(2*stride)], [0, 0, 1]]
    transform = np.eye(4)
    transform[:3, :3] = matrix_from_quat(cam["q"]) @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])
    transform[:3, 3] = cam["p"]
    detections = []
    for i, m in enumerate(measurements):
        seg = m["seg"]
        points = seg.points[::max(1, math.ceil(len(seg.points)/128))]
        detections.append(dict(index=i, center_m=m["centre"].tolist(), size_m=m["size"].tolist(),
                               yaw_deg=math.degrees(m["yaw"]), deferred=bool(m["deferred"]),
                               border=bool(seg.border), points=points.astype(float).round(5).tolist(),
                               scores={str(k): float(v) for k,v in m["probs"].items()}))
    meta = dict(stamp=float(est.stamp), camera=frame.get("camera") or est.primary_camera, fresh=fresh,
                K=K, T_odom_camera=transform.tolist(), image_shape=list(z.shape),
                detections=detections, tracks={t.id: public_track(t, est.measured_objects) for t in est.tracks.values()},
                lifecycle=est.lifecycle.report(est, detail=True), events=events, pairs=[[float(cost), i, tid] for cost, i, tid in pairs])
    return meta, rgb.tobytes() + z.tobytes()


def number(v):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError("expected a finite plugin number")
    return v


def geometry(d, fields):
    if not isinstance(fields, dict) or not fields or set(fields) - {"center_m", "size_m", "yaw_deg"}:
        raise ValueError("provide center_m, size_m or yaw_deg")
    for k, v in fields.items():
        if k == "yaw_deg":
            if abs(number(v)) > 360 or abs(math.remainder(v-d[k], 180)) > 15:
                raise ValueError("axis adjustment exceeds 15 degrees")
        else:
            if not isinstance(v, list) or len(v) != 3 or max(abs(number(a)-b) for a,b in zip(v,d[k])) > .020001:
                raise ValueError("center or extent adjustment exceeds 20 mm")
            if k == "size_m" and min(v) <= 0:
                raise ValueError("extents must be positive")
    return fields


@dataclass
class Advice:
    skip: set = field(default_factory=set)
    defer: set = field(default_factory=set)
    costs: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    apart: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    linked: dict = field(default_factory=dict)
    applied: dict = field(default_factory=dict)
    blocked_merges: set = field(default_factory=set)

    def rank(self, pairs):
        return [(score + self.costs.get((i, ref), 0.), i, ref)
                for score,i,ref in pairs if i not in self.skip]

    def apply(self, i, track, before):
        self.linked[i] = track.id
        fields = self.geometry.get(i)
        if not fields or track.observations <= before or track.held or track.carried or track.pinned or track.python_fields:
            return
        # A visible patch can be far smaller than a multi-view track. Do not replace a
        # fused box with an incompatible partial measurement.
        for name, current in (("center_m", track.pos), ("size_m", track.size)):
            if name in fields and np.max(np.abs(np.asarray(fields[name])-current)) > .020001:
                return
        if "yaw_deg" in fields and abs(math.remainder(fields["yaw_deg"]-math.degrees(track.yaw), 180)) > 15:
            return
        # Raw rgbd_measurements have already been recorded. Keep independent program evidence intact.
        if "center_m" in fields:
            track.pos = np.asarray(fields["center_m"], float)
        if "size_m" in fields:
            track.size = np.asarray(fields["size_m"], float)
        if "yaw_deg" in fields:
            track.yaw += math.remainder(math.radians(fields["yaw_deg"])-track.yaw, math.pi)
        self.applied[track.id] = fields

    def protected(self):
        ids = set()
        for a,b in self.apart:
            x,y = self.linked.get(a,a), self.linked.get(b,b)
            if isinstance(x,str) and isinstance(y,str) and x != y:
                ids.add(tuple(sorted((x,y))))
        return ids

    def summary(self):
        return dict(skip=sorted(self.skip), defer=sorted(self.defer), costs=[[i,k,v] for (i,k),v in self.costs.items()],
                    geometry=[[i,v] for i,v in self.geometry.items()], apart=self.apart, notes=self.notes)


def validate(meta, answer):
    """Reject the whole frame before touching any live track, even for a forged worker response."""
    if (not isinstance(answer, dict) or set(answer) != {"skip","defer","costs","geometry","apart","notes"}
            or any(type(v) is not list or len(v) > 1024 for v in answer.values())):
        raise ValueError("invalid plugin decision")
    tracks, ds = meta["tracks"], meta["detections"]
    eligible = {(i,t) for _,i,t in meta["pairs"]}
    fixed = {k for k,t in tracks.items() if t["held"] or t["carried"] or t["pinned"]}
    locked = {i for i,t in eligible if t in fixed}
    out = Advice()

    def index(i):
        if type(i) is not int or not 0 <= i < len(ds):
            raise ValueError("unknown detection index")
        return i

    for name in ("skip", "defer"):
        for i in answer[name]:
            if index(i) not in locked and not ds[i]["deferred"]:
                getattr(out, name).add(i)
    for i,tid,delta in answer["costs"]:
        if ((index(i), tid) not in eligible or (i,tid) in out.costs or abs(number(delta)) > 1):
            raise ValueError("change an eligible pair cost only once by at most 1")
        if i not in locked:
            out.costs[i,tid] = delta
    for i,fields in answer["geometry"]:
        if index(i) in out.geometry:
            raise ValueError("duplicate geometry")
        out.geometry[i] = geometry(ds[i], fields)
    for pair in answer["apart"]:
        if not isinstance(pair, list) or len(pair)!=2:
            raise ValueError("on_merge returns pairs")
        for ref in pair:
            if type(ref) is int:
                index(ref)
            elif not isinstance(ref,str) or ref not in tracks:
                raise ValueError("unknown merge reference")
        out.apart.append(pair)
    if len(answer["notes"]) > 10 or any(not isinstance(v,str) or len(v)>512 for v in answer["notes"]):
        raise ValueError("return diagnostic notes up to 512 characters")
    out.notes = answer["notes"]
    return out

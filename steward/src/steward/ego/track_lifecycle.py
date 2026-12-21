"""RGB-D identity lifetime. Only confirmed tracks are visible to the planner."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Hypothesis:
    track: object
    center: np.ndarray
    size: np.ndarray
    stamp: float
    cycle: int
    hits: int = 1


def _distance(a, sa, b, sb):
    """Gate two *measured* boxes. Do not let a support claim a child by containment."""
    small, large = sorted((float(max(sa[:2])), float(max(sb[:2]))))
    if small <= 0 or large > 1.8 * small:
        return math.inf
    if min(sa[2], sb[2]) < .035 and max(sa[2], sb[2]) > .085:
        return math.inf
    tol_z = min(.12, max(.009, .4 * max(sa[2], sb[2])))
    dz = abs(float(a[2] - b[2]))
    radius = min(.18, max(.012, .44 * small))
    d = math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))
    # Concentric footprints of different scales can be nested objects.
    if d < .175 * small and large > 1.4 * small and small >= .10:
        return math.inf
    if d > radius or dz > tol_z:
        return math.inf
    return d / radius + .4 * dz / tol_z + .3 * math.log(large / small)


def _unique(scores):
    scores = sorted((cost, ref) for cost, ref in scores if math.isfinite(cost))
    if not scores:
        return None
    if len(scores) > 1 and scores[1][0] - scores[0][0] < .18:
        return False
    return scores[0][1]


def protected(t):
    return bool(t.held or t.carried or t.pinned or t.python_fields or t.python_created
                or getattr(t, "flip_grasp_protected", False))


def support_pair(a, b):
    """A small surface near the top of a much larger support is not the support."""
    small, big = sorted((a, b), key=lambda t: t.footprint)
    return (big.footprint > 2.5 * small.footprint
            and abs(float(small.bottom() - big.top())) <= max(.035, .25 * small.size[2]))


class TrackLifecycle:
    """Candidates have private tokens. Lost tracks reserve their old id, never a live pose."""

    def __init__(self):
        self.candidates = {}
        self.lost = {}
        self.events = deque(maxlen=40)
        self.counts = Counter()
        self.serial = 0
        self.reacquired = {}
        self.apart = {}
        self.last_seen = {}
        self.cycle = 0
        self.stamp = -math.inf

    def _event(self, event, ref, **details):
        self.counts[event] += 1
        self.events.append(dict(event=event, id=ref, cycle=self.cycle, **details))

    def begin(self, est):
        if not math.isfinite(est.stamp):
            raise ValueError("invalid capture time")
        if est.stamp <= self.stamp:
            return
        self.cycle += 1
        self.stamp = est.stamp
        cfg = est.config
        for token, item in list(self.candidates.items()):
            if self.cycle - item.cycle > cfg.candidate_window:
                self.candidates.pop(token)
                self._event("expired", token)
        for ref, item in list(self.lost.items()):
            if self.cycle - item.cycle > cfg.lost_window or ref in est.tracks:
                self.lost.pop(ref)
                self._event("forgotten", ref)
        self.reacquired = {r:c for r,c in self.reacquired.items() if r in est.tracks}
        self.last_seen = {r:c for r,c in self.last_seen.items() if r in est.tracks}
        self.apart = {k:c for k,c in self.apart.items() if self.cycle-c <= cfg.candidate_window
                      and all(r in est.tracks for r in k)}

    def remember_separation(self, est, measured):
        # Distinct, non-overlapping detections in one exposure outrank a loose geometric merge.
        tracks = [est.tracks[r] for r in measured if r in est.tracks]
        for i, a in enumerate(tracks):
            for b in tracks[i+1:]:
                if max(a.footprint, b.footprint) > .55:
                    continue
                if math.dist(a.pos[:2], b.pos[:2]) > .65 * min(a.footprint, b.footprint):
                    self.apart[tuple(sorted((a.id, b.id)))] = self.cycle

    def miss(self, est, track, reason):
        if protected(track) or (est._stage_protect and est._stage_protected(track)):
            return
        if track.id not in est.tracks:
            return
        self.last_seen.pop(track.id, None)
        del est.tracks[track.id]
        self.lost[track.id] = Hypothesis(track, track.pos.copy(), track.size.copy(), est.stamp, self.cycle)
        self._event("lost", track.id, reason=reason)
        if len(self.lost) > est.config.lost_limit:
            ref = next(iter(self.lost))
            del self.lost[ref]
            self._event("forgotten", ref)

    def finish(self, est, matched):
        for ref in matched:
            if ref in est.tracks and est.tracks[ref].last_seen == est.stamp:
                self.last_seen[ref] = self.cycle
        for ref, cycle in list(self.last_seen.items()):
            t = est.tracks.get(ref)
            if t is None or ref in matched:
                continue
            if (self.cycle - cycle >= est.config.lost_after and not protected(t)
                    and not est._in_closed_drawer(t) and not est._in_open_drawer(t)):
                self.miss(est, t, "no recent direct observation")

    @staticmethod
    def _wall_parent(est, m):
        if m["probs"].get("wall", 0.) < .5:
            return None
        # A short coplanar segment may be a partial wall at the image boundary.
        # Require a unique parent before extending a map surface.
        parents = []
        for t in est.tracks.values():
            if t.category != "wall" or t.voxels is None or protected(t):
                continue
            if abs(math.remainder(t.yaw - m["yaw"], math.pi)) > .15:
                continue
            x, y = m["centre"][:2] - t.pos[:2]
            c, s = math.cos(t.yaw), math.sin(t.yaw)
            if (abs(c*y - s*x) <= .06 and
                    abs(c*x + s*y) <= (t.footprint + m["footprint"]) * .5 + .10):
                parents.append(t)
        return parents[0] if len(parents) == 1 else None

    def observe(self, est, m, cam):
        """Only accepted fusions at distinct sensor instants count towards confirmation."""
        p, size = np.asarray(m["centre"]), np.asarray(m["size"])
        stamp = float(m.get("acquiredAt", est.stamp))
        if not math.isfinite(stamp) or stamp < self.stamp or not np.isfinite([p, size]).all():
            return None
        wall = self._wall_parent(est, m)
        if wall is not None:
            est._ingest_cloud(wall, m, cam)
            self.counts["wall_extension"] += 1
            return wall
        # A second mask from an already matched object must not consume an id.
        if any(math.isfinite(_distance(p, size, t.pos, t.size)) for t in est.tracks.values()):
            self.counts["duplicate_measurement"] += 1
            return None
        ref = _unique((_distance(p, size, c.center, c.size), key) for key,c in self.candidates.items())
        if ref is False:
            self.counts["ambiguous"] += 1
            return None
        if ref is None:
            self.serial += 1
            ref = f"c:{self.serial}"
            t = est._seed_cloud(m, cam, ref)
            if t is None:
                self.counts["rejected"] += 1
                return None
            if len(self.candidates) >= est.config.candidate_limit:
                key = next(iter(self.candidates))
                del self.candidates[key]
                self._event("expired", key)
            self.candidates[ref] = Hypothesis(t, p.copy(), size.copy(), stamp, self.cycle)
            self._event("candidate", ref)
            return None
        c = self.candidates[ref]
        if stamp <= c.stamp:
            return None
        t = c.track
        before = t.observations
        est._ingest_cloud(t, m, cam)
        if t.observations <= before:
            self.counts["rejected"] += 1
            return None
        c.hits += 1
        c.cycle, c.stamp = self.cycle, stamp
        c.center, c.size = p.copy(), size.copy()
        if c.hits < est.config.confirm_views:
            return None
        # Never infer which of two indistinguishable neighbours reappeared.
        old = _unique((_distance(p, size, v.center, v.size), k) for k,v in self.lost.items())
        if old is False:
            self.counts["ambiguous"] += 1
            return None
        if old:
            prior = self.lost[old]
            competitor = _unique((_distance(prior.center, prior.size, v.center, v.size), k)
                                 for k,v in self.candidates.items())
            if competitor != ref:
                self.counts["ambiguous"] += 1
                return None
            self.lost.pop(old)
            # Reuse the identity, not the stale cloud, confidence or placement prediction.
            t.id = old
            t.first_seen = prior.track.first_seen
            t.label = prior.track.label
            self.reacquired[old] = self.cycle
            self._event("reacquired", old, candidate=ref)
        else:
            t.id = f"e:{next(est._ids)}"
            self._event("confirmed", t.id, candidate=ref)
        del self.candidates[ref]
        for sample in t.rgbd_measurements:
            sample["entity"] = t.id
        for sample in (t.assembly_observation, t.manipulation_view):
            if isinstance(sample, dict) and "trackId" in sample:
                sample["trackId"] = t.id
        self.last_seen[t.id] = self.cycle
        est.tracks[t.id] = t
        return t

    def supersede(self, track):
        """An explicit committed program object can supersede pending measurements."""
        for ref, item in list(self.candidates.items()):
            if math.isfinite(_distance(track.pos, track.size, item.center, item.size)):
                self.candidates.pop(ref)
                self._event("superseded", ref, by=track.id)

    def report(self, est, detail=False):
        r = dict(confirmed=len(est.tracks), candidates=len(self.candidates), lost=len(self.lost),
                 counts=dict(self.counts), cycle=self.cycle)
        if detail:
            def describe(key, item, state):
                return dict(state=state, id=key, center_m=item.center.tolist(), size_m=item.size.tolist(),
                            age=self.cycle-item.cycle, observations=item.track.observations)
            r.update(candidate_tracks=[describe(k,v,"Candidate") for k,v in list(self.candidates.items())[:32]],
                     lost_tracks=[describe(k,v,"Lost") for k,v in list(self.lost.items())[:32]],
                     events=list(self.events)[-16:])
        return r

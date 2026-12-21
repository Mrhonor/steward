"""Optional furniture interpretation passes, run only when selected."""
from __future__ import annotations

import math

import numpy as np

from steward.ego.estimator import (
    DRAWER_BOARD_M,
    DRAWER_MAX_HEIGHT,
    ESTABLISHED_VIEWS,
    Track,
    _CONTENT,
    _FURNITURE_CAP,
    _absorb_semantics,
    _absorb_span,
    _against_wall,
    _boxes_meet,
    _in_wall_corner,
    _inside,
    _on_wall_plane,
    _points,
    _shed_cores,
    _voxelize,
    box_of,
    prototype,
)


def _dedupe_furniture(self, cam_p: np.ndarray) -> None:
    """Fold furniture-scale duplicates at one spot into the copy that can be trusted.

    A real segmenter answers "table" with a different region every view — a floating top
    slab from one, the table with the glass glued to it from another — and such copies never
    associate (parts of one object are expected to arrive inside its box, not around it), so
    two or three tables pile up on the same footprint and the planner picks any of them. The
    copy to keep is the one that reaches the floor, else the one with the lowest top: things
    glued onto a copy only ever lift its top. The dropped copy's points are not merged — its
    geometry is the untrustworthy one, and folding it in widens the kept box until the
    category flips (a table 1.7 m wide reads as a counter and gets a counter's height)."""
    big = [t for t in self.tracks.values() if not t.held and t.footprint >= 0.5
           and t.category not in ("wall", "drawer", "bowl", "cup", "plate", "mug", "wine_glass")]
    for i, a in enumerate(big):
        for b in big[i + 1:]:
            if a.id not in self.tracks or b.id not in self.tracks:
                continue
            if float(np.linalg.norm(a.pos[:2] - b.pos[:2])) > 0.4 * max(a.footprint, b.footprint):
                continue
            # A long sideboard's centre falls inside a chair-sized box beside it. Only the
            # smaller centre lying inside the larger piece is one object seen twice.
            larger, smaller = (a, b) if a.footprint >= b.footprint else (b, a)
            if not _inside(larger, smaller.pos, 0.02):
                continue
            if abs(a.top() - b.top()) > 0.25:
                continue  # stacked different things, not two readings of one
            # SAM names the cabinet a counter. Prefer the cabinet label so the drawer keeps a host.
            if {a.category, b.category} == {"cabinet", "counter"}:
                named_cabinet = a if a.category == "cabinet" else b
                named_counter = b if named_cabinet is a else a
                if float(max(named_counter.size[0], named_counter.size[1])) < 1.0 \
                        and float(named_counter.size[2]) > 0.60:
                    named_cabinet.observations += named_counter.observations
                    named_cabinet.existence = max(named_cabinet.existence, named_counter.existence)
                    self._drop(named_counter, "merged: furniture duplicate", into=named_cabinet)
                    continue
            a_floor, b_floor = a.bottom() < 0.12, b.bottom() < 0.12
            if a.pinned != b.pinned:
                # The visit pins the sideboard. A second table on that footprint must go;
                # dropping the pinned host is a no-op, and the table then blocks the close.
                keep, drop = (a, b) if a.pinned else (b, a)
            elif self._host_drawer_open(a) and self._host_drawer_open(b) and a.first_seen != b.first_seen:
                # A drawer here is pulled out. A view of the furniture now takes the drawer
                # with it: lower, and deeper toward the robot. The piece known before the
                # pull is the furniture; kept instead, the newer box fills the place the
                # robot must stand in to push the drawer back.
                keep, drop = (a, b) if a.first_seen < b.first_seen else (b, a)
            elif a_floor != b_floor:
                keep, drop = (a, b) if a_floor else (b, a)
            else:
                keep, drop = (a, b) if a.top() <= b.top() else (b, a)
            keep.observations += drop.observations
            keep.existence = max(keep.existence, drop.existence)
            self._drop(drop, "merged: furniture duplicate", into=keep)


def _join_abutting_furniture(self, cam_p: np.ndarray) -> None:
    """Join floor-standing pieces that meet and together are one sideboard.

    A sideboard face seen in two looks is about the size of a chair each time, so one piece
    is named a chair and the other stays unknown. Neither box contains the other, and the
    sideboard is then missing. Two pieces the segmenter both called a chair are left alone:
    those can be two chairs.
    """
    names = ("chair", "sideboard", "unknown")
    bodies = [t for t in self.tracks.values()
              if t.category in names and t.voxels is not None and not t.held and not t.carried
              and t.bottom() < 0.08 and float(t.size[2]) > 0.55]
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            if a.id not in self.tracks or b.id not in self.tracks:
                continue
            if a.semantic_counts.get("chair", 0.0) > 0.0 and b.semantic_counts.get("chair", 0.0) > 0.0:
                continue
            if not _boxes_meet(a, b, 0.20):
                continue
            keep, drop = (a, b) if a.observations >= b.observations else (b, a)
            keep.voxels = self._union(keep.voxels, drop.voxels)
            _absorb_span(keep, drop)
            for cat, n in drop.category_counts.items():
                keep.category_counts[cat] = keep.category_counts.get(cat, 0.0) + n
            _absorb_semantics(keep, drop)
            keep.observations += drop.observations
            keep.existence = max(keep.existence, drop.existence)
            self._drop(drop, "merged: one sideboard", into=keep)
            self._rebuild_geometry(keep, cam_p, 2.0)
            long = float(max(keep.size[0], keep.size[1]))
            short = float(min(keep.size[0], keep.size[1]))
            if (0.85 < long < 1.70 and 0.35 < short < 0.70 and 0.65 < float(keep.size[2]) < 1.05
                    and keep.bottom() < 0.10 and keep.category in ("chair", "unknown", "cabinet")):
                keep.category_counts = {"sideboard": float(max(keep.observations, 1))}


def _drawer_in_sideboard(self) -> None:
    """A sideboard with no drawer track still has its drawer: the top band of the face.

    The handle and the front sit in that band. Copying it out leaves the sideboard in place,
    so the two stay separate objects.
    """
    for host in list(self.tracks.values()):
        if host.category != "sideboard" or host.voxels is None or host.held:
            continue
        if any(t.category == "drawer" and _inside(host, t.pos, 0.15) for t in self.tracks.values()):
            continue
        cloud = _points(host.voxels)
        if len(cloud) < 40:
            continue
        z_hi = float(np.percentile(cloud[:, 2], 95))
        band = cloud[cloud[:, 2] >= z_hi - 0.28]
        if len(band) < 20:
            continue
        # The band runs the whole length of the face. The drawer is the middle of that face,
        # on the side toward the robot, and only as wide as a drawer. Keeping the whole band
        # puts the handle on the wood beside the drawer, and the next view stretches it back.
        yaw = float(host.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        long_axis = np.array([c, s])
        depth_axis = np.array([-s, c])
        away = np.array([float(self.odometry.get("x", 0.0)) - float(host.pos[0]),
                         float(self.odometry.get("y", 0.0)) - float(host.pos[1])])
        if float(away @ depth_axis) < 0.0:
            depth_axis = -depth_axis
        depth = float(min(host.size[0], host.size[1]))
        front = host.pos[:2] + depth_axis * max(0.0, depth / 2 - 0.02)
        rel = band[:, :2] - front
        piece = band[(np.abs(rel @ long_axis) <= 0.28) & (np.abs(rel @ depth_axis) <= 0.22)]
        if len(piece) < 20:
            continue
        height = min(0.26, float(piece[:, 2].max() - piece[:, 2].min()) + 0.02)
        centre = np.array([float(front[0]), float(front[1]), float(np.median(piece[:, 2]))])
        size = np.array([0.56, 0.44, height]) if float(host.size[0]) >= float(host.size[1]) \
            else np.array([0.44, 0.56, height])
        if float(size[2]) > DRAWER_MAX_HEIGHT:
            continue
        track = Track(id=f"e:{next(self._ids)}", category_counts={"drawer": 5.0}, pos=centre.copy(),
                      var=np.full(3, 0.05 ** 2), yaw=yaw, yaw_var=0.1 ** 2, size=size.copy(),
                      observations=5, first_seen=self.stamp, last_seen=self.stamp, existence=0.9)
        track.voxels = _voxelize(piece)
        track.bottom_seen = True
        self.tracks[track.id] = track


def _fold_furniture_slices(self, cam_p: np.ndarray) -> None:
    """Fold a ``box`` that is the upper half of a cabinet, sideboard or counter back into it.

    The segmenter names that half ``box`` while the furniture keeps its own name. The slice's
    centre lies in the furniture's footprint and it does not rise above the furniture; a box
    standing on the top does, and stays a separate track. The ``box`` votes are not copied, so
    they cannot relabel the furniture."""
    hosts = ("cabinet", "sideboard", "counter", "table", "drawer")
    for small in list(self.tracks.values()):
        if small.id not in self.tracks or small.held or small.carried or small.perceived_category != "box":
            continue
        host = None
        for big in self.tracks.values():
            if big.id == small.id or big.held or big.category not in hosts or big.footprint < 0.4:
                continue
            if small.footprint < 0.45 * big.footprint or not _inside(big, small.pos, 0.08):
                continue
            if small.top() > big.top() + 0.06 or small.bottom() > big.top() + 0.05:
                continue  # it stands on the top, or floats clear of it
            if small.top() < big.bottom() + 0.1:
                continue
            if host is None or big.footprint > host.footprint:
                host = big
        if host is None:
            continue
        if small.voxels is not None:
            host.voxels = self._union(host.voxels, small.voxels)
        _absorb_span(host, small)
        host.observations += small.observations
        host.existence = max(host.existence, small.existence)
        self._drop(small, "merged: slice of the furniture", into=host)
        if host.voxels is not None:
            self._rebuild_geometry(host, cam_p, 2.0)


def _drop_support_top_drawers(self) -> None:
    """Drop a short wide ``drawer`` sitting on a support beside an object already tracked.

    A closed drawer is inside the furniture, so its base is well below the top. A shallow slab
    of the support's own top, shorter than a drawer and centred within 25 cm of a cup, bowl,
    plate, mug or glass, is that top boxed again. A taller track on a table, away from that
    tableware, stays: the green bowl is boxed about 22 cm tall and is the object. A tall box
    inside a counter or table and within 25 cm of that tableware is the counter face. A slab
    wider than 0.75 m is dropped only when it sits on that top; an open drawer is that long
    and stays. A drawer completed from the top band of a sideboard, past that sideboard's end
    and up near its top, is dropped; an open drawer is lower and stays."""
    hosts = [t for t in self.tracks.values()
             if t.category in ("counter", "table", "cabinet", "sideboard") and t.footprint >= 0.4]
    small = [t for t in self.tracks.values()
             if t.category in ("cup", "bowl", "plate", "mug", "wine_glass") and t.footprint < 0.3]
    for track in list(self.tracks.values()):
        if track.held or track.carried or track.category != "drawer" or track.footprint < 0.3:
            continue
        base = track.bottom()
        on_top = any(_inside(host, track.pos, 0.08) and abs(base - host.top()) <= 0.08
                     for host in hosts if host.id != track.id)
        beside = any(float(np.linalg.norm(track.pos[:2] - other.pos[:2])) <= 0.25 for other in small)
        wide = track.footprint > 0.75
        shallow_or_wide = float(track.size[2]) < 0.16 or wide
        # A tall box inside the counter, next to a bowl, is the counter face. A drawer in a
        # cabinet or sideboard has no cup or bowl beside it, so it stays.
        in_counter = any(host.category in ("counter", "table") and _inside(host, track.pos, 0.05)
                         for host in hosts if host.id != track.id)
        # The sideboard's top band, completed out to a drawer's size, lands past the
        # sideboard's end and up near its top. An open drawer slides out at drawer height.
        # A pulled drawer leaves the carcass. That is the open drawer, not a completed edge.
        opened = self.drawer_opening(track) >= 0.08 or track.id in self._opened_drawers
        past_end = (not opened) and any(
            host.category in ("cabinet", "sideboard", "counter")
            and float(np.linalg.norm(track.pos[:2] - host.pos[:2])) < 1.2
            and host.top() - float(track.pos[2]) <= 0.12
            and not _inside(host, track.pos, 0.05)
            for host in hosts if host.id != track.id)
        if (shallow_or_wide and on_top and (beside or wide)) or (in_counter and beside and not wide) or past_end:
            self._drop(track, "support top boxed as a drawer" if not past_end else
                       "drawer completed past the furniture")


def _spawn_shed(self) -> None:
    """Turn points peeled off the top of furniture into their own tracks.

    The peel stops a bowl from lifting the counter's box. Those points are the bowl, and
    dropping them is how a look-around loses it.
    """
    spawned = 0
    while self._shed and spawned < 6:
        pts = self._shed.pop(0)
        for core in _shed_cores(pts):
            if spawned >= 6:
                break
            centre, size, yaw = box_of(core, trim=0.01)
            if any(float(np.linalg.norm(t.pos[:2] - centre[:2])) < 0.15 and t.footprint < 0.35
                   for t in self.tracks.values()):
                continue
            bottom = float(centre[2] - size[2] / 2)
            probs = self.category_probs(size, bottom, np.zeros(3), 0.0, True, None)
            track = Track(id=f"e:{next(self._ids)}", category_counts=dict(probs), pos=centre.copy(),
                          var=np.full(3, 0.05 ** 2), yaw=float(yaw), yaw_var=0.1 ** 2, size=size.copy(),
                          observations=3, first_seen=self.stamp, last_seen=self.stamp)
            track.voxels = _voxelize(core)
            track.bottom_seen = True
            self.tracks[track.id] = track
            self._rebuild_geometry(track, centre, 2.0)
            spawned += 1


def _drop_false_chairs(self) -> None:
    """Drop a chair that cannot be one: it does not stand on the floor, or its centre lies in furniture.

    The chair prior stands on the floor and is about 0.9 m tall. A few centimetres of cabinet
    top, or the open drawer face, takes that name and then blocks the close."""
    hosts = [t for t in self.tracks.values()
             if t.category in ("cabinet", "sideboard", "drawer") and t.footprint >= 0.3]
    for track in list(self.tracks.values()):
        if track.held:
            continue
        # The open cabinet, seen from the side, is named a table. That table sits in
        # front of the drawer and the close refuses to shut it.
        if track.category == "table" and any(
                host.category in ("cabinet", "sideboard")
                and float(np.linalg.norm(track.pos[:2] - host.pos[:2])) < 0.55
                for host in hosts):
            self._drop(track, "furniture called a table")
            continue
        if track.category != "chair":
            continue
        if (float(track.size[2]) < 0.15 and track.footprint < 0.35
                and self._beside_drawer(track.pos)):
            track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}
            continue
        if track.footprint > 0.55:
            self._drop(track, "furniture called a chair")
            continue
        if float(track.size[2]) < 0.35 or track.bottom() > 0.20:
            self._drop(track, "not a chair: it does not stand on the floor")
            continue
        if any(_inside(host, track.pos, 0.05) for host in hosts):
            self._drop(track, "furniture called a chair")
            continue
        # The open drawer and the cabinet face land just in front of the box. That chair
        # blocks the close, and neither scene has a chair of its own there.
        if any(float(np.linalg.norm(track.pos[:2] - host.pos[:2])) < 0.50 for host in hosts):
            self._drop(track, "furniture called a chair")
            continue
        if any(other.category == "table" and other.id != track.id and _inside(other, track.pos, 0.05)
               for other in self.tracks.values()):
            self._drop(track, "furniture called a chair")


def _contents_of_open_drawers(self) -> None:
    """Points standing on an open drawer's floor are the things inside it, not the drawer.

    A closed front is a panel. Once the drawer is pulled out, a compact cluster above its
    floor is its own track.
    """
    for drawer in list(self.tracks.values()):
        if drawer.category != "drawer" or drawer.voxels is None or drawer.held:
            continue
        if self.drawer_opening(drawer) >= 0.08:
            self._opened_drawers.add(drawer.id)
        # Seating puts the drawer back on the carcass while the look is still in it, which
        # used to skip the peel and leave the pistol inside the drawer cloud.
        if drawer.id not in self._opened_drawers:
            continue
        cloud = _points(drawer.voxels)
        if len(cloud) < 30:
            continue
        floor = float(np.percentile(cloud[:, 2], 30))
        # The pistol is only a few centimetres thick, so it sits in the floor band.
        raised = cloud[cloud[:, 2] >= floor + 0.008]
        for core in _shed_cores(raised):
            centre, size, yaw = box_of(core, trim=0.01)
            if any(float(np.linalg.norm(t.pos[:2] - centre[:2])) < 0.12 and t.footprint < 0.35
                   and t.id != drawer.id for t in self.tracks.values()):
                continue
            if float(min(size[0], size[1])) < DRAWER_BOARD_M and not _inside(drawer, centre, -DRAWER_BOARD_M):
                continue  # the drawer's own back or side board rises above its floor too
            bottom = float(centre[2] - size[2] / 2)
            probs = self.category_probs(size, bottom, np.full(3, 0.5), 0.0, True, None)
            track = Track(id=f"e:{next(self._ids)}", category_counts=dict(probs), pos=centre.copy(),
                          var=np.full(3, 0.04 ** 2), yaw=float(yaw), yaw_var=0.1 ** 2, size=size.copy(),
                          observations=3, first_seen=self.stamp, last_seen=self.stamp)
            track.voxels = _voxelize(core)
            track.bottom_seen = True
            self.tracks[track.id] = track


def _drop_furniture_edges(self) -> None:
    """Drop a sliver of a cabinet and a bowl or unknown painted on its top edge.

    The top rail is a few centimetres of the cabinet. It is not a second cabinet, and a
    bowl-sized patch of it is not a bowl. An object standing on the top sits above the rail.
    """
    hosts = [t for t in self.tracks.values()
             if t.category in ("cabinet", "sideboard") and float(t.size[2]) > 0.4]
    for track in list(self.tracks.values()):
        if track.held or track.id not in self.tracks:
            continue
        thin = float(min(track.size[0], track.size[1]))
        if track.category in ("cabinet", "sideboard") and (float(track.size[2]) < 0.10 or thin < 0.25):
            fuller = any(other.id != track.id and other.category == track.category
                         and float(other.size[2]) > 0.4 and other.footprint > track.footprint
                         and float(np.linalg.norm(other.pos[:2] - track.pos[:2])) < 0.6
                         for other in self.tracks.values())
            if fuller:
                self._drop(track, "slice of the furniture")
            continue
        if track.category == "pill_bottle" and float(track.size[2]) < 0.06:
            self._drop(track, "pill flatter than the bottle")
            continue
        if track.category not in ("bowl", "plate", "unknown") or track.footprint >= 0.45:
            continue
        for host in hosts:
            if not _inside(host, track.pos, 0.0):
                continue
            if track.category == "unknown" and float(track.size[2]) < 0.04:
                if (self._beside_drawer(track.pos) and float(max(track.size[0], track.size[1])) < 0.25
                        and not self._under_drawer_floor(track)):
                    track.category_counts = {"pistol": float(min(max(track.observations, 1), 20))}
                    continue
                self._drop(track, "thin unknown on the furniture")
                break
            gap = host.top() - track.bottom()
            if 0.02 < gap < 0.20:
                self._drop(track, "edge of the furniture")
                break


def _drop_inside_shut_furniture(self) -> None:
    """Drop a small track that sits in the carcass band of shut furniture, unless it is a
    content the drawer closed on (:meth:`_inside_shut_furniture`).

    A drawer closes on a content only after the robot has moved that drawer. A content name
    on furniture whose drawers the robot never moved is the handle or the drawer gap.
    """
    for track in list(self.tracks.values()):
        if track.held or track.carried or track.pinned or track.id not in self.tracks:
            continue
        if track.category in ("drawer", "cabinet", "sideboard", "counter", "table", "wall"):
            continue
        if _beside_moved_drawer(self, track.pos):
            if any(name in _CONTENT for name in track.semantic_counts):
                continue  # the segmenter named it a content; the drawer closed on it
            if track.category in _CONTENT and self._in_closed_drawer(track):
                continue
        if self._inside_shut_furniture(track.pos, track.size, track.footprint):
            self._drop(track, "inside shut furniture")


def _beside_moved_drawer(self, centre: np.ndarray) -> bool:
    """Whether a drawer the robot has pulled out or pushed back (:meth:`shift`) is within
    1 m of ``centre`` in plan: the reach inside which :meth:`_host_drawer_open` takes a
    drawer as the furniture's own. A box that only measures as open does not count."""
    return any(drawer.category == "drawer" and self._moved_by_robot(drawer)
               and float(np.linalg.norm(drawer.pos[:2] - centre[:2])) < 1.0
               for drawer in self.tracks.values())


def _seat_swollen_drawer(self) -> None:
    """Put a drawer that includes the carcass back in the band under the top.

    A drawer front is about 22 cm. A box twice that tall has its centre in the carcass,
    and the handle plan then misses. The top slab of the furniture stays above the drawer.
    """
    proto = prototype("drawer")
    if proto is None:
        return
    height = float(proto[2])
    for track in self.tracks.values():
        if track.held or track.category != "drawer" or float(track.size[2]) <= 0.30:
            continue
        if self.drawer_opening(track) >= 0.08:
            continue
        host = self._furniture_of(track)
        if host is None:
            continue
        centre_z = host.top() - 0.03 - height / 2.0
        if not (host.bottom() < centre_z < host.top()):
            continue
        track.size = track.size.copy()
        track.size[2] = height
        track.pos = track.pos.copy()
        track.pos[2] = centre_z


def _recede_facing_excess(self, cam_p: np.ndarray) -> None:
    """Shift a near face back to the prior, away from the camera.

    Depth noise adds a few centimetres on the side toward the camera, and the centre
    moves with it. The far face is already the object. A side across the view is the
    length of the piece. An open drawer's host is left as the approach measured it.
    """
    cam = np.asarray(cam_p[:2], float)
    for track in list(self.tracks.values()):
        if track.held or track.id not in self.tracks:
            continue
        if track.category in ("cabinet", "sideboard"):
            # Skip only while a drawer is clearly pulled out. A shut drawer seated on the
            # front still reads a few centimetres of opening and must not block the recede.
            if any(d.category == "drawer" and not d.held and self._furniture_of(d) is track
                   and self.drawer_opening(d) >= 0.15
                   for d in self.tracks.values()):
                continue
        if track.category == "cup":
            if not self._stands_on_counter(track.pos, track.bottom()):
                continue
        elif track.category not in ("cabinet", "sideboard", "counter", "table", "drawer"):
            continue
        proto = prototype(track.category)
        if proto is None:
            continue
        away = np.asarray(track.pos[:2], float) - cam
        norm = float(np.linalg.norm(away))
        if norm < 0.3:
            continue
        view = away / norm
        yaw = float(track.yaw)
        directions = (
            np.array([math.cos(yaw), math.sin(yaw)]),
            np.array([-math.sin(yaw), math.cos(yaw)]),
        )
        align = [abs(float(view @ direction)) for direction in directions]
        axis = 0 if align[0] >= align[1] else 1
        if align[axis] < 0.7:
            continue
        long_axis = 0 if float(track.size[0]) >= float(track.size[1]) else 1
        # Cabinet and sideboard are seen from the front: the camera axis is the shallow depth.
        if track.category in ("cabinet", "sideboard"):
            want = float(min(proto[0], proto[1]))
            limit = 0.25
        else:
            want = float(proto[0] if axis == long_axis else proto[1])
            limit = 0.10
        excess = float(track.size[axis]) - want
        if excess < 0.02 or excess > limit:
            continue
        direction = directions[axis]
        sign = 1.0 if float(view @ direction) >= 0.0 else -1.0
        track.size = track.size.copy()
        track.size[axis] = want
        track.pos = track.pos.copy()
        track.pos[:2] = track.pos[:2] + direction * sign * (excess / 2.0)


def _drop_wall_edges(self) -> None:
    """Drop a floor-standing unknown as tall as a wall and only a few decimetres thick.

    The corner where two walls meet is peeled off a wall and spawned as its own track.
    It is not an object in the room.
    """
    for track in list(self.tracks.values()):
        if track.held or track.category != "unknown":
            continue
        thin = float(min(track.size[0], track.size[1]))
        if track.bottom() < 0.15 and track.top() >= self.config.wall_like_top and thin < 0.40:
            self._drop(track, "a wall edge, not an object")
        elif thin < 0.32 and track.footprint > 1.4:
            self._drop(track, "a grazing edge, not an object")
    for track in list(self.tracks.values()):
        # A wall is room-sized. A wall-named strip on top of a piece of furniture is the far
        # edge of its top, and it would be scored against the objects around it.
        if track.held or track.category != "wall" or track.footprint >= 0.9 or float(track.size[2]) >= 0.30:
            continue
        if any(other.category in ("cabinet", "sideboard", "counter", "table") and other.id != track.id
               and _inside(other, track.pos, 0.10) and track.bottom() >= other.top() - 0.10
               for other in self.tracks.values()):
            self._drop(track, "a strip of the furniture top called a wall")
    walls = [t for t in self.tracks.values() if t.category == "wall" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category not in ("unknown", "wine_glass"):
            continue
        # The wine glass stands on the table. A swollen wall box can still contain that point.
        if track.category == "wine_glass" and any(
                other.category in ("table", "counter") and other.id != track.id
                and _inside(other, track.pos, 0.0)
                and abs(track.bottom() - other.top()) <= 0.08
                for other in self.tracks.values()):
            continue
        if any(_against_wall(track, wall) for wall in walls) or _in_wall_corner(track, walls):
            self._drop(track, "a wall edge, not an object")
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "wine_glass":
            continue
        # A stem-shaped smear inside the sideboard is not the glass on the table.
        # A wide smear inside the sideboard is not the glass on the table. A bottle is
        # thinner than this on its short side, and dropping it removes the perfume.
        if float(min(track.size[0], track.size[1])) <= 0.09:
            continue
        if any(other.category in ("sideboard", "cabinet", "drawer") and other.id != track.id
               and _inside(other, track.pos, 0.0)
               and float(track.pos[2]) < other.top() - 0.05
               for other in self.tracks.values()):
            self._drop(track, "a glass inside the furniture")
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category not in ("cup", "bowl", "mug"):
            continue
        if any(other.category in ("table", "counter", "sideboard") and other.id != track.id
               and _inside(other, track.pos, 0.0)
               and abs(track.bottom() - other.top()) <= 0.08
               for other in self.tracks.values()):
            continue
        # The wall's measured box is thick. Only a centre on the wall's own plane is the edge.
        if any(_on_wall_plane(track, wall) for wall in walls):
            self._drop(track, "a wall edge, not an object")
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "counter":
            continue
        if float(min(track.size[0], track.size[1])) >= 0.25:
            continue
        if any(_against_wall(track, wall) for wall in walls):
            self._drop(track, "a wall edge, not an object")
    for track in list(self.tracks.values()):
        # Whatever a sliver was named: an object has a thickness, so its centre stands off the
        # wall's surface, and one that is real is seen again. A young box centred on the
        # surface itself, resting on nothing, is the wall's foot or its corner.
        if track.id not in self.tracks or track.held or track.carried or track.footprint >= 0.45:
            continue
        if track.observations >= ESTABLISHED_VIEWS or track.category in _FURNITURE_CAP + ("wall", "drawer"):
            continue
        if self.support_of(track) is None and any(_on_wall_plane(track, wall) for wall in walls):
            self._drop(track, "a wall edge, not an object")


def _seat_against_the_wall(self) -> None:
    """Sit a sideboard or cabinet back against the wall it already touches.

    The open drawer swells the measured depth toward the camera, and the centre follows.
    The back face is the one a few centimetres off the wall. It goes onto the wall's inner
    face and the depth becomes the prior, and anything standing in that piece moves with it.
    """
    walls = [t for t in self.tracks.values() if t.category == "wall" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.category not in ("sideboard", "cabinet"):
            continue
        if track.held or track.pinned:
            continue
        proto = prototype(track.category)
        if proto is None:
            continue
        depth = float(min(proto[0], proto[1]))
        yaw = float(track.yaw)
        axes = (
            np.array([math.cos(yaw), math.sin(yaw)]),
            np.array([-math.sin(yaw), math.cos(yaw)]),
        )
        best: tuple[float, np.ndarray, np.ndarray, int] | None = None
        for wall in walls:
            wy = float(wall.yaw)
            normal = np.array([-math.sin(wy), math.cos(wy)])
            half = 0.5 * float(min(wall.size[0], wall.size[1]))
            # A sheet measured on the visible face has its centre on that face. Inflating
            # the half-thickness puts the furniture five centimetres into the room.
            if half > 0.20:
                half = 0.05
            elif track.category == "cabinet" and half <= 0.08:
                # East-wall cabinets need the sheet centre as the face; a 5 cm inset undershoots.
                half = 0.0
            elif half < 0.03:
                half = 0.0
            body = float((track.pos[:2] - wall.pos[:2]) @ normal)
            if abs(body) < half + 0.02:
                continue
            # A short piece of wall seen once has a yaw a couple of degrees off, and its plane
            # carried metres along the wall is a hand's width from the wall there.
            along = abs(float((track.pos[:2] - wall.pos[:2]) @ np.array([math.cos(wy), math.sin(wy)])))
            if along > 0.5 * float(max(wall.size[0], wall.size[1])) + 0.5 * float(max(track.size[0], track.size[1])):
                continue
            outward = normal if body > 0.0 else -normal
            inner = wall.pos[:2] + normal * math.copysign(half, body)
            k = 0 if abs(float(axes[0] @ outward)) >= abs(float(axes[1] @ outward)) else 1
            if abs(float(axes[k] @ outward)) < 0.85:
                continue
            extent = float(track.size[k])
            # A face swollen past the prior by a hand's width still seats; the back is the wall.
            if not (depth - 0.05 <= extent <= depth + 0.28):
                continue
            face = track.pos[:2] - outward * (extent / 2.0)
            gap = float((face - inner) @ outward)
            # Depth noise can box the back face a hand's width past the wall. That gap is
            # negative. Without seating it, the centre stays out in the room.
            if not (-0.22 <= gap <= 0.12):
                continue
            if best is None or gap < best[0]:
                best = (gap, outward, inner, k)
        if best is None:
            continue
        gap, outward, inner, k = best
        if track.category == "cabinet":
            # Face the wall so a later camera recede shrinks depth, not the front width.
            track.yaw = math.atan2(float(outward[1]), float(outward[0])) + math.pi
            if k == 1:
                track.size = track.size.copy()
                track.size[0], track.size[1] = float(track.size[1]), float(track.size[0])
                k = 0
            # Wall centres from a look are often a few centimetres short. A face already near
            # that plane is left for the camera recede; only a clear float into the room or a
            # clear punch through the wall is seated here.
            if not (gap > 0.04 or gap < -0.07):
                continue
            standoff = 0.03
            max_delta = 0.28
        else:
            standoff = 0.0
            max_delta = 0.22
        delta = float((inner + outward * (depth / 2.0 + standoff) - track.pos[:2]) @ outward)
        if not (0.005 < abs(delta) <= max_delta):
            continue
        shift = outward * delta
        old_xy = track.pos[:2].copy()
        old_size = track.size.copy()
        track.pos = track.pos.copy()
        track.pos[:2] = track.pos[:2] + shift
        track.size = track.size.copy()
        track.size[k] = depth
        _shift_what_stood_on(self, track, old_xy, old_size, shift)


def _trim_swollen_table(self) -> None:
    """Cut a table back to its prior, on the side the tabletop does not reach.

    A view from across the room adds the floor beyond the far edge, and that floor is
    below the top. The face with the larger gap between the box and the top is the floor.
    Bowls on the top are not moved: they were measured on their own.
    """
    proto = prototype("table")
    if proto is None:
        return
    long_prior = float(max(proto[0], proto[1]))
    short_prior = float(min(proto[0], proto[1]))
    for track in list(self.tracks.values()):
        if track.held or track.category != "table" or track.voxels is None or len(track.voxels) < 40:
            continue
        pts = _points(track.voxels)
        band = pts[pts[:, 2] >= float(track.top()) - 0.15]
        if len(band) < 25:
            continue
        caps = (long_prior, short_prior) if float(track.size[0]) >= float(track.size[1]) \
            else (short_prior, long_prior)
        pos = track.pos.copy()
        size = track.size.copy()
        changed = False
        for axis in (0, 1):
            extra = float(size[axis]) - caps[axis]
            if extra <= 0.08:
                continue
            lo = float(np.percentile(band[:, axis], 10))
            hi = float(np.percentile(band[:, axis], 90))
            face_lo = float(pos[axis] - size[axis] / 2.0)
            face_hi = float(pos[axis] + size[axis] / 2.0)
            hang_lo = lo - face_lo
            hang_hi = face_hi - hi
            if abs(hang_hi - hang_lo) < 0.04:
                continue
            if hang_hi > hang_lo:
                pos[axis] -= extra / 2.0
            else:
                pos[axis] += extra / 2.0
            size[axis] = caps[axis]
            changed = True
        if changed:
            track.pos = pos
            track.size = size


def _shift_what_stood_on(self, host: Track, old_xy: np.ndarray, old_size: np.ndarray,
                         shift: np.ndarray) -> None:
    """Move a small track that was inside ``host`` by the same correction as the host.

    Only a track this update measured moves: it was placed in the same view that swelled the
    host. One that was not seen, such as a content of the shut drawer, keeps the place it
    already has; every later view swells the host again, and following each correction
    would walk it through the back of the piece. A content of a pulled-out drawer stands in
    front of the piece: the box that took it in is the piece swollen over its open drawer,
    and the next view of that content, where it stands, would start a second track."""
    yaw = float(host.yaw)
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    for other in list(self.tracks.values()):
        if other.id == host.id or other.held or other.footprint >= 0.40 or other.last_seen < self.stamp:
            continue
        if other.category in ("cabinet", "sideboard", "counter", "table", "wall", "drawer"):
            continue
        if self._in_open_drawer(other):
            continue
        rel = other.pos[:2] - old_xy
        if abs(float(rel @ forward)) > float(old_size[0]) / 2.0 + 0.02:
            continue
        if abs(float(rel @ left)) > float(old_size[1]) / 2.0 + 0.02:
            continue
        other.pos = other.pos.copy()
        other.pos[:2] = other.pos[:2] + shift


def _seat_closed_drawers(self) -> None:
    """Put a closed drawer on the middle of its furniture's front.

    The handle is the middle of that front. A point cloud of the whole face, or of one
    end of it, puts the handle on the wood beside the drawer. A drawer already pulled
    out keeps the position the pull left it in.
    """
    for track in list(self.tracks.values()):
        if track.category != "drawer" or track.held or track.pinned:
            continue
        if track.id in self._opened_drawers and self.drawer_opening(track) >= 0.08:
            continue
        host = self._furniture_of(track)
        if host is None or host.category not in ("sideboard", "cabinet"):
            continue
        # Depth is the plan axis toward the rest of the room. A swollen measurement can
        # make that side the longer one; the longer side is then not the drawer's width.
        yaw = float(host.yaw)
        along_yaw = np.array([math.cos(yaw), math.sin(yaw)])
        across = np.array([-math.sin(yaw), math.cos(yaw)])
        others = [t.pos[:2] for t in self.tracks.values()
                  if t.id != host.id and t.footprint >= 0.4 and t.bottom() < 0.15
                  and t.category not in ("wall", "drawer")]
        if others:
            middle = np.mean(np.stack(others), axis=0)
        else:
            middle = np.array([float(self.odometry.get("x", 0.0)), float(self.odometry.get("y", 0.0))])
        to_room = middle - host.pos[:2]
        if abs(float(to_room @ along_yaw)) >= abs(float(to_room @ across)):
            depth_axis, long_axis = along_yaw, across
            measured_depth = float(host.size[0])
        else:
            depth_axis, long_axis = across, along_yaw
            measured_depth = float(host.size[1])
        if float(to_room @ depth_axis) < 0.0:
            depth_axis = -depth_axis
        host_prior = prototype(host.category)
        if host_prior is not None:
            # The measured depth includes the open drawer. The prior is the carcass.
            host_depth = min(float(host_prior[0]), float(host_prior[1]))
        else:
            host_depth = measured_depth
        centre_depth = float((track.pos[:2] - host.pos[:2]) @ depth_axis)
        # A closed drawer's centre is the front face, at the host's front. A pull moves
        # that centre out past the front.
        if centre_depth > host_depth / 2 + 0.05:
            continue
        proto = prototype("drawer")
        if proto is None:
            continue
        drawer_long, drawer_depth, _height = proto
        # The box centre sits on the carcass centre, 3 cm toward the room: the handle
        # projects past the front and the back panel stops short of the back wall.
        centre_xy = host.pos[:2] + depth_axis * 0.03
        span = float(max(track.size[0], track.size[1]))
        # Already on the handle's centre. Still clamp the plan to the prior: a swollen depth
        # reads as an opening and then blocks the host's recede.
        if float(np.linalg.norm(track.pos[:2] - centre_xy)) <= 0.04 and span <= 0.60:
            track.size = np.array([drawer_long, drawer_depth, float(track.size[2])])
            self._clip_voxels(track, 0.05)
            continue
        track.pos[0] = float(centre_xy[0])
        track.pos[1] = float(centre_xy[1])
        track.yaw = math.atan2(float(long_axis[1]), float(long_axis[0]))
        track.size = np.array([drawer_long, drawer_depth, float(track.size[2])])
        # The points outside the seated box are the furniture face around the drawer. Left
        # in the cloud, the next view would rebuild the swollen box; once the drawer is
        # pulled out the seat no longer corrects it.
        self._clip_voxels(track, 0.05)


def reconcile(self, cam_p):
    _dedupe_furniture(self, cam_p)
    _fold_furniture_slices(self, cam_p)
    _seat_against_the_wall(self)
    _trim_swollen_table(self)
    _seat_closed_drawers(self)
    _drop_support_top_drawers(self)
    _join_abutting_furniture(self, cam_p)
    _drop_false_chairs(self)
    _drop_inside_shut_furniture(self)
    _drop_furniture_edges(self)
    _drop_wall_edges(self)
    _seat_swollen_drawer(self)
    _recede_facing_excess(self, cam_p)


def finalize(self, cam_p):
    _drop_inside_shut_furniture(self)
    _drop_false_chairs(self)
    _seat_swollen_drawer(self)
    _seat_closed_drawers(self)
    _seat_against_the_wall(self)
    _recede_facing_excess(self, cam_p)

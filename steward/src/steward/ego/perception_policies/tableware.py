"""Optional tableware interpretation passes, run only when selected."""
from __future__ import annotations

import math

import numpy as np

from steward.ego.estimator import (
    ESTABLISHED_VIEWS,
    TABLEWARE,
    TABLEWARE_EDGE_M,
    Track,
    _content_named,
    _densest_window,
    _footprint_fill,
    _inside,
    _median_of_closer_views,
    _points,
    _tight_bowl_views,
    _voxelize,
    box_of,
    max_long_extent,
    oversized_bowl_core,
    prototype,
    raised_object_points,
)


def _merge_rim_fragments(self) -> None:
    """Fold a sparse tableware track into the fuller neighbour that covers it.

    A prompt on a wide bowl's rim returns the rim arc as reliably as another view returns the
    whole bowl, so the arc becomes a track with existence as high as the bowl's — and a grasp
    aimed at its centre misses by the bowl's radius. What marks the arc is its footprint: a
    ring fills a fraction of its own box that a whole vessel fills most of."""
    tracks = [t for t in self.tracks.values()
              if not t.held and t.footprint < 0.45 and t.bottom() > 0.2 and t.voxels is not None]
    fills = {t.id: _footprint_fill(_points(t.voxels), t.pos, t.size, t.yaw) for t in tracks}
    for thin in tracks:
        if thin.id not in self.tracks or fills.get(thin.id, 1.0) >= 0.45 or _content_named(thin):
            continue  # a pistol is flat, so its box looks empty; it is not a bowl's rim
        host = None
        for other in tracks:
            if other.id == thin.id or other.id not in self.tracks or other.footprint < thin.footprint * 1.2:
                continue
            if fills.get(other.id, 0.0) < 0.55:
                continue
            if abs(other.pos[2] - thin.pos[2]) > 0.12:
                continue
            if float(np.linalg.norm(other.pos[:2] - thin.pos[:2])) > 0.5 * other.footprint:
                continue
            if not _inside(other, thin.pos, 0.02):
                continue
            host = other
            break
        if host is not None:
            host.observations += thin.observations
            host.existence = max(host.existence, thin.existence)
            self._drop(thin, "merged: rim fragment into the whole vessel", into=host)


def _drop_false_tableware(self) -> None:
    """Drop a bowl longer than the bowl prior allows, a bowl thinner in plan than a bowl, and
    tableware the segmenter only called a drawer.

    The counter's near edge can be boxed as a bowl. :func:`max_long_extent` is that prior's
    longest side, not the widest bowl measured in one room. A patch of an open drawer that
    the segmenter names only ``drawer`` is completed to a plate and kept after the drawer
    shuts, because a closed drawer is not evidence of absence."""
    drawers = [t for t in self.tracks.values() if t.category == "drawer"]
    # The far lip of a counter is a wide shallow unknown. A cup on that counter is about 10 cm across.
    for track in list(self.tracks.values()):
        if track.held or track.category != "unknown":
            continue
        long = float(max(track.size[0], track.size[1]))
        if long < 0.32 or float(track.size[2]) > 0.12:
            continue
        if any(other.category in ("counter", "table") and other.id != track.id
               and _inside(other, track.pos, 0.0)
               and other.top() - 0.06 <= track.bottom() <= other.top() + 0.08
               for other in self.tracks.values()):
            self._drop(track, "a strip of the support")
    # Tableware stands on its support, centre and all. A bowl read at the far edge of the
    # frame, with its centre past the edge of the table beside it, is that edge, not a bowl.
    supports = [t for t in self.tracks.values()
                if t.category in ("counter", "table") and t.observations >= ESTABLISHED_VIEWS]
    for track in list(self.tracks.values()):
        if track.held or track.carried or track.pinned or track.category not in TABLEWARE:
            continue
        if track.bottom() < 0.3:
            continue  # on the floor or a low shelf, not beside a table top
        beside = [s for s in supports if abs(track.bottom() - s.top()) <= 0.12
                  and float(np.linalg.norm(track.pos[:2] - s.pos[:2])) < 0.5 * s.footprint + 0.3
                  and s.observations > track.observations]
        if beside and not any(_inside(s, track.pos, TABLEWARE_EDGE_M) for s in beside):
            self._drop(track, "tableware past the edge of its support")
    # The smallest bowl is 11 cm across. A smaller round box is a cup that the segmenter
    # called a bowl; left as a bowl it is merged with the counter strip beside it.
    for track in list(self.tracks.values()):
        if track.held or track.category != "bowl":
            continue
        long = float(max(track.size[0], track.size[1]))
        short = float(min(track.size[0], track.size[1]))
        height = float(track.size[2])
        if long <= 0.11 and short >= 0.05 and 0.07 <= height <= 0.14:
            track.category_counts = {"cup": float(min(max(track.observations, 1), 20))}
    for track in list(self.tracks.values()):
        if track.held or track.category not in ("bowl", "plate", "cup"):
            continue
        long = float(max(track.size[0], track.size[1]))
        cap = max_long_extent("bowl")
        if (track.category == "bowl" and cap is not None and long > cap and track.voxels is not None
                and track.semantic_counts.get("bowl", 0.0) > 0.0):
            # The box is the bowl plus a strip of the counter. Cut back to the cluster that
            # stands on that strip before deciding the track is not a bowl.
            pts = _points(track.voxels)
            core = raised_object_points(pts)
            if core is None:
                core = oversized_bowl_core(pts)
            if core is not None:
                centre, size, yaw = box_of(core, trim=0.01)
                if float(max(size[0], size[1])) <= cap:
                    track.voxels = _voxelize(core)
                    track.pos, track.size, track.yaw = centre, size, yaw
                    long = float(max(track.size[0], track.size[1]))
        if track.category == "bowl" and cap is not None and long > cap:
            # A segmenter bowl whose short side is still a bowl's can carry a strip of the
            # table and stay longer than the prior. A counter edge the prior alone called a
            # bowl has no segmenter score, or is only a few centimetres thick, and goes.
            short = float(min(track.size[0], track.size[1]))
            named_bowl = track.semantic_counts.get("bowl", 0.0) > 0.0 and short >= 0.12
            smaller = any(
                other.category == "bowl" and other.id != track.id
                and float(max(other.size[0], other.size[1])) <= cap
                and float(np.linalg.norm(other.pos[:2] - track.pos[:2])) < 0.20
                for other in self.tracks.values())
            if smaller or not named_bowl:
                self._drop(track, "bowl longer than the bowl prior allows")
                continue
            axis = 0 if float(track.size[0]) >= float(track.size[1]) else 1
            track.size = track.size.copy()
            track.size[axis] = float(cap)
            continue
        # A bowl is round in plan. A few centimetres of thickness is the lip of a cabinet
        # seen edge-on, and that lip is close enough to a drawer to take its match. A cup is
        # 8 cm across and a partial view of it measures about 7 cm, so the lip test stays
        # under that.
        if track.category == "bowl" and float(min(track.size[0], track.size[1])) < 0.06:
            self._drop(track, "edge of a cabinet, thinner than a bowl")
            continue
        if track.category == "bowl" and float(track.size[2]) > 0.10 and any(
                other.category == "table" and _inside(other, track.pos, 0.0)
                and abs(track.bottom() - other.top()) <= 0.06
                for other in self.tracks.values()):
            # The bowl is about 6 cm tall. The extra height is the table boxed with it,
            # and that extra lifts the centre.
            bottom = track.bottom()
            track.size = track.size.copy()
            track.size[2] = 0.07
            track.pos = track.pos.copy()
            track.pos[2] = bottom + 0.035
        # A bowl's prior is round. A box more than twice as long as it is wide is a strip of
        # the counter. The cup is often inside that strip; cut it out when nothing else is there.
        short = float(min(track.size[0], track.size[1]))
        if track.category == "bowl" and 0.0 < short <= 0.12 and long > 2.0 * short:
            if not _recover_object_in_strip(self, track):
                self._drop(track, "a strip of the support boxed as a bowl")
                continue
        if track.category == "bowl" and any(
                other.category == "cup" and float(np.linalg.norm(other.pos[:2] - track.pos[:2])) < 0.10
                for other in self.tracks.values()):
            self._drop(track, "a cup's body boxed as a bowl")
            continue
        plate_cap = max_long_extent("plate")
        if track.category == "plate" and plate_cap is not None and long > plate_cap:
            self._drop(track, "plate longer than the plate prior allows")
            continue
        # A bowl about 14 cm across is only a few centimetres tall. The plate prior is wider.
        height = float(track.size[2])
        if (track.category == "plate" and 0.10 <= long <= 0.18 and 0.025 <= height <= 0.08
                and any("support-surface" in other.affordances and other.id != track.id
                        and _inside(other, track.pos, 0.0)
                        and other.top() - 0.05 <= float(track.pos[2]) <= other.top() + 0.08
                        for other in self.tracks.values())):
            track.category_counts = {"bowl": float(min(max(track.observations, 1), 20))}
            continue
        # A plate is about 2 cm thick, so its top sits that far above the surface.
        # A box whose top is within about a centimetre of the surface is the surface itself.
        if track.category == "plate" and any(
                "support-surface" in other.affordances and other.id != track.id
                and _inside(other, track.pos, 0.0) and track.top() < other.top() + 0.012
                for other in self.tracks.values()):
            # A bowl about 14 cm across is only a few centimetres tall, so its top sits on
            # the table the way a patch of the tabletop does. A tabletop patch is wider.
            height = float(track.size[2])
            if 0.10 <= long <= 0.18 and 0.025 <= height <= 0.08:
                track.category_counts = {"bowl": float(min(max(track.observations, 1), 20))}
            else:
                self._drop(track, "the support surface boxed as a plate")
            continue
        if track.category == "plate" and not any(
                "support-surface" in other.affordances and other.id != track.id
                and _inside(other, track.pos, 0.0)
                and other.top() - 0.05 <= float(track.pos[2]) <= other.top() + 0.05
                for other in self.tracks.values()):
            self._drop(track, "a plate that is not standing on a surface")
            continue
        counts = track.semantic_counts
        if not counts or any(name != "drawer" and score > 0.0 for name, score in counts.items()):
            continue
        if any(float(np.linalg.norm(track.pos[:2] - d.pos[:2])) < 0.45 for d in drawers):
            self._drop(track, "drawer interior boxed as tableware")


def _recover_object_in_strip(self, track: Track) -> bool:
    """Keep the compact object inside a long thin bowl, and drop the strip when one is already tracked.

    :returns: true when ``track`` is now that object.
    """
    near = any(
        other.id != track.id and other.category in ("cup", "mug", "bowl")
        and float(max(other.size[0], other.size[1])) <= 2.0 * float(min(other.size[0], other.size[1]))
        and float(np.linalg.norm(other.pos[:2] - track.pos[:2])) < 0.25
        for other in self.tracks.values())
    if near or track.voxels is None:
        return False
    pts = _points(track.voxels)
    core = raised_object_points(pts)
    if core is None:
        core = oversized_bowl_core(pts)
    if core is None:
        core = _densest_window(pts)
    if core is None:
        return False
    centre, size, yaw = box_of(core, trim=0.01)
    long = float(max(size[0], size[1]))
    short = float(min(size[0], size[1]))
    if short <= 0.0 or long > 2.0 * short or long > 0.20 or float(size[2]) < 0.04:
        return False
    # The cut keeps the rim. A cup-sized plan stands on the surface under it at the
    # cup's own height; the depth behind the glass is not the glass.
    if long <= 0.12 and float(size[2]) < 0.10:
        size = size.copy()
        size[2] = 0.10
        level = self._resting_level(track, centre, float(centre[2] - size[2] / 2))
        if level is not None:
            centre = centre.copy()
            centre[2] = level + float(size[2]) / 2
    track.voxels = _voxelize(core)
    track.pos, track.size, track.yaw = centre, size, yaw
    color = track.mean_rgb if track.mean_rgb is not None else np.full(3, 0.5)
    probs = self.category_probs(size, float(centre[2] - size[2] / 2), color, track.mean_invalid,
                                True, None)
    if probs:
        weight = float(min(max(track.observations, 1), 20))
        track.category_counts = {k: v * weight for k, v in probs.items()}
    return True


def _prefer_tight_bowl_views(self) -> None:
    """A bowl grown out to the prior's largest size takes the centre of its smaller views.

    The smaller views are the bowl. The large box includes the table beside it, and that
    centre is what the match then uses. A smaller view is round in plan, as a bowl is
    (:func:`_tight_bowl_views`): a sliver of a large bowl cut by the edge of the frame is
    smaller too, and two of those would put the whole bowl on its rim.
    """
    for track in self.tracks.values():
        if track.held or track.category != "bowl":
            continue
        if float(max(track.size[0], track.size[1])) <= 0.26 or len(track.recent) < 2:
            continue
        tight = _tight_bowl_views(track)
        if len(tight) < 2:
            continue
        track.pos = np.median([row[0] for row in tight], axis=0)
        track.size = np.median([row[1] for row in tight], axis=0)


def _pull_bowl_off_the_lip(self, cam_p: np.ndarray) -> None:
    """Keep the near face of a bowl that was boxed together with the far lip of its support.

    The wide camera paints that lip and the bowl as one flat slab, so the centre sits on the
    lip. Two tight views already say where the bowl is; two bowl-sized views give the box
    back its size and centre. Without them, the face nearer the camera is the bowl, and the
    side that reaches the far end of the counter or table is the lip.
    """
    cam = np.asarray(cam_p[:2], float)
    kept = 0.17
    for track in self.tracks.values():
        if track.held or track.category != "bowl":
            continue
        if float(max(track.size[0], track.size[1])) <= 0.32:
            continue
        tight = _tight_bowl_views(track)
        if len(tight) >= 2:
            continue
        bowl_sized = [row for row in track.recent if float(max(row[1][0], row[1][1])) <= 0.32]
        if len(bowl_sized) >= 2:
            # The views are a bowl; only the box drawn around their union, or around a cloud
            # merged in from a smear, is wider than one. Those views are the bowl.
            centre, size = _median_of_closer_views(bowl_sized)
            track.pos = track.pos.copy()
            track.pos[:2] = centre[:2]
            track.size = track.size.copy()
            track.size[:2] = size[:2]
            continue
        support = _support_under_bowl(self, track)
        if support is None:
            continue
        rel = cam - np.asarray(support.pos[:2], float)
        yaw = float(support.yaw)
        directions = (
            np.array([math.cos(yaw), math.sin(yaw)]),
            np.array([-math.sin(yaw), math.cos(yaw)]),
        )
        short = 0 if float(support.size[0]) <= float(support.size[1]) else 1
        depth = directions[short]
        sign_far = -1.0 if float(rel @ depth) >= 0.0 else 1.0
        lip = np.asarray(support.pos[:2], float) + depth * sign_far * float(support.size[short]) / 2.0
        far = _bowl_face(self, track, depth, sign_far)
        if float(depth @ (lip - far)) > 0.10:
            continue
        near = _bowl_face(self, track, depth, -sign_far)
        centre = near + depth * sign_far * (kept / 2.0)
        track.pos = track.pos.copy()
        track.pos[:2] = centre
        track.size = track.size.copy()
        track.size[0] = min(float(track.size[0]), kept)
        track.size[1] = min(float(track.size[1]), kept)
        _fill_bowl_voxels(self, track)
        track.recent.clear()
        track.recent.append((track.pos.copy(), track.size.copy(), 1.0))


def _support_under_bowl(self, track: Track) -> Track | None:
    """The counter or table whose top the bowl is standing on."""
    for other in self.tracks.values():
        if other.category not in ("counter", "table") or other.id == track.id:
            continue
        if abs(track.bottom() - other.top()) > 0.08:
            continue
        if _inside(other, track.pos, 0.05):
            return other
    return None


def _bowl_face(self, track: Track, direction: np.ndarray, sign: float) -> np.ndarray:
    """The centre of one horizontal face of ``track`` along ``direction``."""
    yaw = float(track.yaw)
    axes = (
        np.array([math.cos(yaw), math.sin(yaw)]),
        np.array([-math.sin(yaw), math.cos(yaw)]),
    )
    face = np.asarray(track.pos[:2], float)
    for axis, length in zip(axes, (float(track.size[0]), float(track.size[1]))):
        face = face + axis * sign * abs(float(direction @ axis)) * length / 2.0
    return face


def _fill_bowl_voxels(self, track: Track) -> None:
    """Replace the cloud with the box just chosen, so the next view does not grow the lip back."""
    yaw = float(track.yaw)
    axes = (
        np.array([math.cos(yaw), math.sin(yaw), 0.0]),
        np.array([-math.sin(yaw), math.cos(yaw), 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )
    samples = []
    steps = (4, 4, 2)
    for step, axis, length in zip(steps, axes, (float(track.size[0]), float(track.size[1]), float(track.size[2]))):
        samples.append(np.linspace(-length / 2.0, length / 2.0, step))
    grid = np.array(np.meshgrid(*samples, indexing="ij")).reshape(3, -1)
    points = np.asarray(track.pos, float) + grid.T @ np.vstack(axes)
    track.voxels = _voxelize(points)


def _cups_on_the_counter_stay_cups(self) -> None:
    """A wine glass standing on the counter is the cup.

    The stem override names a tall cup a glass. The glass in these rooms stands on the table.
    """
    for track in self.tracks.values():
        if track.held or track.category != "wine_glass":
            continue
        if not self._stands_on_counter(track.pos, track.bottom()):
            continue
        if float(track.size[2]) > 0.10:
            extra = float(track.size[2]) - 0.10
            track.size = track.size.copy()
            track.size[2] = 0.10
            track.pos = track.pos.copy()
            track.pos[2] -= extra / 2.0
        track.category_counts = {"cup": float(min(max(track.observations, 1), 20))}


def _name_unknown_bowls(self) -> None:
    """An unnamed shallow box on a table is a bowl the segmenter did not label.

    The smallest bowl is still about 8 cm across. A drawer content is not renamed here.
    """
    for track in self.tracks.values():
        if track.held or track.category != "unknown" or self._beside_drawer(track.pos):
            continue
        long = float(max(track.size[0], track.size[1]))
        short = float(min(track.size[0], track.size[1]))
        if (track.bottom() > 0.60 and float(track.size[2]) <= 0.09
                and 0.08 <= short <= 0.22 and long <= 0.28):
            track.category_counts = {"bowl": float(min(max(track.observations, 1), 20))}
    for track in self.tracks.values():
        # The blue bowl is often labelled a plate. A real plate is thinner than 3 cm.
        if track.held or track.category != "plate":
            continue
        if float(track.size[2]) < 0.035 or track.bottom() < 0.60:
            continue
        if not any(other.category == "table" and _inside(other, track.pos, 0.05)
                   for other in self.tracks.values()):
            continue
        track.category_counts = {"bowl": float(min(max(track.observations, 1), 20))}
    for track in list(self.tracks.values()):
        # A bowl boxed in the cabinet drawer band is the drawer face, not a dish.
        if track.held or track.category != "bowl" or track.id not in self.tracks:
            continue
        if not any(other.category == "cabinet"
                   and float(np.linalg.norm(track.pos[:2] - other.pos[:2])) < 0.55
                   for other in self.tracks.values()):
            continue
        if track.bottom() > 0.55 and float(track.pos[2]) < 0.75:
            self._drop(track, "a bowl in the cabinet drawer")


def _seat_floating_tableware(self) -> None:
    """Move a full-height cup or mug down onto the surface under it.

    A clear cup keeps its height and still floats: the depth behind the glass is the
    counter, read higher than the glass. Stretching that gap would make the cup as tall
    as a wine glass. A short box is left alone; the rebuild fills a hidden stem downward.
    """
    for track in self.tracks.values():
        if track.held or track.category not in ("cup", "mug"):
            continue
        proto = prototype(track.category)
        if proto is None or float(track.size[2]) < 0.85 * proto[2]:
            continue
        level = self._resting_level(track, track.pos, track.bottom())
        if level is None:
            continue
        gap = track.bottom() - level
        if 0.01 < gap <= 0.12:
            track.pos[2] -= gap


def reconcile(self, cam_p):
    _merge_rim_fragments(self)
    _drop_false_tableware(self)
    _seat_floating_tableware(self)
    _name_unknown_bowls(self)
    _cups_on_the_counter_stay_cups(self)
    _prefer_tight_bowl_views(self)
    _pull_bowl_off_the_lip(self, cam_p)


def finalize(self, cam_p):
    _cups_on_the_counter_stay_cups(self)
    _name_unknown_bowls(self)
    _prefer_tight_bowl_views(self)
    _pull_bowl_off_the_lip(self, cam_p)

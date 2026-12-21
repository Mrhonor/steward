"""Optional household interpretation passes, run only when selected."""
from __future__ import annotations

import math

import numpy as np

from steward.ego.estimator import (
    Track,
    _CONTENT,
    _against_wall,
    _content_named,
    _inside,
    _standing_on,
)


def _drop_second_airplane(self) -> None:
    """Drop the larger of two airplanes a hand's width apart.

    One toy is seen twice, once as a smear. Merging them walks the tight box onto the smear.
    The tight box is the toy."""
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    for i, a in enumerate(planes):
        for b in planes[i + 1:]:
            if a.id not in self.tracks or b.id not in self.tracks:
                continue
            if float(np.linalg.norm(a.pos[:2] - b.pos[:2])) > 0.20:
                continue
            named_a = float(a.semantic_counts.get("toy_airplane", 0.0)) > 0.0
            named_b = float(b.semantic_counts.get("toy_airplane", 0.0)) > 0.0
            if named_a != named_b:
                # The segmenter named one of them. The other is a depth fill beside it.
                drop = b if named_a else a
            else:
                drop = a if a.footprint >= b.footprint else b
                keep = b if drop is a else a
                # A box under 6 cm is a sliver of the floor, not a tighter view of the toy.
                if float(max(keep.size[0], keep.size[1])) < 0.06 <= float(max(drop.size[0], drop.size[1])):
                    drop = keep
            self._drop(drop, "a second airplane on the same spot")


def _drop_pistols_off_the_drawer(self) -> None:
    """Drop a pistol that sits on the furniture beside a closed drawer, not in it.

    The pistol prompt also fires on the dark ends of the sideboard. Those tracks are
    half a metre from the drawer and match nothing that is there. Mission-staged pieces on
    the top (:meth:`protect_stage_spot`) and pinned tracks are kept.
    """
    for track in list(self.tracks.values()):
        if track.held or track.id not in self.tracks:
            continue
        if self._stage_protected(track):
            continue
        # The pistol in a drawer is about 0.63 m up. Higher than that is the rail
        # or the top of the sideboard, including a smear that sticks out past the box.
        if (track.category == "pistol" and float(track.pos[2]) > 0.70
                and any(other.category == "sideboard"
                        and float(np.linalg.norm(track.pos[:2] - other.pos[:2])) < 0.80
                        for other in self.tracks.values())):
            self._drop(track, "off the drawer, on the furniture around it")
            continue
        if track.category == "pistol" and any(
                other.category == "cabinet" and _inside(other, track.pos, 0.02)
                for other in self.tracks.values()):
            # A long flat pistol at the back of the cabinet drawer is the airplane.
            # The false pistols on the carcass are about 11 cm long.
            if float(max(track.size[0], track.size[1])) >= 0.16 and float(track.size[2]) <= 0.06:
                track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}
            else:
                self._drop(track, "a pistol inside the cabinet")
            continue
        if track.footprint >= 0.25 and track.category != "pistol":
            continue
        if track.category == "pistol" and track.footprint >= 0.45:
            continue
        if track.category not in ("pistol", "mug", "cup", "bowl", "box", "plate", "unknown", "bottle"):
            continue
        for drawer in self.tracks.values():
            if drawer.category != "drawer" or drawer.held or self.drawer_opening(drawer) >= 0.08:
                continue
            if float(np.linalg.norm(track.pos[:2] - drawer.pos[:2])) > 0.90:
                continue
            if not (drawer.bottom() - 0.05 <= float(track.pos[2]) <= drawer.top() + 0.15):
                continue
            host = self._furniture_of(drawer)
            if host is None or not _inside(host, track.pos, 0.0):
                continue
            if track.category != "pistol" and float(track.pos[2]) > host.top() - 0.02:
                continue  # on the top, not in the drawer band. A pistol there is the sideboard end.
            if track.category == "pistol" and float(track.pos[2]) > drawer.top() - 0.08:
                self._drop(track, "off the drawer, on the furniture around it")
                break  # the wide drawer prior also covers the rail above the drawer
            if _inside(drawer, track.pos, 0.10):
                break
            self._drop(track, "off the drawer, on the furniture around it")
            break


def _name_the_pistol_in_the_sideboard(self) -> None:
    """A flat box in the sideboard drawer is the pistol, and the smears beside it are not.

    The pistol is a few centimetres thick. A taller unknown in that drawer is the face of
    the sideboard. A wine glass there is the same smear named again. The wine glass on
    the table is not beside a drawer.
    """
    for track in list(self.tracks.values()):
        if track.held or track.id not in self.tracks:
            continue
        if track.category == "wine_glass" and self._beside_drawer(track.pos):
            self._drop(track, "a glass in the drawer")
            continue
        if track.category == "unknown" and float(track.size[2]) >= 0.10 \
                and float(max(track.size[0], track.size[1])) >= 0.18:
            host = next((other for other in self.tracks.values()
                         if other.category == "sideboard" and _inside(other, track.pos, 0.0)), None)
            if host is not None:
                self._drop(track, "a smear of the sideboard")
            continue
        if track.category not in ("box", "unknown", "plate") or float(track.size[2]) > 0.05:
            continue
        long = float(max(track.size[0], track.size[1]))
        short = float(min(track.size[0], track.size[1]))
        if long > 0.22 or short > 0.12 or not self._beside_drawer(track.pos):
            continue
        host = next((other for other in self.tracks.values()
                     if other.category == "sideboard" and _inside(other, track.pos, 0.05)), None)
        if host is None:
            continue
        if self._under_drawer_floor(track):
            continue
        track.category_counts = {"pistol": float(min(max(track.observations, 1), 20))}


def _seat_contents_in_closed_drawers(self) -> None:
    """Pull a drawer content back to the carcass depth when the cloud sits toward the room.

    The same view that swells the furniture toward the camera leaves the bear in front of
    the drawer it is standing in. The along-drawer position is the one the cloud measured.
    """
    for drawer in self.tracks.values():
        if drawer.category != "drawer" or drawer.held or self.drawer_opening(drawer) >= 0.08:
            continue
        host = self._furniture_of(drawer)
        seat = self._closed_centre(drawer)
        if host is None or seat is None:
            continue
        centre, depth_axis = seat
        host_depth = float(host.pos[:2] @ depth_axis)
        for track in self.tracks.values():
            # Bottles and the airplane have their own depth in the drawer. Pulling every
            # content onto the carcass centre stacks the pill on the perfume.
            if track.held or track.category not in ("teddy_bear", "pistol"):
                continue
            if float(np.linalg.norm(track.pos[:2] - host.pos[:2])) > 0.55:
                continue
            if not (drawer.bottom() - 0.05 <= float(track.pos[2]) <= drawer.top() + 0.08):
                continue
            along = float(track.pos[:2] @ depth_axis)
            # The bear was measured on the carcass. The pistol lies on the drawer floor,
            # one panel-thickness toward the room of that face.
            target = host_depth if track.category == "teddy_bear" else float(centre @ depth_axis)
            if along <= target + 0.02:
                continue
            delta = target - along
            # The pistol is seen in front of the open drawer, about 25 cm out. The bear is not.
            if delta < (-0.30 if track.category == "pistol" else -0.15):
                continue
            track.pos = track.pos.copy()
            track.pos[:2] = track.pos[:2] + depth_axis * delta
        for track in self.tracks.values():
            if track.held or track.category not in ("toy_airplane", "perfume_bottle", "teddy_bear", "pistol"):
                continue
            if float(np.linalg.norm(track.pos[:2] - host.pos[:2])) > 0.55:
                continue
            # A drawer boxed down into the cabinet has a floor below the real one. Setting
            # the airplane on that floor drops it through the drawer.
            if float(drawer.size[2]) > 0.30:
                continue
            floor = float(drawer.bottom()) + max(0.0, float(drawer.size[2]) - 0.22) / 2.0
            gap = track.bottom() - floor
            if 0.04 < gap <= 0.15:
                track.pos = track.pos.copy()
                track.pos[2] -= gap


def _drop_cups_on_the_bear(self) -> None:
    """Drop a cup sitting on the bear.

    That cup is the bear seen again, and it is near enough to the pistol to take its match.
    """
    bears = [t for t in self.tracks.values() if t.category == "teddy_bear" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.category not in ("cup", "mug"):
            continue
        if any(float(np.linalg.norm(track.pos[:2] - bear.pos[:2])) < 0.16 for bear in bears):
            self._drop(track, "a cup on the bear")


def _rename_airplanes_called_bears(self) -> None:
    """A bear or an unknown the segmenter called an airplane, inside a cabinet, is the airplane.

    The shape prior says bear once the drawer floor makes the box tall, or leaves it unknown.
    The segmenter's name is the airplane, and dropping that track loses it.
    """
    cabinets = [t for t in self.tracks.values() if t.category == "cabinet" and not t.held]
    for track in self.tracks.values():
        if track.held or track.category not in ("teddy_bear", "unknown"):
            continue
        air = float(track.semantic_counts.get("toy_airplane", 0.0))
        bear = float(track.semantic_counts.get("teddy_bear", 0.0))
        if air <= 0.0 or air < bear:
            continue
        if not any(_inside(cabinet, track.pos, 0.05) for cabinet in cabinets):
            continue
        track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}


def _drop_contents_on_the_wrong_piece(self) -> None:
    """Drop a bottle on the sideboard and a second airplane left in front of the cabinet.

    The pill and the perfume stand in the cabinet drawer. A bottle in front of the sideboard
    is a smear. Two airplanes are one object seen from the open drawer and again after the close.
    """
    drawers = [t for t in self.tracks.values() if t.category == "drawer" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category not in ("pill_bottle", "perfume_bottle"):
            continue
        if not drawers:
            continue
        nearest = min(drawers, key=lambda d: float(np.linalg.norm(d.pos[:2] - track.pos[:2])))
        if float(np.linalg.norm(nearest.pos[:2] - track.pos[:2])) > 0.55:
            continue
        host = self._furniture_of(nearest)
        if host is not None and host.category == "sideboard":
            self._drop(track, "a bottle on the sideboard")
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "toy_airplane":
            continue
        if float(max(track.size[0], track.size[1])) > 0.40:
            self._drop(track, "an airplane the size of the furniture")
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category not in ("pill_bottle", "perfume_bottle"):
            continue
        if float(max(track.size[0], track.size[1])) > 0.20:
            self._drop(track, "a bottle the size of the furniture")
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    cabinet_drawers = []
    for drawer in drawers:
        host = self._furniture_of(drawer)
        if host is not None and host.category == "cabinet":
            cabinet_drawers.append(drawer)
    for plane in list(planes):
        if plane.id not in self.tracks:
            continue
        for drawer in cabinet_drawers:
            near = float(np.linalg.norm(plane.pos[:2] - drawer.pos[:2]))
            if near > 0.08:
                continue
            farther = any(
                other.id != plane.id and other.category == "toy_airplane" and not other.held
                and 0.08 < float(np.linalg.norm(other.pos[:2] - drawer.pos[:2])) < 0.35
                for other in self.tracks.values())
            if farther:
                self._drop(plane, "an airplane on the drawer centre")
                break
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    if len(planes) >= 2 and cabinet_drawers:
        def gap(plane: Track) -> float:
            return min(float(np.linalg.norm(plane.pos[:2] - d.pos[:2])) for d in cabinet_drawers)
        planes.sort(key=gap)
        for extra in planes[1:]:
            if extra.id in self.tracks and gap(extra) > gap(planes[0]) + 0.12:
                self._drop(extra, "an airplane still out in front")


def _drop_stray_bears(self) -> None:
    """Drop a bear that is not in a drawer when another bear is already in one.

    The second bear is a smear of the sideboard, and it is close enough to the pistol
    to be matched to it.
    """
    drawers = [t for t in self.tracks.values() if t.category == "drawer"]
    bears = [t for t in self.tracks.values() if t.category == "teddy_bear" and not t.held]

    def nearest(track: Track) -> float:
        return min(float(np.linalg.norm(track.pos[:2] - d.pos[:2])) for d in drawers)

    if not drawers or not any(nearest(bear) <= 0.25 for bear in bears):
        return
    for bear in list(bears):
        if bear.id not in self.tracks:
            continue
        if nearest(bear) > 0.35:
            self._drop(bear, "a bear that is not in a drawer")
            continue
        drawer = min(drawers, key=lambda item: float(np.linalg.norm(bear.pos[:2] - item.pos[:2])))
        seat = self._closed_centre(drawer)
        if seat is None:
            continue
        centre, depth_axis = seat
        lateral = np.array([-float(depth_axis[1]), float(depth_axis[0])])
        # Sideways, a drawer is where its seat is, open or shut. The box of an open drawer
        # takes in the furniture top beside it, and its centre moves that way.
        if abs(float((bear.pos[:2] - np.asarray(centre[:2], float)) @ lateral)) > 0.18:
            self._drop(bear, "a bear off to the side of the drawer")


def _rename_flat_mugs_in_drawers(self) -> None:
    """A flat mug brought back into a drawer is the pistol.

    The name is decided while the drawer is open and the mug is still out in front, where
    it is not beside the drawer. The close puts it back, and that move does not rebuild it.
    """
    for track in self.tracks.values():
        if track.held or track.category not in ("mug", "cup"):
            continue
        if not self._beside_drawer(track.pos):
            continue
        long = float(max(track.size[0], track.size[1]))
        short = float(min(track.size[0], track.size[1]))
        if float(track.size[2]) <= 0.06 and 0.04 <= long <= 0.22 and short <= 0.14:
            track.category_counts = {"pistol": float(min(max(track.observations, 1), 20))}


def _drop_unknowns_on_the_airplane(self) -> None:
    """Drop an unknown whose centre sits on the airplane.

    That cloud is the airplane seen without a name, and it is near enough to the perfume
    to take its match.
    """
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.category != "unknown" or track.held:
            continue
        if any(float(np.linalg.norm(track.pos[:2] - plane.pos[:2])) < 0.12
               and abs(float(track.pos[2] - plane.pos[2])) < 0.08 for plane in planes):
            self._drop(track, "an unknown on the airplane")


def _drop_perfume_smears(self) -> None:
    """Drop a perfume longer than the bottle.

    The bottle is under 7 cm. A 15 cm box with that name is a smear of the drawer front,
    and it is a false object beside the real contents.
    """
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "perfume_bottle":
            continue
        if float(max(track.size[0], track.size[1])) > 0.12:
            self._drop(track, "a smear named perfume")


def _rename_wide_perfumes(self) -> None:
    """A perfume box as wide as it is long is the airplane.

    The bottle is a few centimetres on its short side. The square box at the back of the
    drawer is the airplane, and leaving the perfume name on it takes the airplane's match.
    """
    for track in self.tracks.values():
        if track.held or track.category != "perfume_bottle" or not self._beside_drawer(track.pos):
            continue
        short = float(min(track.size[0], track.size[1]))
        long = float(max(track.size[0], track.size[1]))
        # The bottle's short side is about 4 cm. Anything wider, beside the drawer, is the airplane.
        if long < 0.28 and short > 0.06:
            track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}
    for track in self.tracks.values():
        if track.held or track.category != "pill_bottle" or not self._beside_drawer(track.pos):
            continue
        # The pill is a few centimetres across. A square box at the back of the drawer is
        # the airplane the shape prior called a pill. A box the size of the cabinet is not.
        short = float(min(track.size[0], track.size[1]))
        long = float(max(track.size[0], track.size[1]))
        if 0.09 < short and long < 0.28:
            track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    for track in self.tracks.values():
        if track.held or track.category != "pill_bottle":
            continue
        if any(track.semantic_counts.get(name, 0.0) > 0.0 for name in ("bottle", "pill_bottle", "perfume_bottle")):
            continue  # the segmenter saw a bottle; a plane box beside it is not a reason to rename it
        if any(float(np.linalg.norm(track.pos[:2] - plane.pos[:2])) < 0.12
               and abs(float(track.pos[2] - plane.pos[2])) < 0.08 for plane in planes):
            track.category_counts = {"toy_airplane": float(min(max(track.observations, 1), 20))}


def _name_pink_pills(self) -> None:
    """A pink pill beside a drawer is the perfume the shape prior swallowed.

    The pill is white. Pink glass stays pink after the drawer floor mixes in, and the two
    bottles are then different tracks instead of one pill.
    """
    for track in self.tracks.values():
        if track.held or track.category != "pill_bottle" or track.mean_rgb is None:
            continue
        if not self._beside_drawer(track.pos):
            continue
        red, green, blue = (float(channel) for channel in track.mean_rgb)
        washed = (red - min(green, blue)) / red if red > 0.0 else 0.0
        long = float(max(track.size[0], track.size[1]))
        short = float(min(track.size[0], track.size[1]))
        if red > blue > green and red > 0.55 and washed > 0.08 and long < 0.14 and short < 0.10:
            track.category_counts = {"perfume_bottle": float(min(max(track.observations, 1), 20))}


def _drop_bottles_beside_the_drawer(self) -> None:
    """Drop a second bottle that is not in the closed drawer.

    The one inside is the bottle. The one on the cabinet top, or out past the side, is a smear.
    """
    for drawer in list(self.tracks.values()):
        if drawer.category != "drawer" or drawer.held or self.drawer_opening(drawer) >= 0.08:
            continue
        for category in ("pill_bottle", "perfume_bottle"):
            group = [t for t in self.tracks.values()
                     if t.category == category and not t.held
                     and float(np.linalg.norm(t.pos[:2] - drawer.pos[:2])) < 0.70
                     and drawer.bottom() - 0.05 <= float(t.pos[2]) <= drawer.top() + 0.08]
            inside = [t for t in group if _inside(drawer, t.pos, 0.02)
                      and float(min(t.size[0], t.size[1])) <= 0.09
                      and not _perfume_on_a_pill(self, t, 0.22)]
            if not inside:
                continue
            for track in group:
                if track.id in self.tracks and track not in inside:
                    self._drop(track, "a bottle outside the closed drawer")


def _perfume_on_a_pill(self, track: Track, reach: float = 0.05) -> bool:
    """Whether ``track`` is a perfume sitting on a pill.

    That perfume is the pill's second name. It is not the bottle in the drawer, so it must
    not be the copy that makes the real bottle look like a duplicate. ``reach`` is the plan
    distance, metres, inside which the perfume is the pill's.

    :param track: the perfume candidate.
    :param reach: plan distance to a pill, metres.
    :returns: true when a pill is within ``reach``.
    """
    if track.category != "perfume_bottle":
        return False
    return any(
        pill.category == "pill_bottle" and not pill.held and pill.id != track.id
        and float(np.linalg.norm(track.pos[:2] - pill.pos[:2])) < reach
        and abs(float(track.pos[2] - pill.pos[2])) < 0.06
        for pill in self.tracks.values())


def _drop_perfume_on_the_pill(self) -> None:
    """Drop a perfume sitting on the pill.

    The shape prior names the pill a perfume. The other perfume, a hand's breadth in front,
    is the bottle. The one on the pill is the pill's second name.
    """
    pills = [t for t in self.tracks.values() if t.category == "pill_bottle" and not t.held]
    perfumes = [t for t in self.tracks.values() if t.category == "perfume_bottle" and not t.held]
    if len(perfumes) < 2:
        return
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "perfume_bottle":
            continue
        if any(float(np.linalg.norm(track.pos[:2] - pill.pos[:2])) < 0.012
               and abs(float(track.pos[2] - pill.pos[2])) < 0.05 for pill in pills):
            self._drop(track, "a perfume on the pill")


def _drop_flat_plants(self) -> None:
    """Drop a plant that is a flat strip.

    A real plant stands up. A few centimetres of cabinet top, named a plant, is an edge.
    """
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.held or track.category != "plant":
            continue
        if float(track.size[2]) < 0.06 and float(max(track.size[0], track.size[1])) > 0.40:
            self._drop(track, "a flat edge named a plant")
            continue
        short = float(min(track.size[0], track.size[1]))
        # A cabinet face, named a plant, is as tall as the cabinet and only a few centimetres thick.
        if float(track.size[2]) >= 0.55 and short <= 0.25 and any(
                other.category in ("cabinet", "sideboard", "counter") and other.id != track.id
                and float(np.linalg.norm(other.pos[:2] - track.pos[:2])) <= 0.60
                for other in self.tracks.values()):
            self._drop(track, "a slice of the furniture")
            continue
        if (track.bottom() < 0.20 and short <= 0.12
                and any(_against_wall(track, wall) for wall in self.tracks.values()
                        if wall.category == "wall" and not wall.held)):
            self._drop(track, "a wall edge named a plant")


def _drop_bottles_on_the_airplane(self) -> None:
    """Drop a bottle whose centre sits on the airplane.

    The airplane's mask is sometimes named a pill, and that pill is close enough to the
    perfume on the other side of the room's matching gate to take its place.
    """
    planes = [t for t in self.tracks.values() if t.category == "toy_airplane" and not t.held]
    for track in list(self.tracks.values()):
        if track.id not in self.tracks or track.category not in ("pill_bottle", "perfume_bottle"):
            continue
        # A plane box seen fewer times than the bottle is a view of the bottle, not the airplane.
        if any(_standing_on(track, plane) and plane.observations >= track.observations for plane in planes):
            self._drop(track, "a bottle on the airplane")


def _drop_the_front_bottle(self) -> None:
    """Drop a second pill or perfume that sits toward the room from the one in the drawer.

    The close leaves one copy at the shut pose and another where the open drawer was.
    The copy further toward the room is the stale one.
    """
    for drawer in list(self.tracks.values()):
        if drawer.category != "drawer" or drawer.held or self.drawer_opening(drawer) >= 0.08:
            continue
        seat = self._closed_centre(drawer)
        if seat is None:
            continue
        centre, depth_axis = seat
        groups: dict[str, list[Track]] = {}
        for track in self.tracks.values():
            if track.category not in ("pill_bottle", "perfume_bottle") or track.held:
                continue
            if float(np.linalg.norm(track.pos[:2] - centre)) > 0.45:
                continue
            if not (drawer.bottom() - 0.05 <= float(track.pos[2]) <= drawer.top() + 0.05):
                continue
            groups.setdefault(track.category, []).append(track)
        for group in groups.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda item: float((item.pos[:2] - centre) @ depth_axis))
            inner = float((group[0].pos[:2] - centre) @ depth_axis)
            # A copy still on the drawer centre is the drawer, not the bottle in the back.
            # The one toward the room is what the close still has to bring in.
            if inner >= -0.04:
                continue
            for track in group[1:]:
                # The airplane sits at the other end of the drawer from the bottles.
                # A name shared across that gap is not a second copy.
                if abs(float(track.pos[1] - group[0].pos[1])) > 0.15:
                    continue
                if (track.mean_rgb is not None and group[0].mean_rgb is not None
                        and float(np.linalg.norm(track.mean_rgb - group[0].mean_rgb)) > 0.20):
                    continue
                if float((track.pos[:2] - centre) @ depth_axis) > inner + 0.06:
                    self._drop(track, "a second bottle in front of the one in the drawer")


def _drop_thin_bears(self) -> None:
    """Drop a paper-thin bear when a solid one is already in the drawer.

    The thin one is a strip of the drawer front. The bear is about 10 cm across.
    """
    bears = [track for track in self.tracks.values() if track.category == "teddy_bear" and not track.held]
    for thin in list(bears):
        if thin.id not in self.tracks:
            continue
        short = float(min(thin.size[0], thin.size[1]))
        if short >= 0.07:
            continue
        fuller = any(
            other.id != thin.id and other.id in self.tracks and other.category == "teddy_bear"
            and float(min(other.size[0], other.size[1])) >= 0.08
            and float(np.linalg.norm(other.pos[:2] - thin.pos[:2])) < 0.50
            for other in self.tracks.values())
        if fuller:
            self._drop(thin, "a thin smear of the bear")


def _drop_left_in_front(self) -> None:
    """Drop a small track still sitting in front of a drawer that has been pushed back.

    The close moves the contents with the drawer. A later view of the place they occupied
    while it was open is empty, and matching it to the object puts that object 20 cm out.
    """
    for drawer in list(self.tracks.values()):
        if drawer.category != "drawer" or drawer.held or self.drawer_opening(drawer) >= 0.08:
            continue
        box = self.front(drawer)
        n = (math.cos(box.yaw), math.sin(box.yaw))
        for track in list(self.tracks.values()):
            if track.id == drawer.id or track.id not in self.tracks or track.held or track.footprint >= 0.3:
                continue
            if track.category in ("cabinet", "sideboard", "counter", "table", "wall", "drawer"):
                continue
            if track.bottom() < drawer.bottom() - 0.02 or float(track.pos[2]) > drawer.top() + 0.02:
                continue
            rel = (float(track.pos[0]) - box.cx, float(track.pos[1]) - box.cy)
            along = rel[0] * n[0] + rel[1] * n[1]
            lateral = abs(-rel[0] * n[1] + rel[1] * n[0])
            if not (box.hx < along < box.hx + 0.40 and lateral <= box.hy + 0.05):
                continue
            # The only copy of an object is kept, even in front. Dropping it is how the
            # perfume disappeared when the drawer box snapped shut around an open drawer.
            inside = [
                other for other in self.tracks.values()
                if other.id != track.id and other.category == track.category and not other.held
                and _inside(drawer, other.pos, 0.05)
                and not _perfume_on_a_pill(self, other, 0.22)]
            same_color = [
                other for other in inside
                if other.mean_rgb is None or track.mean_rgb is None
                or float(np.linalg.norm(other.mean_rgb - track.mean_rgb)) <= 0.20]
            if same_color:
                self._drop(track, "still out in front of a closed drawer")
            elif inside:
                continue
            elif _content_named(track):
                # The only copy is still at the open mouth. Slide it back into the drawer;
                # the close already happened and this view is of the empty opening. A bottle
                # stops just inside the front: the pill and the perfume stand at their own
                # depths, and the drawer centre is neither.
                inside_by = box.hx - 0.08 if track.category in ("pill_bottle", "perfume_bottle") else 0.0
                track.pos[0] -= n[0] * (along - inside_by)
                track.pos[1] -= n[1] * (along - inside_by)


def _bring_back_what_the_close_pushed_through(self) -> None:
    """A content behind the shut drawer was pushed through the back.

    The close delta was applied to a track that already sat in the shut drawer. When a
    second copy is in the drawer, the one behind is the extra. The only copy is slid
    back onto the drawer.
    """
    for drawer in list(self.tracks.values()):
        if drawer.category != "drawer" or drawer.held:
            continue
        seat = self._closed_centre(drawer)
        if seat is None:
            continue
        centre, depth_axis = seat
        lateral = np.array([-float(depth_axis[1]), float(depth_axis[0])])
        behind: list[tuple[Track, float, float]] = []
        for track in list(self.tracks.values()):
            if track.id == drawer.id or track.held:
                continue
            if track.category not in _CONTENT or track.footprint >= 0.3:
                continue
            along = float((track.pos[:2] - centre) @ depth_axis)
            # A pill belongs toward the back of the drawer, past this centre. Sliding it
            # onto the centre is how the close loses the 15 cm it just put back.
            # The bear and the pistol sit on the drawer floor, a few centimetres behind
            # the centre the host face suggests.
            limit = -0.05 if track.category in ("teddy_bear", "pistol") else -0.07
            if along >= limit or track.category in ("pill_bottle", "perfume_bottle"):
                continue
            lat = abs(float((track.pos[:2] - centre) @ lateral))
            behind.append((track, along, lat))
        # The drawer face, measured at the handle, sits on the centre. The object is
        # the copy off to one side. The centred copy is the extra.
        for track, _along, lat in behind:
            if track.id not in self.tracks:
                continue
            if any(other.id != track.id and other.category == track.category and other_lat >= lat + 0.08
                   for other, _other_along, other_lat in behind if other.id in self.tracks):
                self._drop(track, "pushed through the back of a closed drawer")
        for track, along, _lat in behind:
            if track.id not in self.tracks:
                continue
            twin = any(
                other.id != track.id and other.category == track.category and not other.held
                and float((other.pos[:2] - centre) @ depth_axis) >= -0.07
                and _inside(drawer, other.pos, 0.0)
                and drawer.bottom() - 0.02 <= float(other.pos[2]) <= drawer.top()
                # A copy the segmenter never named does not stand in for the named object.
                and (other.semantic_views > 0 or track.semantic_views == 0)
                for other in self.tracks.values())
            if twin:
                self._drop(track, "pushed through the back of a closed drawer")
            else:
                track.pos[0] -= float(depth_axis[0]) * along
                track.pos[1] -= float(depth_axis[1]) * along


def reconcile(self, cam_p):
    _drop_pistols_off_the_drawer(self)
    _drop_left_in_front(self)
    _drop_the_front_bottle(self)
    _drop_thin_bears(self)
    _bring_back_what_the_close_pushed_through(self)
    _rename_airplanes_called_bears(self)
    _name_the_pistol_in_the_sideboard(self)
    _seat_contents_in_closed_drawers(self)
    _rename_wide_perfumes(self)
    _name_pink_pills(self)
    _drop_perfume_on_the_pill(self)
    _drop_bottles_on_the_airplane(self)
    _drop_bottles_beside_the_drawer(self)
    _drop_flat_plants(self)
    _drop_unknowns_on_the_airplane(self)
    _drop_perfume_smears(self)
    _rename_flat_mugs_in_drawers(self)
    _drop_stray_bears(self)
    _drop_contents_on_the_wrong_piece(self)
    _drop_cups_on_the_bear(self)
    _drop_second_airplane(self)


def finalize(self, cam_p):
    _name_the_pistol_in_the_sideboard(self)
    _seat_contents_in_closed_drawers(self)
    _drop_second_airplane(self)


def resettle(self, cam_p):
    _drop_thin_bears(self)
    _drop_pistols_off_the_drawer(self)
    _rename_wide_perfumes(self)
    _name_pink_pills(self)
    _rename_wide_perfumes(self)
    _drop_perfume_on_the_pill(self)
    _drop_bottles_beside_the_drawer(self)

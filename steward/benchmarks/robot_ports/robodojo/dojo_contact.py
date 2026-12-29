"""Contact geometry for tabletop grasps, using USD vertices when present."""
from functools import lru_cache
from importlib.util import find_spec
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull


USD_AVAILABLE = find_spec("pxr") is not None
GRASP_TASKS = frozenset({
    "classify_objects", "classify_objects_by_language", "fill_pen_holder",
    "general_pickup", "imitate_sorting_sequence", "pour_balls_into_vase",
    "put_bottles_into_dustbin", "stack_bowls",
})


@lru_cache(maxsize=2)
def arm_inertias(path):
    """The X5 USD specifies mass and principal axes independently of STL volume."""
    from pxr import UsdPhysics
    from physx_stack import stage_for

    stage = stage_for(path)
    result = {}
    for j in range(1, 9):
        name = f"link{j}"
        api = UsdPhysics.MassAPI(stage.GetDefaultPrim().GetChild(name))
        if not api:
            raise ValueError(f"Missing X5 mass properties on {name}")
        axis = api.GetPrincipalAxesAttr().Get()
        result[name] = dict(mass=str(api.GetMassAttr().Get()),
                            pos=" ".join(map(str, api.GetCenterOfMassAttr().Get())),
                            quat=" ".join(map(str, [axis.GetReal(), *axis.GetImaginary()])),
                            diaginertia=" ".join(map(str, api.GetDiagonalInertiaAttr().Get())))
    return result


def finger_pads(geom, *, pouring=False):
    """Include finite rolling and torsional resistance at the X5 finger pads."""
    friction = "1.15 .01 .002" if pouring else "1.4 .01 .002"
    geom.attrib.update(priority="1", condim="6", friction=friction,
                       solref=".008 1", solimp=".98 .995 .001")


def round_barrel(item):
    """Pen 4 has a tapered round barrel that can roll between the pads."""
    return item.category == "pen" and item.index == 4


def camera_case(item):
    """The flat foot and protruding lens are specific to action camera 1."""
    return item.category == "action_camera" and item.index == 1 and not item.clutter


def smooth_shell(item):
    """Car 12 has a shallow, sloping shell above its wheels."""
    return item.category == "car" and item.index == 12 and not item.clutter


def _figure(item):
    """The long-eared figure lies on its side with a smooth back."""
    return item.category == "garage" and item.index == 15 and not item.clutter


def _watch_band(item):
    """Watch 4 has a narrow loop that can slide around a hard shell."""
    return item.category == "watch" and item.index == 4 and not item.clutter


def _pad_surface(item):
    if round_barrel(item):
        return "0", "1.4 1.4 .001 .0002 .0002"
    if item.category == "oil_pen":
        return ".00045", "1.4 1.4 .01 .002 .002"
    if camera_case(item):
        return "0", ".4 .4 .001 .0002 .0002"
    if smooth_shell(item):
        return "0", ".25 .25 .0005 .0001 .0001"
    if _watch_band(item):
        return "0", "1.25 1.25 .002 .0004 .0004"
    if _figure(item):
        return "0", ".675 .675 .0015 .0003 .0003"
    return None


def pad_contacts(contact, world, items, tabletop=None):
    """Set pad friction and allow a watch band to slide over a car shell."""
    surfaces = {k: surface for k, item in items.items() if (surface := _pad_surface(item))}
    if not surfaces:
        return
    if tabletop is not None:
        # At equal priority MuJoCo takes the higher sliding coefficient.
        # Non-sliding objects retain the default coefficient of one.
        if any(_figure(item) for item in items.values()):
            tabletop.set("friction", ".275 .005 .0001")
        elif any(camera_case(item) for item in items.values()):
            tabletop.set("friction", ".4 .005 .0001")
    fingers = []
    for geom in world.iter("geom"):
        if geom.get("mesh") in ("link7", "link8"):
            name = f"pad{len(fingers)}"
            geom.set("name", name)
            fingers.append(name)
    shells, bands = [], []
    for body in world.iter("body"):
        name = body.get("name")
        if name not in surfaces:
            continue
        margin, friction = surfaces[name]
        item = items[name]
        parts = body.findall("geom")
        for index, geom in enumerate(parts):
            surface = f"{name}_surface_{index}"
            geom.set("name", surface)
            if smooth_shell(item):
                shells.append(surface)
                # The upper two of the five USD slices cover the sloped roof.
                if len(parts) == 5 and index >= 3:
                    friction = ".1 .1 .0005 .0001 .0001"
            elif _watch_band(item):
                bands.append(surface)
            elif _figure(item):
                geom.set("friction", ".275 .005 .0001")
            for pad in fingers:
                ET.SubElement(contact, "pair", geom1=pad, geom2=surface, margin=margin,
                              condim="6", friction=friction,
                              solref=".008 1", solimp=".98 .995 .001")
    for band in bands:
        for shell in shells:
            ET.SubElement(contact, "pair", geom1=shell, geom2=band, condim="3",
                          friction=".25 .25 .005 .0001 .0001")


@lru_cache(maxsize=32)
def hulls(path, category):
    """Bound the mesh size while retaining support vertices in each axial direction."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path.resolve(strict=True)))
    cache = UsdGeom.XformCache()
    clouds = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            transform = np.asarray(cache.GetLocalToWorldTransform(prim))
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            clouds.append(vertices @ transform[:3, :3] + transform[3, :3])
    vertices = np.concatenate(clouds)
    if category == "watch":
        # Keep the watch band open so the finger can enter the loop.
        width = np.ptp(vertices, axis=0).argmin()
        x, y = np.delete(vertices, width, axis=1).T
        angle = np.arctan2(y, x)
        parts = [vertices[np.cos(angle-a) >= np.cos(np.pi/8+.04)] for a in np.arange(8)*np.pi/4]
    elif category in {"scissor", "wooden_toy", "action_camera", "car"}:
        # Separate wheels, chassis and roof by height. Split the other shapes lengthwise.
        dimension = 2 if category == "car" else np.ptp(vertices, axis=0).argmax()
        axis = vertices[:, dimension]
        cuts = np.linspace(axis.min(), axis.max(), 6 if category == "car" else 5)
        parts = [vertices[(axis >= low) & (axis <= high)] for low, high in zip(cuts, cuts[1:])]
    else:
        parts = [vertices]
    directions = np.mgrid[-2:3, -2:3, -2:3].reshape(3, -1)
    result = []
    for part in parts:
        if len(part) < 4 or np.linalg.matrix_rank(part-part[0]) < 3:
            continue
        surface = part[ConvexHull(part).vertices]
        result.append(surface[np.unique((surface @ directions).argmax(axis=0))])
    if not result:
        raise ValueError(f"No volumetric hull for {path}")
    return result


def mesh_contact(body, meshes, item, record, rgba):
    if item.clutter or item.category not in {"scissor", "pen", "oil_pen", "watch", "car", "toy_car",
                                             "action_camera", "garage", "wooden_toy", "phone"}:
        return False
    obj, folder = record
    if camera_case(item):
        # The USD bottom rests on a 51.6 x 21.5 mm foot. Adjacent lengthwise
        # hulls create several rocking edges under what should be one flat base.
        scale = np.asarray(obj["scale"])
        for center, half in (
            ((0, .0014, .0225), (.03175, .0138, .0226)),
            ((0, .0014, -.00061), (.0258, .01075, .00055)),
            ((.0166, -.01455, .0296), (.01515, .00215, .0151)),
        ):
            ET.SubElement(body, "geom", type="box", pos=" ".join(map(str, center*scale)),
                          size=" ".join(map(str, half*scale)), friction=".4 .005 .0001", rgba=rgba)
        return True
    path = folder / "object.usdz"
    if not USD_AVAILABLE or not path.is_file():
        # The lightweight CPU distribution contains only bounding-box metadata.
        return False
    for i, points in enumerate(hulls(path, item.category)):
        name = f"contact_{item.name}_{i}"
        xyz = points * obj["scale"]
        ET.SubElement(meshes, "mesh", name=name, vertex=" ".join(map(str, xyz.ravel())))
        ET.SubElement(body, "geom", type="mesh", mesh=name, rgba=rgba)
    return True

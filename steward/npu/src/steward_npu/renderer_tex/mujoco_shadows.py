"""MuJoCo shadow cameras, depth tests and additive Gouraud light passes."""

import math

import numpy as np
import torch


def shadow_camera(light, settings, size, *, room_msaa4=False):
    """Match the front-face culling and distant directional camera used by tex_lit."""
    extent = settings["stat"]["extent"]
    z = np.asarray(light["dir_local"], dtype=np.float64)
    z = z / np.linalg.norm(z)
    eye = np.asarray(light["pos_local"], dtype=np.float64)
    if light["directional"]:
        # A longer focal distance limits perspective drift across the room shadow map.
        distance = (400 if room_msaa4 else 50) * extent
        eye = eye - distance * z
        focal = (size / 2 - 1) * distance / (settings["map"]["shadowclip"] * extent)
        # The perspective approximation moves the eye back, not the light's clip plane.
        near = distance + settings["map"]["znear"] * extent
    else:
        fov = min(2 * light["cutoff_deg"] * settings["map"]["shadowscale"], 160)
        focal = (size / 2 - 1) / math.tan(math.radians(fov / 2))
        near = settings["map"]["znear"] * extent
    up = [0., 1., 0.] if abs(z[2]) > .99 else [0., 0., 1.]
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3, :3] = np.stack((x, np.cross(z, x), z), axis=1)
    transform[:3, 3] = eye
    return transform, focal, near


def visible(depth, camera, intrinsics, light_camera, focal, shadow, extent, *, near=0., bias=0.):
    """Project pixel centers into the light camera and compare against the nearest back face."""
    h, w = depth.shape[-2:]
    size = shadow.shape[0]
    if depth.ndim == 3:
        # Broadcast the four shifted principal points across a single image grid.
        rays = torch.as_tensor(intrinsics, device=depth.device, dtype=torch.float32)
        fx, fy, cx, cy = rays.T[:, :, None, None]
    else:
        fx, fy, cx, cy = intrinsics
    transform = np.linalg.inv(light_camera) @ camera
    rot = torch.as_tensor(transform[:3].copy(), device=depth.device, dtype=torch.float32)
    x = (torch.arange(w, device=depth.device, dtype=torch.float32) + (.5 - cx)) / fx
    y = (torch.arange(h, device=depth.device, dtype=torch.float32) + (.5 - cy)) / fy

    y = y[:, None] if depth.ndim == 2 else y.transpose(-1, -2)

    def axis(row):
        return (row[0] * x + row[1] * y + row[2]) * depth + row[3]

    z = axis(rot[2])
    scale = focal / z.clamp_min(1e-8)
    u = torch.floor(axis(rot[0]) * scale + size / 2)
    v = torch.floor(axis(rot[1]) * scale + size / 2)
    inside = (u >= 1) & (v >= 1) & (u < size - 1) & (v < size - 1) & (z > near)
    indices = torch.where(inside, v * size + u, 0.).long()
    nearest = shadow.flatten().index_select(0, indices.flatten()).reshape(depth.shape)
    return ~inside | (nearest <= 0) | (z <= nearest * (1 + 1e-7) + extent * 1e-7 + bias)


def _room_visible(depth, camera, intrinsics, light_camera, focal, shadow, extent, *, room_cache, near=0., bias=0.):
    """Project pixel centers into the light camera and compare against the nearest back face."""
    h, w = depth.shape[-2:]
    size = shadow.shape[0]
    key = (h, w, tuple(map(tuple, intrinsics)), light_camera.tobytes(), camera.tobytes())
    axes = room_cache.get(key)
    if axes is None:
        rays = torch.as_tensor(intrinsics, device=depth.device, dtype=torch.float32)
        fx, fy, cx, cy = rays.T[:, :, None, None]
        transform = np.linalg.inv(light_camera) @ camera
        rot = torch.as_tensor(transform[:3].copy(), device=depth.device, dtype=torch.float32)
        x = (torch.arange(w, device=depth.device, dtype=torch.float32) + (.5 - cx)) / fx
        y = (torch.arange(h, device=depth.device, dtype=torch.float32) + (.5 - cy)) / fy
        y = y.transpose(-1, -2)

        axes = tuple((row[0] * x + row[1] * y + row[2], row[3]) for row in rot)
        if len(room_cache) >= 20:
            room_cache.pop(next(iter(room_cache)))
        room_cache[key] = axes

    def axis(index):
        slope, offset = axes[index]
        return slope * depth + offset

    z = axis(2)
    scale = focal / z.clamp_min(1e-8)
    u = torch.floor(axis(0) * scale + size / 2)
    v = torch.floor(axis(1) * scale + size / 2)
    inside = (u >= 1) & (v >= 1) & (u < size - 1) & (v < size - 1) & (z > near)
    indices = torch.where(inside, v * size + u, 0.).long()
    nearest = shadow.flatten().index_select(0, indices.flatten()).reshape(depth.shape)
    return ~inside | (nearest <= 0) | (z <= nearest * (1 + 1e-7) + extent * 1e-7 + bias)


def _face_counts(faces, geom):
    """Count repeated draws of the same ordered vertex indices in one MuJoCo geom."""
    keys = np.ascontiguousarray(np.column_stack((geom, faces)))
    records = keys.view(np.dtype((np.void, keys.strides[0]))).reshape(-1)
    _, inverse, counts = np.unique(records, return_inverse=True, return_counts=True)
    return counts[inverse].astype(np.float32)


def _pose_groups(poses):
    """Label each entity by the first entity with the same current transform."""
    rows = np.ascontiguousarray(poses.reshape(len(poses), -1)).copy()
    rows[rows == 0] = 0  # canonicalize signed zero
    records = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    _, first, inverse = np.unique(records, return_index=True, return_inverse=True)
    return first[inverse.ravel()].astype(np.int32)


class _RoomDraws:
    """Count coincident draws across separate meshes in a room, without merging geometry."""

    def __init__(self, pack, material, alpha):
        corners = pack["V"][pack["F"]].reshape(-1, 9).astype(np.float32)
        # Mesh-local transforms can leave tiny residuals at an axis plane.
        corners[np.abs(corners) < 1e-8] = 0.
        self.owner = pack["tri_obj"]
        # Unmaterialed geoms may have different colors. Keep them separate.
        key = np.where(material >= 0, material, -1 - pack["tri_geom"].astype(np.int64))
        self.keys = np.column_stack((corners.view(np.int32), key.astype(np.int32),
                                     np.zeros(len(key), dtype=np.int32)))
        self.alpha = alpha
        self.groups = None

    def weights(self, poses):
        """Refresh only when entities begin or cease sharing a transform."""
        groups = _pose_groups(poses)
        if np.array_equal(groups, self.groups):
            return None
        self.keys[:, -1] = groups[self.owner]
        records = self.keys.view(np.dtype((np.void, self.keys.strides[0]))).ravel()
        _, inverse, counts = np.unique(records, return_inverse=True, return_counts=True)
        draws = counts[inverse.ravel()].astype(np.float32)
        # Opaque equal-depth draws add light. Approximate a transparent shell by
        # blending its two sides once per draw, never scaling the light twice.
        opaque = self.alpha >= .995
        light = np.where(opaque, draws, 1.)
        opacity = np.where(opaque, self.alpha, 1. - (1. - self.alpha) ** (2. * draws))
        self.groups = groups
        return light, opacity



class _RoomRaster:
    """Cache depth winners for fixed chunks. Mixed-owner chunks always stay live."""

    def __init__(self, renderer, poses):
        self.original = renderer.scene["cr"].clone()
        self.owners = renderer.scene["cent"].clone()
        self.cpu_owners = self.owners.cpu().numpy()
        self.reference = poses.copy()
        self.moving = np.zeros(len(poses), dtype=bool)
        self.history = set()
        self.cache = {}
        self.active = False
        self.hits = []

    def update(self, renderer, poses):

        self.hits = []
        if np.array_equal(getattr(self, "last_poses", None), poses):
            return
        self.last_poses = poses.copy()
        changed = np.any(poses.reshape(len(poses), -1) != self.reference.reshape(len(poses), -1), axis=1)
        if not np.any(changed & ~self.moving):
            return
        self.moving |= changed
        self.cache.clear()
        self.active = not self.moving.all()
        if not self.active:
            return
        owners = self.cpu_owners
        dynamic = (owners < 0) | self.moving[owners.clip(min=0)]
        mask = torch.as_tensor(dynamic, device=self.original.device)
        # The near-plane test rejects suppressed chunks before projection.
        self.fixed_owner = self.owners.clamp_min(0)
        self.fixed = self.original.masked_fill(mask, -1.e30)
        self.live = self.original.masked_fill(~mask, -1.e30)

    def render(self, renderer, poses, views, *, layer="front"):
        from dataclasses import replace
        from proxy2real_render.scene import Frame

        batch = renderer.prepare_views(Frame(0, poses, views))
        shadow = layer == "shadow"

        def draw():
            if shadow:
                return (renderer.render_shadow_bits(batch),)
            if len(views) > 1:
                return renderer.render_samples(batch)
            return renderer.render(batch, skip_color=True)

        key = (layer, tuple((v.width, v.height, tuple(v.intrinsics), v.near, v.cull,
                             v.cull_exempt, v.world_from_camera.tobytes()) for v in views))
        if not shadow and key not in self.history:
            if len(self.history) < 64:
                self.history.add(key)
            return draw()
        if not self.active or (key not in self.cache and len(self.cache) >= 24):
            return draw()
        cr, owners = renderer.scene["cr"], renderer.scene["cent"]
        try:
            if key not in self.cache:
                owners.copy_(self.fixed_owner)
                cr.copy_(self.fixed)
                fixed = draw()
                self.cache[key] = tuple((a, None) if shadow else (a.depth_raw_bits.int(), a.triangle_raw)
                                        for a in fixed)
                owners.copy_(self.owners)
            else:
                self.hits.append(layer + "_hit")
            cr.copy_(self.live)
            live = draw()
        finally:
            cr.copy_(self.original)
            owners.copy_(self.owners)
        result = []
        for (z, tri), image in zip(self.cache[key], live, strict=True):
            if shadow:
                result.append(torch.minimum(z, image))
            else:
                # The rasterizer orders positive depth bits first, then signed face IDs.
                depth = image.depth_raw_bits.int()
                front = (z < depth) | ((z == depth) & (tri < image.triangle_raw))
                result.append(replace(image, depth_raw_bits=torch.minimum(z, depth).long(),
                                      triangle_raw=torch.where(front, tri, image.triangle_raw)))
        return tuple(result)


class ShadowPasses:
    """One depth map per casting light, reused only for identical body transforms."""

    def __init__(self, shader, settings, *, room_geometry=None, room_materials=None, room_msaa4=False,
                 shadow_limit=4096):
        self.shader = shader
        if shadow_limit not in (2048, 4096):
            raise ValueError("Expected a shadow limit of 2048 or 4096")
        self.size = min(int(settings["quality"]["shadowsize"]), shadow_limit)
        self.extent = settings["stat"]["extent"]
        self.casters = []
        self.directional = set()
        self.room_lights = set()
        self.face_counts = None
        self.room_draws = self.opacity = None
        self.transmitting = None
        self.poses = None
        self.maps = []
        self.receiver_rays = {}
        self.split = None
        active = (light for light in settings["lights"] if light["active"])
        for i, light in enumerate(active, int(settings["headlight"]["active"])):
            if not light["castshadow"] or not self.size:
                continue
            if self.size < 4:
                raise ValueError("MuJoCo shadow resolution must be at least 4")
            ambient = light["ambient"] if light["directional"] else [0., 0., 0.]
            if light["directional"]:
                self.directional.add(i)
                if room_geometry is not None:
                    self.room_lights.add(i)
            self.casters.append((i, torch.tensor(ambient, device=shader.dev, dtype=torch.float32),
                                 *shadow_camera(light, settings, self.size, room_msaa4=room_msaa4)))
        if self.room_lights:
            with np.load(room_geometry) as pack:
                if room_materials is not None:
                    self.room_draws = _RoomDraws(pack, *room_materials)
                    if room_msaa4:
                        self.transmitting = torch.as_tensor(
                            (self.room_draws.alpha >= .15) & (self.room_draws.alpha <= .5), device=shader.dev)
                else:
                    counts = _face_counts(pack["F"], pack["tri_geom"])
                    if np.any(counts > 1):
                        self.face_counts = torch.as_tensor(counts, device=shader.dev)

    def update(self, renderer, poses):
        if not self.casters or np.array_equal(self.poses, poses):
            return
        from proxy2real_render.scene import CameraView, Frame

        self.poses = None
        if self.room_draws is not None:
            weights = self.room_draws.weights(poses)
            if weights is not None:
                self.face_counts, self.opacity = (torch.as_tensor(x, device=self.shader.dev) for x in weights)
        self.maps.clear()
        for i, _, transform, f, near in self.casters:
            n = self.size
            camera = CameraView("shadow", (f, f, n / 2, n / 2), transform, n, n,
                                cull=0. if i in self.room_lights else -1., near=near)
            if self.split is not None:
                depth = self.split.render(renderer, poses, (camera,), layer="shadow")[0].view(torch.float32)
            else:
                image = renderer.render_shadow(renderer.prepare_views(Frame(0, poses, (camera,))))
                depth = image.depth_raw_bits.int().view(torch.float32)
            # The renderer can overwrite its shadow buffer for the next light.
            self.maps.append(depth.clone() if len(self.casters) > 1 else depth)
        self.poses = poses.copy()

    def apply(self, image, camera, intrinsics, draw, passes, *, mask_light=False):
        if not self.casters:
            return draw()
        # The fused operator binds these buffers by address. Preserve the light type,
        # direction and attenuation while masking its three RGB contributions.
        shader = self.shader
        rows, ambient = shader.lights_tensor, shader.ambient4
        emission = shader.mat_f[:, 21:24]
        original, base = rows.clone(), ambient.clone()
        if mask_light and not hasattr(self, "_has_emission"):
            self._has_emission = bool((emission != 0).any())
        emitted = emission.clone() if not mask_light or self._has_emission else None
        depth = image.depth_raw_bits.int().view(torch.float32)
        depth = torch.where(image.triangle_raw < shader.num_tris, depth, 0.)
        try:
            for i, color, *_ in self.casters:
                rows[i, :3].zero_()
                rows[i, 16:19].zero_()
                rows[i, 20:23].zero_()
                ambient[:3].sub_(color)
            rgb = draw().float()
            if emitted is not None:
                emission.zero_()
            for (i, color, transform, f, near), shadow in zip(self.casters, self.maps, strict=True):
                rows[:, :3].zero_()
                rows[:, 16:19].zero_()
                rows[:, 20:23].zero_()
                rows[i].copy_(original[i])
                ambient[:3].copy_(color)
                room = i in self.room_lights
                # Two light-space texels cover quantization and receiver slope at room scale.
                if mask_light:
                    lit = _room_visible(depth, camera, intrinsics, transform, f, shadow, self.extent,
                                        near=near if i in self.directional else 0.,
                                        bias=2 * near / f if room else 0., room_cache=self.receiver_rays)
                else:
                    lit = visible(depth, camera, intrinsics, transform, f, shadow, self.extent,
                                  near=near if i in self.directional else 0.,
                                  bias=2 * near / f if room else 0.)
                passes.append("shadow_light")
                counts = None
                if room and self.face_counts is not None:
                    # GL adds every equal-depth draw of a lit face. The base pass is depth-tested once.
                    ids = image.triangle_raw.long().clamp(0, self.shader.num_tris - 1)
                    if mask_light:
                        counts = self.face_counts.index_select(0, ids.flatten()).reshape(*ids.shape, 1)
                    else:
                        counts = self.face_counts[ids][..., None]
                    if self.transmitting is not None:
                        if mask_light:
                            lit = lit | self.transmitting.index_select(0, ids.flatten()).reshape(ids.shape)
                        else:
                            lit = lit | self.transmitting[ids]
                contribution = (draw(lit) if mask_light else draw()).float()
                if counts is not None:
                    contribution.mul_(counts)
                rgb.add_(torch.where(lit[..., None], contribution, 0.))
            return rgb.clamp_max(255).to(torch.uint8)
        finally:
            rows.copy_(original)
            ambient.copy_(base)
            if emitted is not None:
                emission.copy_(emitted)

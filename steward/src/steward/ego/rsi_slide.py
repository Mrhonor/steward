"""Compare a visible patch under translations in odometry, not tool motion."""
from dataclasses import dataclass

import numpy as np


@dataclass
class _View:
    transform: np.ndarray
    k: np.ndarray
    depth: np.ndarray
    rgb: np.ndarray

    @classmethod
    def read(cls, frame):
        t, k = frame['T_odom_camera'], frame['K']
        depth, rgb = frame['depth_mm'], frame['rgb']
        if (depth.ndim != 2 or depth.dtype != np.uint16 or not depth.size
                or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8
                or t.shape != (4, 4) or not np.isfinite(t).all()
                or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(t[:3, :3]) < 0
                or k.shape != (3, 3) or not np.isfinite(k).all()
                or not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0
                or np.linalg.det(k) <= 0):
            raise ValueError('invalid RGB-D calibration')
        return cls(t, k, depth, rgb)

    def patch(self, indices):
        y, x = np.unravel_index(indices, self.depth.shape)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(self.k).T
        cam = rays * (self.depth[y, x, None] / 1000.)
        points = cam @ self.transform[:3, :3].T + self.transform[:3, 3]
        return points, self.rgb[y, x].astype(float)

    def project(self, points, colors):
        """Signed depth residuals in mm: positive is observed free space, negative may be occlusion."""
        cam = (points - self.transform[:3, 3]) @ self.transform[:3, :3]
        uv = np.rint((cam @ self.k.T)[..., :2] / np.maximum(cam[..., 2:], .001))
        inside = (cam[..., 2] > .001) & ((uv >= 0) & (uv < self.depth.shape[::-1])).all(-1)
        x, y = np.moveaxis(np.where(inside[..., None], uv, 0).astype(int), -1, 0)
        mm = self.depth[y, x]
        valid = inside & (mm > 0) & (mm < 65535)
        error = np.where(valid, mm - cam[..., 2] * 1000, np.nan)
        similar = np.max(np.abs(self.rgb[y, x] - colors), axis=-1) <= 35
        return similar & (np.abs(error) < 6), error, y * self.depth.shape[1] + x


def compare(old, new, region, vector):
    out = dict(evidence='unknown')
    start, end = float(old['stamp']), float(new['stamp'])
    if not (np.isfinite(start) and np.isfinite(end) and start < end):
        return dict(out, reason='need newer frame')
    if type(vector) is float and .04 <= vector <= .2:
        return _compare(old, new, region, vector)
    if not (isinstance(vector, list) and len(vector) == 3
            and all(type(v) in (int, float) and abs(v) <= .4 for v in vector)):
        return dict(out, reason='need odometry search vector in metres')
    axis = np.asarray(vector, float)
    span = np.linalg.norm(axis)
    if not .04 <= span <= .4:
        return dict(out, reason='search vector length must be 0.04 to 0.4 m')
    axis /= span
    return _compare(old, new, region, span, axis)


def _compare(old, new, region, span, axis=None):
    out = dict(evidence='unknown')
    before, after = _View.read(old), _View.read(new)
    if type(region) is int and region > 0:
        mask = old['sam_mask']
        if mask.shape != before.depth.shape:
            return dict(out, reason='invalid reference mask')
        indices = np.flatnonzero(mask == region)
    elif (isinstance(region, list) and len(region) <= 512
          and all(type(i) is int and 0 <= i < before.depth.size for i in region)):
        indices = np.unique(np.asarray(region, int))
    else:
        return dict(out, reason='need f1 SAM id or 32 to 512 pixel indices')
    mm = before.depth.ravel()[indices]
    indices = indices[(mm > 0) & (mm < 65535)]
    if len(indices) < 32:
        return dict(out, reason='few valid reference pixels')
    if axis is None:
        from steward.ego.rsi_plane import locate
        return locate(before, after, indices, span)
    if len(indices) > 512:
        indices = indices[np.linspace(0, len(indices) - 1, 512, dtype=int)]
    points, colors = before.patch(indices)

    # At most 321 hypotheses. Score against the entire reference, not just
    # the points still in view; a sliver of overlap must not win by default.
    zero = int(np.ceil(span / .0025))
    offsets = np.arange(-zero, zero + 1) * (span / zero)
    shifts = offsets[:, None] * axis
    matches, errors, pixels = after.project(points + shifts[:, None], colors)
    scores = matches.mean(axis=1)
    peaks = np.flatnonzero(scores == scores.max())
    # Break ties at the middle of a plateau, towards zero. Reversing the
    # requested axis should flip the signed scalar, not the world displacement.
    middle = peaks[(len(peaks) - 1) // 2 : len(peaks) // 2 + 1]
    best = zero if scores[zero] == scores.max() else middle[np.argmin(abs(middle - zero))]
    # Fractions are empirical support, not probabilities. Compare with the
    # strongest alternative at least 15 mm away, outside depth tolerance.
    other = scores[np.abs(offsets - offsets[best]) >= .015].max()
    out.update(n=len(indices), static=round(float(scores[zero]), 3),
               peak=round(float(scores[best]), 3), other=round(float(other), 3),
               nearer=round(float(np.mean(errors[zero] < -6)), 3))
    if (scores[best] < .55 or scores[best] - other < .16 or peaks[0] == 0
            or peaks[-1] == len(scores) - 1 or offsets[peaks[-1]] - offsets[peaks[0]] >= .015):
        return dict(out, reason='weak, ambiguous or range-limited match')
    # Test ambiguity on the raw peak first. Refine only within that peak:
    # a clipped edge can gain matches by projecting into observed free space.
    # Unlike an occluded edge, each such projection contradicts the depth.
    if abs(offsets[best]) >= .015:
        center = best
        local = (abs(offsets - offsets[center]) < .015) & (scores >= .55)
        support = matches.sum(axis=1) - (errors > 6).sum(axis=1)
        choices = np.flatnonzero(local & (support == support[local].max()))
        best = min(choices, key=lambda i: (abs(errors[i, matches[i]]).mean(),
                                           abs(i - center), abs(i - zero)))
        if best in (0, len(scores) - 1) or abs(offsets[best]) < .015:
            return dict(out, reason='small or range-limited shift')
    matched = matches[best]
    if len(np.unique(pixels[best, matched])) < max(16, matched.sum() / 2):
        return dict(out, reason='too little distinct image support')
    if abs(offsets[best]) <= .005 and scores[zero] >= .55:
        return dict(out, evidence='static support')
    if abs(offsets[best]) < .015:
        return dict(out, reason='small or uncertain shift')

    # Account for both ends of each match. A disappearance at the source
    # alone cannot distinguish a shift from uncovering another similar patch.
    prior, dst, old_px = before.project(points[matched] + shifts[best], colors[matched])
    src = errors[zero, matched]
    arrived, vacated = dst > 6, src > 6
    paired = arrived & vacated
    both_free = float(paired.mean())
    # For motion in depth the patch can hide its own opposite endpoint.
    # Accept that explanation only through another matched patch ray and
    # without appreciable evidence for a copy. Unrelated occlusion, invalid
    # depth and off-screen projections never count as free space.
    if prior.mean() < .1:
        paired |= vacated & (dst < -6) & np.isin(old_px, indices[matched])
    if matches[zero, matched].mean() < .1:
        paired |= arrived & (src < -6) & np.isin(pixels[zero, matched], pixels[best, matched])
    # entered and exited use all sampled references. The destination
    # breakdown and paired fraction use only the matched subset.
    entered = np.count_nonzero(arrived) / len(indices)
    exited = np.count_nonzero(vacated) / len(indices)
    counts = dict(similar=int(prior.sum()), free=int(arrived.sum()),
                  nearer=int((dst < -6).sum()), invalid=int((~np.isfinite(dst)).sum()))
    counts['other'] = len(dst) - sum(counts.values())
    out.update(entered=round(entered, 3), exited=round(exited, 3),
               matched=len(dst), destination_counts=counts,
               depth_mae_mm=round(float(abs(errors[best, matched]).mean()), 2),
               both_free=round(both_free, 3), paired=round(float(paired.mean()), 3))
    if max(entered, exited) <= .3 or paired.mean() < .4:
        return dict(out, reason='insufficient paired visibility; possible occlusion or lookalike')
    return dict(out, evidence='shift support', along_m=round(float(offsets[best]), 4),
                delta_m=shifts[best].round(4).tolist())


def review(staged, sample, request):
    """Read only this cell's selected f1 and f0. No state, writes or motion."""
    if not isinstance(request, list) or len(request) != 2:
        return dict(evidence='unknown', reason='need [f1 region, search vector]')
    try:
        with np.load(staged / 'f1.npz', allow_pickle=False) as old:
            return compare(old, sample, *request)
    except Exception:
        # An optional check cannot reject the cell or interfere with other results.
        return dict(evidence='unknown', reason='check previous frame, calibration and selection')

"""Direction-free vote for a single horizontal translation."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def _sample(mask, n):
    ids = np.flatnonzero(mask)
    return ids[np.linspace(0, len(ids) - 1, min(n, len(ids)), dtype=int)]


def _rim(view):
    d = view.depth.astype(int)
    return (d > 0) & (maximum_filter(np.where(d < 65535, d, 0), 3) - d > 6)


def locate(old, new, ids, radius):
    out = dict(evidence='unknown', mode='plane')
    selected = ids
    ids = ids[np.linspace(0, len(ids) - 1, min(512, len(ids)), dtype=int)]
    p, c = old.patch(ids)
    center = np.median(p, axis=0)
    # Require broad horizontal support visible at the same depth in both views.
    d = old.depth.ravel()
    valid = (d > 0) & (d < 65535)
    valid[selected] = False
    cloud, rgb = old.patch(_sample(valid, 16384))
    near = np.linalg.norm(cloud - center, axis=1) < .22
    if near.sum() < 80 or np.max(np.linalg.norm(p - center, axis=1)) > .18:
        return out
    z, n = np.unique(np.rint(cloud[near, 2] / .004), return_counts=True)
    floor = near & (abs(cloud[:, 2] - .004 * z[n.argmax()]) < .003)
    _, gap, _ = new.project(cloud[floor], rgb[floor])
    shared = cloud[floor][abs(gap) < 6, :2]
    if (floor.sum() < .32 * near.sum() or len(shared) < max(24, .2 * floor.sum())
            or np.linalg.eigvalsh(np.cov(shared.T))[0] < .02**2):
        return dict(out, reason='unclear horizontal support')

    a, ca = old.patch(ids[_rim(old).ravel()[ids]])
    b, cb = new.patch(_sample(_rim(new), 20000))
    local = _sample(np.linalg.norm(b - center, axis=1) < radius + .19, 1024)
    if min(len(a), len(local)) < 10:
        return out
    b, cb = b[local], cb[local]
    i, j = np.where((abs(a[:, None, 2] - b[:, 2]) < .008) & (abs(ca[:, None] - cb).max(-1) <= 40))
    half = int(np.ceil(radius / .0025)) + 4
    bins = np.arange(-half - .5, half + 1) * .0025
    votes = gaussian_filter(np.histogramdd(b[j, :2] - a[i, :2], (bins, bins))[0], 1.35)
    peak = np.array(np.unravel_index(votes.argmax(), votes.shape))
    x, y = np.indices(votes.shape)
    far = (x - peak[0])**2 + (y - peak[1])**2 >= 36  # 15 mm
    if votes.max() <= 0:
        return out
    delta = np.r_[peak - half, 0] * .0025
    dist = np.linalg.norm(delta)
    rival = votes[far].max() / votes.max()
    match, _, pixels = new.project(p + delta, c)
    static, src, _ = new.project(p, c)
    out.update(static=round(float(static.mean()), 3), rival=round(float(rival), 3),
               coverage=round(float(match.mean()), 3))
    if rival > .8 or match.mean() < .55 or dist >= radius - .005:
        return out
    q, colors = new.patch(pixels[match])
    back, _, _ = old.project(q - delta, colors)
    good = np.flatnonzero(match)[back]
    if len(good) < .5 * len(ids) or len(np.unique(pixels[good])) < max(16, len(good) / 2):
        return out
    if dist <= .005 and static.mean() >= .55:
        return dict(out, evidence='static support')
    # Require free space at departure and both predicted and observed arrival.
    _, dst, _ = old.project(p[good] + delta, c[good])
    _, seen, _ = old.project(q[back], colors[back])
    paired = (src[good] > 6) & (dst > 6) & (seen > 6)
    out.update(paired=round(float(paired.mean()), 3))
    if (dist < .015 or match.mean() - static.mean() < .16
            or paired.mean() < .4 or paired.sum() <= .30 * len(ids)):
        return out
    return dict(out, evidence='shift support', delta_m=delta.round(4).tolist())

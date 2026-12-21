"""Trusted built-ins selected per estimator. Model-written hooks stay in PluginProcess."""
from __future__ import annotations

from importlib import import_module

from steward.ego.track_lifecycle import protected

CATALOG = {
    "furniture": "Reconcile furniture, drawers and wall edges, and refine support bounds.",
    "tableware": "Refine vessel rims, seating and tableware shape hypotheses.",
    "household": "Apply object-specific visual priors for drawer contents and household toys.",
}


def validate(names):
    if (not isinstance(names, list) or not all(isinstance(s, str) and s in CATALOG for s in names)
            or len(names) != len(set(names))):
        raise ValueError("names must be distinct entries from the native plugin catalog")
    return tuple(name for name in CATALOG if name in names)


def load(names):
    # Import only reviewed modules from this package, never a supplied import path.
    selected = validate(names)
    for name in selected:
        import_module(f"{__name__}.{name}")
    return selected


def apply(est, camera, *, final=False, resettle=False):
    if not est.native_plugins:
        return
    # Keep operational identities outside speculative cleanup, including merge targets.
    tracks = est.tracks
    private = {k:v for k,v in tracks.items() if protected(v) or
               (est._stage_protect and est._stage_protected(v))}
    est.tracks = {k:v for k,v in tracks.items() if k not in private}
    try:
        for name in est.native_plugins:
            if resettle and name != "household":
                continue
            module = import_module(f"{__name__}.{name}")
            callback = module.resettle if resettle else module.finalize if final else module.reconcile
            callback(est, camera)
    finally:
        active = est.tracks
        est.tracks = tracks
        for key in list(tracks):
            if key not in active and key not in private:
                del tracks[key]
        tracks.update(active)

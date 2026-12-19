"""NPU hybrid renderer backend combining mesh rendering with 3DGS props."""

from __future__ import annotations

__all__ = ["HybridNpuRenderer", "install"]


def __getattr__(name: str):
    if name in ("HybridNpuRenderer", "install"):
        from . import hybrid_renderer

        return getattr(hybrid_renderer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

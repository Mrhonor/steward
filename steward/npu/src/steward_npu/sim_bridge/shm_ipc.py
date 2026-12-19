"""Zero-copy POSIX shared-memory frame transfer between simulator and NPU worker."""
from __future__ import annotations

from collections import OrderedDict
from multiprocessing import resource_tracker, shared_memory
import os
import sys
from typing import Any

import numpy as np

_MAX_FRAME_BYTES = 256 * 1024**2


def _align64(n: int) -> int:
    return (n + 63) & ~63


class ShmFrameBuffer:
    """Client-owned shared-memory pool holding RGB (uint8) and Depth (float32) frames."""

    _local_owned: set[str] = set()

    def __init__(self, max_bytes: int = _MAX_FRAME_BYTES) -> None:
        if max_bytes < 64:
            raise ValueError("Shared-memory byte limit must be at least 64 bytes")
        self._max_bytes = max_bytes
        self._owner_pid = os.getpid()
        self._shm: shared_memory.SharedMemory | None = None
        self._capacity: int = 0

    def ensure_layout(self, views: dict[str, dict[str, Any]]) -> tuple[str, dict[str, tuple[int, int, int, int]]]:
        """Compute byte offsets for each camera and ensure shared memory is large enough.

        Returns:
            ``(shm_name, layout)`` where ``layout[cam] = (H, W, rgb_offset, depth_offset)``.
        """
        if os.getpid() != self._owner_pid:
            raise RuntimeError("Cannot reuse an inherited shared-memory frame buffer after fork")
        layout: dict[str, tuple[int, int, int, int]] = {}
        offset = 0
        for name, entry in views.items():
            h, w = int(entry["H"]), int(entry["W"])
            if h <= 0 or w <= 0:
                raise ValueError(f"Camera {name!r} requires positive frame dimensions")
            rgb_off = offset
            offset = _align64(rgb_off + h * w * 3)
            depth_off = offset
            offset = _align64(depth_off + h * w * 4)
            layout[name] = (h, w, rgb_off, depth_off)

        needed = max(offset, 64)
        if needed > self._max_bytes:
            raise ValueError(f"Shared-memory layout needs {needed} bytes, exceeding the {self._max_bytes}-byte limit")
        if self._shm is None or needed > self._capacity:
            self.close()
            self._shm = shared_memory.SharedMemory(create=True, size=needed)
            self._local_owned.add(self._shm.name)
            self._capacity = needed
        return self._shm.name, layout

    def read_frames(self, layout: dict[str, tuple[int, int, int, int]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Copy rendered RGB/Depth views out of the shared-memory block."""
        if self._shm is None:
            raise RuntimeError("ShmFrameBuffer is not allocated")
        buf = self._shm.buf
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, (h, w, rgb_off, depth_off) in layout.items():
            rgb = np.ndarray((h, w, 3), dtype=np.uint8, buffer=buf, offset=rgb_off).copy()
            depth = np.ndarray((h, w), dtype=np.float32, buffer=buf, offset=depth_off).copy()
            out[name] = (rgb, depth)
        return out

    def close(self) -> None:
        shm = self._shm
        if shm is None:
            return
        shm.close()
        if os.getpid() == self._owner_pid:
            try:
                shm.unlink()
            except FileNotFoundError as exc:
                # An already-unlinked name needs no further cleanup.
                pass
            self._local_owned.discard(shm.name)
        self._shm = None
        self._capacity = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ShmWriterCache:
    """Worker-side LRU-bounded cache of attached client-owned shared-memory blocks."""

    def __init__(self, max_blocks: int = 4, max_bytes: int = _MAX_FRAME_BYTES) -> None:
        self._max_blocks = max(1, int(max_blocks))
        self._max_bytes = max_bytes
        self._blocks: OrderedDict[str, shared_memory.SharedMemory] = OrderedDict()

    def _evict_oldest(self) -> None:
        name = next(iter(self._blocks))
        self._blocks[name].close()
        del self._blocks[name]

    def attach(self, name: str) -> shared_memory.SharedMemory:
        block = self._blocks.get(name)
        if block is not None:
            self._blocks.move_to_end(name)
            return block
        while len(self._blocks) >= self._max_blocks:
            self._evict_oldest()
        if sys.version_info >= (3, 13):
            block = shared_memory.SharedMemory(name=name, track=False)
        else:
            block = shared_memory.SharedMemory(name=name)
            if name not in ShmFrameBuffer._local_owned:
                resource_tracker.unregister(block._name, "shared_memory")
        try:
            if block.size > self._max_bytes:
                raise ValueError(f"Shared-memory block needs {block.size} bytes, exceeding the {self._max_bytes}-byte limit")
            while sum(retained.size for retained in self._blocks.values()) + block.size > self._max_bytes:
                self._evict_oldest()
        except BaseException:
            block.close()
            raise
        self._blocks[name] = block
        return block

    def write_frame(
        self,
        shm_name: str,
        rgb_off: int,
        depth_off: int,
        rgb: Any,
        depth: Any,
        h: int,
        w: int,
    ) -> None:
        """Write NumPy or PyTorch CPU/NPU tensors directly into the shared-memory segment."""
        if h <= 0 or w <= 0 or h * w * 7 > self._max_bytes:
            raise ValueError("Frame dimensions exceed the shared-memory writer limits")
        block = self.attach(shm_name)
        rgb_dst = np.ndarray((h, w, 3), dtype=np.uint8, buffer=block.buf, offset=rgb_off)
        depth_dst = np.ndarray((h, w), dtype=np.float32, buffer=block.buf, offset=depth_off)

        if isinstance(rgb, np.ndarray):
            np.copyto(rgb_dst, np.asarray(rgb, dtype=np.uint8).reshape(h, w, 3))
        else:
            import torch

            torch.from_numpy(rgb_dst).copy_(rgb.reshape(h, w, 3))

        if isinstance(depth, np.ndarray):
            np.copyto(depth_dst, np.asarray(depth, dtype=np.float32).reshape(h, w))
        else:
            import torch

            torch.from_numpy(depth_dst).copy_(depth.reshape(h, w))

    def close(self) -> None:
        while self._blocks:
            self._evict_oldest()

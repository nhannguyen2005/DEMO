"""Compatibility re-export of global GpuLock (max_gpu_workers=1) for batch workers."""

from __future__ import annotations

from src.core.gpu_lock import GpuLock

__all__ = ["GpuLock"]


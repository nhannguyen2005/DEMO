"""Global GPU serialization lock enforcing max_gpu_workers=1 for 6 GB VRAM safety."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

logger = logging.getLogger("audio_story_studio.core.gpu_lock")


class GpuLock:
    """Strictly serializes all GPU-heavy stages (Zero-Shot, RVC, Whisper, NVENC)."""

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_owner: str | None = None
        self._listeners: list[Callable[[str | None], None]] = []

    @property
    def active_owner(self) -> str | None:
        with self._state_lock:
            return self._active_owner

    @property
    def is_busy(self) -> bool:
        return self.active_owner is not None

    def add_listener(self, callback: Callable[[str | None], None]) -> None:
        with self._state_lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[str | None], None]) -> None:
        with self._state_lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify(self, owner: str | None) -> None:
        with self._state_lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(owner)
            except Exception as exc:
                logger.warning("GpuLock listener failed for owner=%s: %s", owner, exc)

    @contextmanager
    def lease(self, owner: str, *, timeout: float = -1.0) -> Iterator[None]:
        """Acquire exclusive GPU access for the named stage; blocks concurrent GPU work."""
        acquired = self._mutex.acquire(timeout=timeout) if timeout >= 0 else self._mutex.acquire()
        if not acquired:
            raise TimeoutError(
                f"Không thể chiếm khóa GPU cho '{owner}' (đang bận bởi '{self.active_owner}')."
            )
        with self._state_lock:
            self._active_owner = owner
        self._notify(owner)
        try:
            yield
        finally:
            with self._state_lock:
                self._active_owner = None
            self._mutex.release()
            self._notify(None)


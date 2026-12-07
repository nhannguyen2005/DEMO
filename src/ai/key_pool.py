"""Multi-key Gemini API pool with round-robin rotation and exponential backoff."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


class NoAvailableGeminiKeyError(RuntimeError):
    """Raised when no usable Gemini API keys remain configured or active."""


@dataclass
class _KeyState:
    key: str
    cooldown_until: float = 0.0
    consecutive_rate_limits: int = 0
    invalid: bool = False


def is_overload_503_error(exc: Exception) -> bool:
    """Detect server-side 503 / UNAVAILABLE / high-demand spikes for a specific model."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 503:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "temporarily unavailable",
        )
    )


def is_rate_limit_error(exc: Exception) -> bool:
    """Detect Gemini 429 / per-key quota rate-limit errors (distinct from 503 model overload)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "resource_exhausted",
            "rate limit",
            "quota",
            "too many requests",
        )
    )


def is_auth_error(exc: Exception) -> bool:
    """Detect permanently invalid/revoked API key errors."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {401, 403}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("api_key_invalid", "invalid api key", "permission_denied", "unauthorized")
    )


_RECOMMENDED_MODEL_RE = re.compile(
    r"(?:use|switch to|migrate to)\s+(?:models/)?([a-z0-9][a-z0-9._-]*)",
    re.IGNORECASE,
)


def is_model_not_found_error(exc: Exception) -> bool:
    """Detect permanent 404 / retired / unsupported Gemini model errors (never transient)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 404:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "404 not_found",
            "not_found",
            "is not found for api version",
            "is no longer available",
            "not supported for generatecontent",
        )
    )


def extract_recommended_model(exc: Exception) -> str | None:
    """Extract a replacement model ID if Google's 404 error message explicitly recommends one."""
    match = _RECOMMENDED_MODEL_RE.search(str(exc))
    if not match:
        return None
    candidate = match.group(1).strip().rstrip(".,;:")
    return candidate if candidate.startswith("gemini-") else None


class GeminiKeyPool:
    """Thread-safe pool rotating across multiple Gemini API keys on 429 rate limits."""

    def __init__(
        self,
        keys: list[str],
        *,
        base_backoff_sec: float = 2.0,
        max_backoff_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        cleaned = [k.strip() for k in keys if k and k.strip()]
        if not cleaned:
            raise NoAvailableGeminiKeyError(
                "Chưa cấu hình Gemini API Key. Vui lòng mở Cài đặt → Gemini AI Keys để nhập key."
            )
        self._states: list[_KeyState] = [_KeyState(key=k) for k in cleaned]
        self._cursor = 0
        self._base_backoff = base_backoff_sec
        self._max_backoff = max_backoff_sec
        self._clock = clock
        self._lock = threading.Lock()

    @property
    def total_keys(self) -> int:
        return len(self._states)

    def valid_key_count(self) -> int:
        with self._lock:
            return sum(1 for state in self._states if not state.invalid)

    def acquire(self) -> tuple[str, float]:
        """Return (api_key, wait_seconds) using round-robin over healthy keys."""
        with self._lock:
            valid_indices = [i for i, st in enumerate(self._states) if not st.invalid]
            if not valid_indices:
                raise NoAvailableGeminiKeyError("Tất cả Gemini API Key đều không hợp lệ hoặc bị thu hồi.")

            now = self._clock()
            count = len(self._states)
            for offset in range(count):
                idx = (self._cursor + offset) % count
                state = self._states[idx]
                if not state.invalid and state.cooldown_until <= now:
                    self._cursor = (idx + 1) % count
                    return state.key, 0.0

            # All valid keys are cooling down; choose the one recovering soonest.
            earliest_idx = min(valid_indices, key=lambda i: self._states[i].cooldown_until)
            earliest = self._states[earliest_idx]
            wait_sec = max(0.0, earliest.cooldown_until - now)
            self._cursor = (earliest_idx + 1) % count
            return earliest.key, wait_sec

    def mark_success(self, key: str) -> None:
        with self._lock:
            for state in self._states:
                if state.key == key:
                    state.consecutive_rate_limits = 0
                    state.cooldown_until = 0.0
                    break

    def mark_rate_limited(self, key: str, *, retry_after_sec: float | None = None) -> float:
        with self._lock:
            now = self._clock()
            for state in self._states:
                if state.key == key:
                    state.consecutive_rate_limits += 1
                    computed = self._base_backoff * (2 ** (state.consecutive_rate_limits - 1))
                    delay = min(self._max_backoff, retry_after_sec if retry_after_sec is not None else computed)
                    state.cooldown_until = now + delay
                    return delay
            return self._base_backoff

    def mark_invalid(self, key: str) -> None:
        with self._lock:
            for state in self._states:
                if state.key == key:
                    state.invalid = True
                    break


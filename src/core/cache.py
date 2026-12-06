"""Content-addressed SHA-256 cache for AI responses and TTS audio segments."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CacheStats:
    """Aggregate cache disk usage statistics."""

    file_count: int
    total_bytes: int


def compute_cache_key(**parts: Any) -> str:
    """Compute a deterministic SHA-256 hex key from structured input fields."""
    canonical = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_tts_segment_key(
    *,
    text: str,
    provider: str,
    voice_id: str,
    rate_percent: int,
    pitch_semitones: float,
    model_hash: str = "",
    sample_rate: int = 48000,
) -> str:
    """Canonical TTS segment cache key per AGENTS.md cost-protection rule."""
    return compute_cache_key(
        text=text.strip(),
        provider=provider,
        voice_id=voice_id,
        rate_percent=rate_percent,
        pitch_semitones=round(pitch_semitones, 3),
        model_hash=model_hash,
        sample_rate=sample_rate,
    )


class CacheManager:
    """File-backed content-addressed cache split by namespace ('ai', 'tts', etc.)."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir

    @property
    def root_dir(self) -> Path:
        return self._root

    def _entry_path(self, namespace: str, key: str, suffix: str) -> Path:
        clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        return self._root / namespace / f"{key}{clean_suffix}"

    def get_path(self, namespace: str, key: str, suffix: str = ".bin") -> Path | None:
        candidate = self._entry_path(namespace, key, suffix)
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        return None

    def get_bytes(self, namespace: str, key: str, suffix: str = ".bin") -> bytes | None:
        path = self.get_path(namespace, key, suffix)
        return path.read_bytes() if path is not None else None

    def put_bytes(self, namespace: str, key: str, data: bytes, suffix: str = ".bin") -> Path:
        target = self._entry_path(namespace, key, suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.tmp")
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        return target

    def get_json(self, namespace: str, key: str) -> dict[str, Any] | None:
        raw = self.get_bytes(namespace, key, suffix=".json")
        if raw is None:
            return None
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None

    def put_json(self, namespace: str, key: str, payload: dict[str, Any]) -> Path:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        return self.put_bytes(namespace, key, encoded, suffix=".json")

    def stats(self, namespace: str | None = None) -> CacheStats:
        base = self._root / namespace if namespace else self._root
        if not base.exists():
            return CacheStats(file_count=0, total_bytes=0)
        count = 0
        total = 0
        for path in base.rglob("*"):
            if path.is_file():
                count += 1
                total += path.stat().st_size
        return CacheStats(file_count=count, total_bytes=total)

    def clear(self, namespace: str | None = None) -> int:
        base = self._root / namespace if namespace else self._root
        if not base.exists():
            return 0
        removed = 0
        for path in list(base.rglob("*")):
            if path.is_file():
                path.unlink(missing_ok=True)
                removed += 1
        return removed


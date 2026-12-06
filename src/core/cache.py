"""Content-addressed SHA-256 cache for AI responses and TTS audio segments."""

from __future__ import annotations

import hashlib
import json
import os
import time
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

    def prune_older_than(
        self,
        max_age_days: float,
        namespace: str | None = None,
        *,
        now_ts: float | None = None,
    ) -> tuple[int, int]:
        """Delete cache files older than ``max_age_days``; return (removed_files, freed_bytes)."""
        base = self._root / namespace if namespace else self._root
        if not base.exists():
            return 0, 0
        cutoff = (now_ts if now_ts is not None else time.time()) - max(0.0, max_age_days) * 86400.0
        removed = 0
        freed = 0
        for path in list(base.rglob("*")):
            if path.is_file():
                st = path.stat()
                if st.st_mtime < cutoff:
                    freed += st.st_size
                    path.unlink(missing_ok=True)
                    removed += 1
        return removed, freed

    def prune_to_max_bytes(
        self,
        max_bytes: int,
        namespace: str | None = None,
    ) -> tuple[int, int]:
        """Evict oldest cache files first until total size <= max_bytes."""
        base = self._root / namespace if namespace else self._root
        if not base.exists() or max_bytes < 0:
            return 0, 0
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for path in base.rglob("*"):
            if path.is_file():
                st = path.stat()
                entries.append((st.st_mtime, st.st_size, path))
                total += st.st_size
        if total <= max_bytes:
            return 0, 0
        entries.sort(key=lambda item: item[0])  # oldest first
        removed = 0
        freed = 0
        for _, size, path in entries:
            if total <= max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= size
            freed += size
            removed += 1
        return removed, freed


def cleanup_temp_previews(projects_root: Path) -> tuple[int, int]:
    """Remove temporary Quick Preview clips and leftover .tmp files across all projects."""
    if not projects_root.is_dir():
        return 0, 0
    removed = 0
    freed = 0
    patterns = ("**/exports/preview_clip*.mp4", "**/work/preview_*.ass", "**/*.tmp")
    seen: set[Path] = set()
    for pat in patterns:
        for candidate in projects_root.glob(pat):
            if candidate.is_file() and candidate not in seen:
                seen.add(candidate)
                freed += candidate.stat().st_size
                candidate.unlink(missing_ok=True)
                removed += 1
    return removed, freed


def format_bytes(num_bytes: int) -> str:
    """Format byte counts into readable B / KB / MB / GB strings."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


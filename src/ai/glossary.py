"""Persistent Chinese-to-Vietnamese glossary store and prompt formatter."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from pydantic import TypeAdapter

from src.core.config import atomic_write_text
from src.core.models import GlossaryEntry

_GLOSSARY_ADAPTER = TypeAdapter(list[GlossaryEntry])
_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")


class GlossaryStore:
    """Loads, saves, deduplicates, and merges series glossary entries."""

    def load(self, path: Path) -> list[GlossaryEntry]:
        if not path.is_file():
            return []
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        return _GLOSSARY_ADAPTER.validate_json(raw)

    def save(self, path: Path, entries: list[GlossaryEntry]) -> Path:
        deduped = merge_glossary_entries([], entries)
        payload = _GLOSSARY_ADAPTER.dump_json(deduped, indent=2).decode("utf-8")
        atomic_write_text(path, payload + "\n")
        return path


def merge_glossary_entries(
    existing: Iterable[GlossaryEntry],
    incoming: Iterable[GlossaryEntry],
    *,
    overwrite_existing: bool = False,
) -> list[GlossaryEntry]:
    """Merge glossary entries deduplicated by trimmed Chinese source term."""
    ordered: dict[str, GlossaryEntry] = {}
    for entry in existing:
        key = entry.source.strip()
        if key:
            ordered[key] = entry.model_copy(update={"source": key, "target": entry.target.strip()})

    for entry in incoming:
        key = entry.source.strip()
        target = entry.target.strip()
        if not key or not target:
            continue
        if key not in ordered or overwrite_existing:
            ordered[key] = entry.model_copy(update={"source": key, "target": target})
    return list(ordered.values())


def glossary_fingerprint(entries: Iterable[GlossaryEntry]) -> str:
    """Return a deterministic SHA-256 hash of glossary entries for cache invalidation."""
    canonical = [
        {
            "source": e.source.strip(),
            "target": e.target.strip(),
            "category": e.category,
            "notes": e.notes.strip(),
        }
        for e in sorted(entries, key=lambda item: item.source.strip())
        if e.source.strip()
    ]
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def format_glossary_for_prompt(
    entries: Iterable[GlossaryEntry],
    *,
    filter_text: str | None = None,
    max_entries: int = 120,
) -> str:
    """Format glossary entries for Gemini prompt injection, filtering when large."""
    all_entries = [e for e in entries if e.source.strip() and e.target.strip()]
    if not all_entries:
        return "(Chưa có từ điển thuật ngữ cố định)"

    selected = all_entries
    if filter_text and len(all_entries) > max_entries:
        relevant = [
            e
            for e in all_entries
            if e.source in filter_text or e.target.lower() in filter_text.lower()
        ]
        selected = relevant or all_entries[:max_entries]
    else:
        selected = all_entries[:max_entries]

    lines = []
    for entry in selected:
        note = f" ({entry.notes})" if entry.notes.strip() else ""
        lines.append(f"- {entry.source} => {entry.target} [{entry.category}]{note}")
    return "\n".join(lines)


def parse_glossary_suggestions(raw_text: str) -> list[GlossaryEntry]:
    """Parse Gemini's JSON array of suggested glossary terms, tolerating code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        return []
    match = _JSON_ARRAY_RE.search(cleaned)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []

    valid_categories = {"character", "term", "title", "location", "other"}
    suggestions: list[GlossaryEntry] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        target = str(item.get("target", "")).strip()
        if not source or not target:
            continue
        category = str(item.get("category", "term")).strip().lower()
        if category not in valid_categories:
            category = "other"
        notes = str(item.get("notes", "")).strip()
        suggestions.append(
            GlossaryEntry(source=source, target=target, category=category, notes=notes)  # type: ignore[arg-type]
        )
    return merge_glossary_entries([], suggestions)


"""Audio script spoken-Vietnamese normalizer and [pause:...] pacing parser."""

from __future__ import annotations

import re

from src.core.models import Segment

PAUSE_TAG_RE = re.compile(
    r"\[(?:pause|chapter_break)\s*:\s*(\d+(?:\.\d+)?)\s*(ms|s)?\]",
    re.IGNORECASE,
)

_MARKDOWN_DECORATION_RE = re.compile(r"(?:\*\*|__|##+|`+)")
_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bTP\.?\s*HCM\b", re.IGNORECASE), "thành phố Hồ Chí Minh"),
    (re.compile(r"\bkm/h\b", re.IGNORECASE), "ki lô mét trên giờ"),
    (re.compile(r"(\d+)\s*%"), r"\1 phần trăm"),
)


def parse_pause_ms(raw_value: str, unit: str | None) -> int:
    """Convert a parsed pause tag value + unit ('s' or 'ms') into clamped milliseconds."""
    numeric = float(raw_value)
    ms = int(round(numeric)) if unit and unit.lower() == "ms" else int(round(numeric * 1000.0))
    return max(0, min(ms, 10000))


def normalize_spoken_vietnamese(text: str) -> str:
    """Clean markdown artifacts and common spoken-audio symbols while preserving pause tags."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _MARKDOWN_DECORATION_RE.sub("", cleaned)
    for pattern, replacement in _ABBREVIATIONS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def parse_script_to_segments(
    polished_text: str,
    *,
    default_pause_ms: int = 500,
    scene_break_pause_ms: int = 900,
) -> list[Segment]:
    """Parse polished audio script with [pause:0.8s] tags into ordered Segment models."""
    normalized = normalize_spoken_vietnamese(polished_text)
    if not normalized:
        return []

    segments: list[Segment] = []
    pending_before_ms = 0

    # Split by blank lines to preserve paragraph/scene break cadence.
    blocks = re.split(r"\n\s*\n", normalized)
    for block_idx, block in enumerate(blocks):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        block_text = " ".join(lines)

        pos = 0
        block_segments_start = len(segments)
        for match in PAUSE_TAG_RE.finditer(block_text):
            chunk = block_text[pos : match.start()].strip()
            pause_ms = parse_pause_ms(match.group(1), match.group(2))
            if chunk:
                segments.append(
                    Segment(
                        order=len(segments),
                        text=chunk,
                        pause_before_ms=pending_before_ms,
                        pause_after_ms=pause_ms,
                    )
                )
                pending_before_ms = 0
            elif segments:
                segments[-1].pause_after_ms = min(10000, segments[-1].pause_after_ms + pause_ms)
            else:
                pending_before_ms = min(10000, pending_before_ms + pause_ms)
            pos = match.end()

        tail = block_text[pos:].strip()
        if tail:
            is_last_block = block_idx == len(blocks) - 1
            after_ms = default_pause_ms if is_last_block else scene_break_pause_ms
            segments.append(
                Segment(
                    order=len(segments),
                    text=tail,
                    pause_before_ms=pending_before_ms,
                    pause_after_ms=after_ms,
                )
            )
            pending_before_ms = 0
        elif len(segments) == block_segments_start:
            continue

    for idx, seg in enumerate(segments):
        seg.order = idx
    return segments


def segments_to_tagged_script(segments: list[Segment]) -> str:
    """Render ordered Segment models back into human-readable [pause:...] script text."""
    lines: list[str] = []
    for seg in sorted(segments, key=lambda item: item.order):
        parts: list[str] = []
        if seg.pause_before_ms > 0:
            parts.append(f"[pause:{seg.pause_before_ms / 1000:.2f}s]".replace(".00s]", "s]"))
        parts.append(seg.text.strip())
        if seg.pause_after_ms > 0:
            tag = f"[pause:{seg.pause_after_ms / 1000:.2f}s]".rstrip()
            tag = re.sub(r"(\.\d*?)0+s\]$", r"\1s]", tag).replace(".s]", "s]")
            parts.append(tag)
        lines.append(" ".join(p for p in parts if p))
    return "\n\n".join(lines)

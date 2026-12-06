"""Smart paragraph/sentence chunker with sliding-window context overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\.…])\s*")


@dataclass(frozen=True)
class TextChunk:
    """Single chapter slice with read-only trailing context from the previous slice."""

    index: int
    text: str
    context_prefix: str = ""


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        return [paragraph[i : i + max_chars] for i in range(0, len(paragraph), max_chars)]

    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(
                sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)
            )
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)
    return pieces


def split_into_chunks(
    text: str,
    *,
    max_chars: int = 2500,
    overlap_chars: int = 300,
) -> list[TextChunk]:
    """Split a long chapter along paragraph/sentence boundaries with read-only overlap."""
    stripped = text.strip()
    if not stripped:
        return []

    max_chars = max(200, max_chars)
    overlap_chars = max(0, min(overlap_chars, max_chars // 2))

    raw_paragraphs = [p.strip() for p in re.split(r"\n+", stripped) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_long_paragraph(para, max_chars))

    raw_chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        extra = len(unit) + (2 if current_parts else 0)
        if current_parts and current_len + extra > max_chars:
            raw_chunks.append("\n\n".join(current_parts))
            current_parts = [unit]
            current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += extra

    if current_parts:
        raw_chunks.append("\n\n".join(current_parts))

    result: list[TextChunk] = []
    for idx, body in enumerate(raw_chunks):
        prefix = ""
        if idx > 0 and overlap_chars > 0:
            prev_body = raw_chunks[idx - 1]
            prefix = prev_body[-overlap_chars:].strip()
        result.append(TextChunk(index=idx, text=body, context_prefix=prefix))
    return result


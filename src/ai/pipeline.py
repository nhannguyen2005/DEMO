"""Orchestrated 3-stage Gemini script pipeline (Translate, Rewrite, Polish) + Diff helper."""

from __future__ import annotations

import difflib
import html
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from src.ai.chunker import split_into_chunks
from src.ai.gemini_client import GenerationCancelledError, TextGenerator
from src.ai.glossary import (
    format_glossary_for_prompt,
    glossary_fingerprint,
    merge_glossary_entries,
    parse_glossary_suggestions,
)
from src.ai.importer import clean_chinese_source
from src.ai.pacing import normalize_spoken_vietnamese, parse_script_to_segments
from src.ai.prompts import (
    PROMPT_VERSION,
    SYSTEM_POLISHER,
    SYSTEM_REWRITER,
    SYSTEM_TRANSLATOR,
    build_glossary_extract_prompt,
    build_polish_prompt,
    build_rewrite_prompt,
    build_translate_prompt,
)
from src.core.cache import CacheManager, compute_cache_key
from src.core.models import AIConfig, GlossaryEntry, Segment

StageName = Literal["translate", "glossary", "rewrite", "polish"]


@dataclass(frozen=True)
class PipelineProgress:
    """Progress snapshot emitted for Qt progress bar updates."""

    stage: StageName
    current: int
    total: int
    message: str


@dataclass
class PipelineStats:
    """Token and cache hit telemetry across a pipeline run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    api_calls: int = 0


@dataclass
class FullPipelineResult:
    """Combined outputs from running Translate -> Rewrite -> Polish & Segment."""

    translated_text: str
    rewritten_text: str
    polished_text: str
    segments: list[Segment]
    suggested_glossary: list[GlossaryEntry] = field(default_factory=list)
    stats: PipelineStats = field(default_factory=PipelineStats)


@dataclass(frozen=True)
class DiffSummary:
    """Side-by-side HTML diff and rewrite divergence metrics."""

    left_html: str
    right_html: str
    change_ratio_percent: float
    left_words: int
    right_words: int


ProgressCallback = Callable[[PipelineProgress], None]
CancelCheck = Callable[[], bool]


def compute_diff_summary(left_text: str, right_text: str) -> DiffSummary:
    """Render side-by-side dark-studio HTML highlighting differences between two scripts."""
    left_lines = left_text.splitlines()
    right_lines = right_text.splitlines()
    matcher = difflib.SequenceMatcher(None, left_lines, right_lines)

    left_parts: list[str] = []
    right_parts: list[str] = []

    def _wrap(line: str, bg: str, fg: str = "#E6EAF2") -> str:
        safe = html.escape(line) if line else "&nbsp;"
        return (
            f'<div style="background:{bg};color:{fg};padding:2px 6px;'
            f'margin:1px 0;border-radius:3px;white-space:pre-wrap;">{safe}</div>'
        )

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ln in left_lines[i1:i2]:
                left_parts.append(_wrap(ln, "transparent", "#CBD5E1"))
            for ln in right_lines[j1:j2]:
                right_parts.append(_wrap(ln, "transparent", "#CBD5E1"))
        elif tag == "delete":
            for ln in left_lines[i1:i2]:
                left_parts.append(_wrap(ln, "#3B1820", "#FCA5A5"))
        elif tag == "insert":
            for ln in right_lines[j1:j2]:
                right_parts.append(_wrap(ln, "#123126", "#6EE7B7"))
        elif tag == "replace":
            for ln in left_lines[i1:i2]:
                left_parts.append(_wrap(ln, "#3B2814", "#FCD34D"))
            for ln in right_lines[j1:j2]:
                right_parts.append(_wrap(ln, "#172E4A", "#93C5FD"))

    word_matcher = difflib.SequenceMatcher(None, left_text.split(), right_text.split())
    similarity = word_matcher.ratio() if (left_text.strip() or right_text.strip()) else 1.0
    change_percent = round((1.0 - similarity) * 100.0, 1)

    style_wrap = '<div style="font-family:Segoe UI,Arial,sans-serif;font-size:13px;line-height:1.5;">{}</div>'
    return DiffSummary(
        left_html=style_wrap.format("".join(left_parts)),
        right_html=style_wrap.format("".join(right_parts)),
        change_ratio_percent=change_percent,
        left_words=len(left_text.split()),
        right_words=len(right_text.split()),
    )


class ScriptPipeline:
    """Executes chunked Gemini translation, anti-copyright rewrite, polishing, and segmentation."""

    def __init__(
        self,
        generator: TextGenerator,
        cache: CacheManager | None = None,
    ) -> None:
        self._generator = generator
        self._cache = cache

    def translate(
        self,
        chinese_text: str,
        config: AIConfig,
        glossary: list[GlossaryEntry],
        *,
        extract_glossary: bool = True,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        stats: PipelineStats | None = None,
    ) -> tuple[str, list[GlossaryEntry]]:
        stats = stats if stats is not None else PipelineStats()
        cleaned = clean_chinese_source(chinese_text)
        if not cleaned:
            raise ValueError("Chưa có nội dung tiếng Trung để dịch.")

        chunks = split_into_chunks(
            cleaned,
            max_chars=config.chunk_char_limit,
            overlap_chars=config.context_overlap_chars,
        )
        gloss_hash = glossary_fingerprint(glossary)
        translated_chunks: list[str] = []

        for idx, chunk in enumerate(chunks, start=1):
            self._check_cancelled(cancel_check)
            self._emit(
                progress_cb,
                "translate",
                idx,
                len(chunks),
                f"Đang dịch đoạn {idx}/{len(chunks)}...",
            )
            glossary_text = format_glossary_for_prompt(glossary, filter_text=chunk.text)
            cache_key = compute_cache_key(
                stage="translate",
                prompt_version=PROMPT_VERSION,
                model=config.model,
                style=config.storytelling_style,
                glossary_hash=gloss_hash,
                context_prefix=chunk.context_prefix,
                text=chunk.text,
            )
            cached = self._cache.get_json("ai", cache_key) if self._cache else None
            if cached and isinstance(cached.get("text"), str):
                stats.cache_hits += 1
                translated_chunks.append(cached["text"])
                continue

            prompt = build_translate_prompt(
                chunk_text=chunk.text,
                context_prefix=chunk.context_prefix,
                glossary_text=glossary_text,
                storytelling_style=config.storytelling_style,
            )
            gen = self._generator.generate(
                prompt=prompt,
                system_instruction=SYSTEM_TRANSLATOR,
                model=config.model,
                temperature=0.35,
                cancel_check=cancel_check,
            )
            stats.api_calls += 1
            stats.input_tokens += gen.input_tokens
            stats.output_tokens += gen.output_tokens
            translated_chunks.append(gen.text)
            if self._cache:
                self._cache.put_json("ai", cache_key, {"text": gen.text})

        full_translation = "\n\n".join(part.strip() for part in translated_chunks if part.strip())

        suggestions: list[GlossaryEntry] = []
        if extract_glossary and full_translation:
            self._check_cancelled(cancel_check)
            self._emit(progress_cb, "glossary", 1, 1, "Đang trích xuất gợi ý từ điển Glossary...")
            suggestions = self._extract_glossary_suggestions(
                cleaned, full_translation, config, glossary, cancel_check, stats
            )

        return full_translation, suggestions

    def _extract_glossary_suggestions(
        self,
        chinese_text: str,
        vietnamese_text: str,
        config: AIConfig,
        existing: list[GlossaryEntry],
        cancel_check: CancelCheck | None,
        stats: PipelineStats,
    ) -> list[GlossaryEntry]:
        existing_sources = {e.source.strip() for e in existing}
        gloss_hash = glossary_fingerprint(existing)
        cache_key = compute_cache_key(
            stage="glossary",
            prompt_version=PROMPT_VERSION,
            model=config.model,
            glossary_hash=gloss_hash,
            cn=chinese_text[:4000],
            vi=vietnamese_text[:5000],
        )
        cached = self._cache.get_json("ai", cache_key) if self._cache else None
        if cached and isinstance(cached.get("raw"), str):
            stats.cache_hits += 1
            parsed = parse_glossary_suggestions(cached["raw"])
        else:
            prompt = build_glossary_extract_prompt(
                chinese_text=chinese_text,
                vietnamese_text=vietnamese_text,
                existing_glossary_text=format_glossary_for_prompt(existing),
            )
            gen = self._generator.generate(
                prompt=prompt,
                system_instruction=SYSTEM_TRANSLATOR,
                model=config.model,
                temperature=0.2,
                cancel_check=cancel_check,
            )
            stats.api_calls += 1
            stats.input_tokens += gen.input_tokens
            stats.output_tokens += gen.output_tokens
            if self._cache:
                self._cache.put_json("ai", cache_key, {"raw": gen.text})
            parsed = parse_glossary_suggestions(gen.text)

        return [item for item in parsed if item.source.strip() not in existing_sources]

    def rewrite(
        self,
        translated_text: str,
        config: AIConfig,
        glossary: list[GlossaryEntry],
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        stats: PipelineStats | None = None,
    ) -> str:
        stats = stats if stats is not None else PipelineStats()
        cleaned = translated_text.strip()
        if not cleaned:
            raise ValueError("Chưa có bản dịch tiếng Việt để viết lại tránh bản quyền.")

        chunks = split_into_chunks(
            cleaned,
            max_chars=max(config.chunk_char_limit, 3200),
            overlap_chars=0,
        )
        gloss_hash = glossary_fingerprint(glossary)
        rewritten_chunks: list[str] = []

        for idx, chunk in enumerate(chunks, start=1):
            self._check_cancelled(cancel_check)
            self._emit(
                progress_cb,
                "rewrite",
                idx,
                len(chunks),
                f"Đang viết lại tránh bản quyền ({config.rewrite_level}) đoạn {idx}/{len(chunks)}...",
            )
            glossary_text = format_glossary_for_prompt(glossary, filter_text=chunk.text)
            cache_key = compute_cache_key(
                stage="rewrite",
                prompt_version=PROMPT_VERSION,
                model=config.model,
                rewrite_level=config.rewrite_level,
                style=config.storytelling_style,
                glossary_hash=gloss_hash,
                text=chunk.text,
            )
            cached = self._cache.get_json("ai", cache_key) if self._cache else None
            if cached and isinstance(cached.get("text"), str):
                stats.cache_hits += 1
                rewritten_chunks.append(cached["text"])
                continue

            prompt = build_rewrite_prompt(
                translated_text=chunk.text,
                rewrite_level=config.rewrite_level,
                glossary_text=glossary_text,
                storytelling_style=config.storytelling_style,
            )
            gen = self._generator.generate(
                prompt=prompt,
                system_instruction=SYSTEM_REWRITER,
                model=config.model,
                temperature=0.65 if config.rewrite_level == "deep" else 0.5,
                cancel_check=cancel_check,
            )
            stats.api_calls += 1
            stats.input_tokens += gen.input_tokens
            stats.output_tokens += gen.output_tokens
            rewritten_chunks.append(gen.text)
            if self._cache:
                self._cache.put_json("ai", cache_key, {"text": gen.text})

        return "\n\n".join(part.strip() for part in rewritten_chunks if part.strip())

    def polish_and_segment(
        self,
        script_text: str,
        config: AIConfig,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        stats: PipelineStats | None = None,
    ) -> tuple[str, list[Segment]]:
        stats = stats if stats is not None else PipelineStats()
        cleaned = script_text.strip()
        if not cleaned:
            raise ValueError("Chưa có kịch bản để trau chuốt và tách nhịp.")

        chunks = split_into_chunks(
            cleaned,
            max_chars=max(config.chunk_char_limit, 3200),
            overlap_chars=0,
        )
        polished_chunks: list[str] = []

        for idx, chunk in enumerate(chunks, start=1):
            self._check_cancelled(cancel_check)
            self._emit(
                progress_cb,
                "polish",
                idx,
                len(chunks),
                f"Đang trau chuốt văn nói & gắn nhịp đoạn {idx}/{len(chunks)}...",
            )
            cache_key = compute_cache_key(
                stage="polish",
                prompt_version=PROMPT_VERSION,
                model=config.model,
                style=config.storytelling_style,
                text=chunk.text,
            )
            cached = self._cache.get_json("ai", cache_key) if self._cache else None
            if cached and isinstance(cached.get("text"), str):
                stats.cache_hits += 1
                polished_chunks.append(cached["text"])
                continue

            prompt = build_polish_prompt(
                script_text=chunk.text,
                storytelling_style=config.storytelling_style,
            )
            gen = self._generator.generate(
                prompt=prompt,
                system_instruction=SYSTEM_POLISHER,
                model=config.model,
                temperature=0.35,
                cancel_check=cancel_check,
            )
            stats.api_calls += 1
            stats.input_tokens += gen.input_tokens
            stats.output_tokens += gen.output_tokens
            polished_chunks.append(gen.text)
            if self._cache:
                self._cache.put_json("ai", cache_key, {"text": gen.text})

        polished = normalize_spoken_vietnamese(
            "\n\n".join(part.strip() for part in polished_chunks if part.strip())
        )
        segments = parse_script_to_segments(polished)
        return polished, segments

    def run_full_pipeline(
        self,
        chinese_text: str,
        config: AIConfig,
        glossary: list[GlossaryEntry],
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> FullPipelineResult:
        stats = PipelineStats()
        translated, suggested = self.translate(
            chinese_text,
            config,
            glossary,
            extract_glossary=True,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            stats=stats,
        )
        merged_glossary = merge_glossary_entries(glossary, suggested)
        rewritten = self.rewrite(
            translated,
            config,
            merged_glossary,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            stats=stats,
        )
        polished, segments = self.polish_and_segment(
            rewritten,
            config,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            stats=stats,
        )
        return FullPipelineResult(
            translated_text=translated,
            rewritten_text=rewritten,
            polished_text=polished,
            segments=segments,
            suggested_glossary=suggested,
            stats=stats,
        )

    @staticmethod
    def _emit(
        progress_cb: ProgressCallback | None,
        stage: StageName,
        current: int,
        total: int,
        message: str,
    ) -> None:
        if progress_cb is not None:
            progress_cb(PipelineProgress(stage=stage, current=current, total=total, message=message))

    @staticmethod
    def _check_cancelled(cancel_check: CancelCheck | None) -> None:
        if cancel_check and cancel_check():
            raise GenerationCancelledError("Đã hủy tác vụ AI theo yêu cầu người dùng.")


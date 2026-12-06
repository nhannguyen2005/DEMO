"""End-to-end mocked tests for ScriptPipeline, SHA-256 AI caching, and 3-column Diff."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from src.ai.gemini_client import GenerationResult
from src.ai.pipeline import ScriptPipeline, compute_diff_summary
from src.core.cache import CacheManager
from src.core.models import AIConfig, GlossaryEntry


class _StubGenerator:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        self.prompts.append(prompt)
        if "Chỉ trả về duy nhất một mảng JSON hợp lệ" in prompt:
            return GenerationResult(
                text='[{"source": "铁柱", "target": "Thiết Trụ", "category": "character", "notes": "tên lúc nhỏ"}]',
                model=model,
                input_tokens=50,
                output_tokens=20,
            )
        if "NỘI DUNG TIẾNG TRUNG CẦN DỊCH" in prompt:
            return GenerationResult(
                text="Vương Lâm bước ra khỏi sơn cốc.\n\nThiết Trụ đứng chờ dưới gốc cây cổ thụ.",
                model=model,
                input_tokens=100,
                output_tokens=60,
            )
        if "NỘI DUNG CẦN VIẾT LẠI" in prompt:
            return GenerationResult(
                text="Dưới ánh trăng mờ, Vương Lâm thong thả rời khỏi thung lũng u tịch.\n\nBên gốc cổ thụ, Thiết Trụ đã đợi sẵn từ lâu.",
                model=model,
                input_tokens=120,
                output_tokens=70,
            )
        return GenerationResult(
            text="Dưới ánh trăng mờ, Vương Lâm thong thả rời khỏi thung lũng u tịch. [pause:0.8s]\n\nBên gốc cổ thụ, Thiết Trụ đã đợi sẵn từ lâu. [pause:1.2s]",
            model=model,
            input_tokens=110,
            output_tokens=80,
        )


def test_full_pipeline_executes_all_stages_and_caches_by_sha256(tmp_path: Path) -> None:
    stub = _StubGenerator()
    cache = CacheManager(tmp_path / "cache")
    pipeline = ScriptPipeline(generator=stub, cache=cache)

    config = AIConfig(model="gemini-2.5-flash", rewrite_level="medium")
    glossary = [GlossaryEntry(source="王林", target="Vương Lâm", category="character")]
    chinese = "王林走出山谷。\n\n铁柱在古树下等待。"

    first = pipeline.run_full_pipeline(chinese, config, glossary)
    assert "Vương Lâm" in first.translated_text
    assert "thung lũng u tịch" in first.rewritten_text
    assert len(first.segments) == 2
    assert first.segments[0].pause_after_ms == 800
    assert first.segments[1].pause_after_ms == 1200
    assert len(first.suggested_glossary) == 1
    assert first.suggested_glossary[0].source == "铁柱"
    assert first.stats.api_calls == 4
    assert first.stats.cache_hits == 0

    # Re-running with identical inputs hits SHA-256 cache with zero new API calls.
    second = pipeline.run_full_pipeline(chinese, config, glossary)
    assert second.stats.api_calls == 0
    assert second.stats.cache_hits == 4
    assert second.polished_text == first.polished_text

    # Changing rewrite level invalidates only rewrite (+ downstream polish if text changed).
    deep_config = config.model_copy(update={"rewrite_level": "deep"})
    third = pipeline.run_full_pipeline(chinese, deep_config, glossary)
    assert third.stats.cache_hits >= 2  # translate + glossary stayed cached
    assert third.stats.api_calls >= 1


def test_compute_diff_summary_highlights_changes_and_ratio() -> None:
    left = "Vương Lâm bước ra khỏi sơn cốc.\nTrời bắt đầu mưa."
    right = "Dưới màn đêm, Vương Lâm lặng lẽ rời khỏi thung lũng.\nTrời bắt đầu mưa."
    diff = compute_diff_summary(left, right)
    assert diff.change_ratio_percent > 20.0
    assert diff.left_words > 0
    assert diff.right_words > 0
    assert "#3B2814" in diff.left_html
    assert "#172E4A" in diff.right_html


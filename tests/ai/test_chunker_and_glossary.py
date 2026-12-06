"""Tests for sliding-window Chinese chunker and series GlossaryStore."""

from __future__ import annotations

from pathlib import Path

from src.ai.chunker import split_into_chunks
from src.ai.glossary import (
    GlossaryStore,
    format_glossary_for_prompt,
    glossary_fingerprint,
    merge_glossary_entries,
    parse_glossary_suggestions,
)
from src.core.models import GlossaryEntry


def test_chunker_splits_10k_chinese_chapter_with_context_overlap() -> None:
    paragraphs = [f"第{i}段：王林踏着飞剑穿过云层，心中思绪万千，远处的山峰若隐若现。" * 8 for i in range(45)]
    chapter = "\n\n".join(paragraphs)
    assert len(chapter) > 10_000

    chunks = split_into_chunks(chapter, max_chars=2500, overlap_chars=250)
    assert len(chunks) >= 4
    assert chunks[0].context_prefix == ""
    for chunk in chunks:
        assert len(chunk.text) <= 2500
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.context_prefix
        assert prev.text.endswith(curr.context_prefix)


def test_chunker_splits_single_giant_paragraph_on_sentence_boundaries() -> None:
    giant = "韩立冷哼一声，袖袍一挥。" * 80
    chunks = split_into_chunks(giant, max_chars=300, overlap_chars=50)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)


def test_glossary_store_merge_fingerprint_and_json_parser(tmp_path: Path) -> None:
    store = GlossaryStore()
    path = tmp_path / "glossary.json"
    initial = [
        GlossaryEntry(source="王林", target="Vương Lâm", category="character", notes="nam chính"),
        GlossaryEntry(source="筑基期", target="Trúc Cơ kỳ", category="term"),
    ]
    store.save(path, initial)
    loaded = store.load(path)
    assert len(loaded) == 2

    raw_ai = """```json
    [
      {"source": "王林", "target": "Vương Lân (sai)", "category": "character"},
      {"source": "恒岳派", "target": "Hằng Nhạc Phái", "category": "location", "notes": "tông môn"}
    ]
    ```"""
    suggested = parse_glossary_suggestions(raw_ai)
    assert len(suggested) == 2

    # Merging preserves existing manual translation for 王林 and adds 恒岳派.
    merged = merge_glossary_entries(loaded, suggested, overwrite_existing=False)
    by_src = {e.source: e for e in merged}
    assert by_src["王林"].target == "Vương Lâm"
    assert by_src["恒岳派"].target == "Hằng Nhạc Phái"

    assert glossary_fingerprint(loaded) != glossary_fingerprint(merged)
    prompt_str = format_glossary_for_prompt(merged)
    assert "王林 => Vương Lâm [character]" in prompt_str
    assert "恒岳派 => Hằng Nhạc Phái [location]" in prompt_str


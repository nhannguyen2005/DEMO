"""Tests for spoken Vietnamese normalization and [pause:...] pacing parser."""

from __future__ import annotations

from src.ai.pacing import (
    normalize_spoken_vietnamese,
    parse_script_to_segments,
    segments_to_tagged_script,
)


def test_normalize_spoken_vietnamese_cleans_markdown_and_symbols() -> None:
    raw = "**Chương một**: Anh ấy chạy 60 km/h với 100% sức lực tới TP.HCM."
    cleaned = normalize_spoken_vietnamese(raw)
    assert "**" not in cleaned
    assert "60 ki lô mét trên giờ" in cleaned
    assert "100 phần trăm" in cleaned
    assert "thành phố Hồ Chí Minh" in cleaned


def test_parse_script_to_segments_and_round_trip() -> None:
    script = (
        "[pause:0.3s] Đêm khuya thanh vắng. [pause:0.8s] Gió lạnh thổi qua đỉnh núi. [pause:650ms]\n\n"
        "Vương Lâm chậm rãi mở mắt. [chapter_break:1.5s]"
    )
    segments = parse_script_to_segments(script)
    assert len(segments) == 3

    assert segments[0].text == "Đêm khuya thanh vắng."
    assert segments[0].pause_before_ms == 300
    assert segments[0].pause_after_ms == 800

    assert segments[1].text == "Gió lạnh thổi qua đỉnh núi."
    assert segments[1].pause_before_ms == 0
    assert segments[1].pause_after_ms == 650

    assert segments[2].text == "Vương Lâm chậm rãi mở mắt."
    assert segments[2].pause_after_ms == 1500

    rendered = segments_to_tagged_script(segments)
    reparsed = parse_script_to_segments(rendered)
    assert [(s.text, s.pause_before_ms, s.pause_after_ms) for s in reparsed] == [
        (s.text, s.pause_before_ms, s.pause_after_ms) for s in segments
    ]


"""Tests for content-addressed SHA-256 AI & TTS cache."""

from __future__ import annotations

from pathlib import Path

from src.core.cache import CacheManager, compute_tts_segment_key


def test_tts_cache_key_changes_when_any_synthesis_param_changes() -> None:
    base = compute_tts_segment_key(
        text="Xin chào các bạn.",
        provider="edge_tts",
        voice_id="vi-VN-NamMinhNeural",
        rate_percent=0,
        pitch_semitones=0.0,
        model_hash="",
        sample_rate=48000,
    )
    same = compute_tts_segment_key(
        text="  Xin chào các bạn.  ",
        provider="edge_tts",
        voice_id="vi-VN-NamMinhNeural",
        rate_percent=0,
        pitch_semitones=0.0,
        model_hash="",
        sample_rate=48000,
    )
    different_rate = compute_tts_segment_key(
        text="Xin chào các bạn.",
        provider="edge_tts",
        voice_id="vi-VN-NamMinhNeural",
        rate_percent=10,
        pitch_semitones=0.0,
        model_hash="",
        sample_rate=48000,
    )
    assert base == same
    assert base != different_rate


def test_cache_manager_put_get_stats_and_clear(tmp_path: Path) -> None:
    cache = CacheManager(tmp_path / "cache")
    key = "abc123"
    assert cache.get_bytes("tts", key, ".wav") is None

    saved = cache.put_bytes("tts", key, b"RIFFDATA", ".wav")
    assert saved.is_file()
    assert cache.get_bytes("tts", key, ".wav") == b"RIFFDATA"

    cache.put_json("ai", "k1", {"translated": "Xin chào"})
    assert cache.get_json("ai", "k1") == {"translated": "Xin chào"}

    stats = cache.stats()
    assert stats.file_count == 2
    assert stats.total_bytes > 8

    removed = cache.clear("tts")
    assert removed == 1
    assert cache.get_bytes("tts", key, ".wav") is None
    assert cache.get_json("ai", "k1") == {"translated": "Xin chào"}


"""Tests for AGENTS.md TTS segment SHA-256 caching and selective re-synthesis."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.core.cache import CacheManager
from src.core.models import Project, Segment, WordTiming
from src.tts.base import SynthesisRequest, SynthesisResult, VoiceInfo
from src.tts.engine import TTSEngine


def _make_sine_wav(duration_sec: float = 0.25, sample_rate: int = 24000, freq: float = 440.0) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False, dtype=np.float32)
    samples = 0.25 * np.sin(2.0 * np.pi * freq * t)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


class _CountingStubProvider:
    id = "edge_tts"
    display_name = "Stub TTS"
    requires_api_key = False
    supports_word_timings = True
    requires_gpu = False

    def __init__(self) -> None:
        self.calls: list[str] = []

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="vi-VN-NamMinhNeural", name="Stub")]

    def check_credentials(self) -> tuple[bool, str]:
        return True, "OK"

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        self.calls.append(req.text)
        wav = _make_sine_wav(duration_sec=0.3, sample_rate=24000)
        words = req.text.split()
        step = max(1, 300 // max(1, len(words)))
        timings = [
            WordTiming(word=w, start_ms=i * step, end_ms=(i + 1) * step)
            for i, w in enumerate(words)
        ]
        return SynthesisResult(audio_bytes=wav, audio_format="wav", sample_rate=24000, word_timings=timings)


def test_tts_engine_caches_by_sha256_and_only_resynthesizes_edited_segment(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    cache = CacheManager(project_dir / "cache")
    engine = TTSEngine(cache=cache, ffmpeg_path=None)
    provider = _CountingStubProvider()

    project = Project(name="Cache Test")
    project.segments = [
        Segment(id="s1", order=0, text="Đoạn một bắt đầu.", pause_before_ms=100, pause_after_ms=400),
        Segment(id="s2", order=1, text="Đoạn hai tiếp nối.", pause_before_ms=0, pause_after_ms=500),
        Segment(id="s3", order=2, text="Đoạn ba kết thúc.", pause_before_ms=0, pause_after_ms=200),
    ]

    first = engine.synthesize_project(project, project_dir, provider, apply_loudnorm=False)
    assert first.synthesized_count == 3
    assert first.cache_hits == 0
    assert len(provider.calls) == 3
    assert first.stitch.output_wav_path.is_file()
    assert first.stitch.timings_json_path.is_file()
    assert project.timeline.duration_ms == first.stitch.total_duration_ms

    # Exact replay -> 100% cache hit, zero API/provider calls.
    second = engine.synthesize_project(project, project_dir, provider, apply_loudnorm=False)
    assert second.synthesized_count == 0
    assert second.cache_hits == 3
    assert len(provider.calls) == 3

    # Edit only segment 2 -> only segment 2 re-synthesizes!
    project.segments[1].text = "Đoạn hai đã sửa câu chữ."
    third = engine.synthesize_project(project, project_dir, provider, apply_loudnorm=False)
    assert third.synthesized_count == 1
    assert third.cache_hits == 2
    assert provider.calls[-1] == "Đoạn hai đã sửa câu chữ."

    timings_data = json.loads(third.stitch.timings_json_path.read_text(encoding="utf-8"))
    assert len(timings_data["segments"]) == 3
    assert timings_data["segments"][0]["start_ms"] == 100
    assert timings_data["segments"][1]["start_ms"] > timings_data["segments"][0]["end_ms"]
    assert len(timings_data["words"]) >= 12


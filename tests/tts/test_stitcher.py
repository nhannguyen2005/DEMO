"""Tests for multi-sample-rate audio stitching, exact pause silence, and loudness normalization."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from src.core.config import resolve_ffmpeg_paths
from src.core.models import Segment, WordTiming
from src.tts.stitcher import (
    normalize_audio_to_wav,
    pcm16_bytes_to_wav_bytes,
    stitch_segments,
)


def _write_tone_wav(path: Path, *, duration_sec: float, sr: int, channels: int = 1) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * np.pi * 330.0 * t)
    data = np.column_stack([tone, tone]) if channels == 2 else tone
    sf.write(str(path), data, sr, subtype="PCM_16", format="WAV")


def test_stitcher_unifies_mixed_sample_rates_and_inserts_exact_pauses(tmp_path: Path) -> None:
    w1 = tmp_path / "seg1_16k.wav"
    w2 = tmp_path / "seg2_24k_stereo.wav"
    _write_tone_wav(w1, duration_sec=0.40, sr=16000, channels=1)
    _write_tone_wav(w2, duration_sec=0.50, sr=24000, channels=2)

    segs = [
        Segment(id="a", order=0, text="Một", pause_before_ms=200, pause_after_ms=600),
        Segment(id="b", order=1, text="Hai", pause_before_ms=100, pause_after_ms=300),
    ]
    out_wav = tmp_path / "work" / "narration.wav"
    res = stitch_segments(
        segs,
        {"a": w1, "b": w2},
        {"a": [WordTiming(word="Một", start_ms=0, end_ms=380)], "b": [WordTiming(word="Hai", start_ms=10, end_ms=480)]},
        out_wav,
        sample_rate=48000,
        ffmpeg_path=None,
        apply_loudnorm=True,
    )

    # Expected total: 200 + 400 + 600 + 100 + 500 + 300 = 2100 ms
    assert abs(res.total_duration_ms - 2100) <= 15
    info = sf.info(str(out_wav))
    assert info.samplerate == 48000
    assert info.channels == 1

    # Segment 'a' starts at 200ms; segment 'b' starts at 200 + 400 + 600 + 100 = 1300ms.
    assert abs(res.segment_timings[0].start_ms - 200) <= 10
    assert abs(res.segment_timings[1].start_ms - 1300) <= 15
    assert abs(res.word_timings[1].start_ms - 1310) <= 15


def test_pcm16_wrapper_and_optional_ffmpeg_loudnorm(tmp_path: Path) -> None:
    samples = (np.sin(np.linspace(0, 40, 4800)) * 8000).astype(np.int16)
    wav_bytes = pcm16_bytes_to_wav_bytes(samples.tobytes(), sample_rate=24000)
    buf = io.BytesIO(wav_bytes)
    data, sr = sf.read(buf)
    assert sr == 24000
    assert len(data) == 4800

    ff, _ = resolve_ffmpeg_paths()
    out_wav = tmp_path / "norm_seg.wav"
    dur = normalize_audio_to_wav(
        samples.tobytes(),
        "pcm_s16le_24k",
        out_wav,
        target_sample_rate=48000,
        ffmpeg_path=ff,
    )
    assert abs(dur - 200) <= 20
    assert sf.info(str(out_wav)).samplerate == 48000


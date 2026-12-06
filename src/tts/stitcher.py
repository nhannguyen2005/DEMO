"""Audio resampling, segment stitching with exact pacing silences, and -14 LUFS mastering."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.core.config import atomic_write_text
from src.core.models import Segment, WordTiming
from src.tts.base import AudioFormat, TTSError

logger = logging.getLogger("audio_story_studio.tts.stitcher")


@dataclass(frozen=True)
class SegmentTiming:
    """Absolute timeline placement of a narrated segment inside narration.wav."""

    segment_id: str
    order: int
    text: str
    start_ms: int
    end_ms: int
    pause_before_ms: int
    pause_after_ms: int


@dataclass
class StitchResult:
    """Output paths and exact timing map generated after stitching all chapter segments."""

    output_wav_path: Path
    timings_json_path: Path
    total_duration_ms: int
    sample_rate: int
    normalized_with_ffmpeg: bool
    segment_timings: list[SegmentTiming] = field(default_factory=list)
    word_timings: list[WordTiming] = field(default_factory=list)


def _resample_linear_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(len(samples) * (dst_sr / src_sr))))
    src_positions = np.linspace(0.0, len(samples) - 1, num=dst_len, dtype=np.float64)
    resampled = np.interp(src_positions, np.arange(len(samples), dtype=np.float64), samples)
    return resampled.astype(np.float32)


def _to_mono_float32(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    return arr


def pcm16_bytes_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM bytes into a standard WAV container."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def measure_wav_duration_ms(wav_path: Path) -> int:
    """Read exact WAV duration in milliseconds via soundfile metadata."""
    info = sf.info(str(wav_path))
    if info.samplerate <= 0:
        return 0
    return int(round((info.frames / info.samplerate) * 1000.0))


def normalize_audio_to_wav(
    audio_bytes: bytes,
    audio_format: AudioFormat,
    output_wav_path: Path,
    *,
    target_sample_rate: int = 48000,
    ffmpeg_path: str | None = None,
) -> int:
    """Decode any TTS audio payload to canonical mono 16-bit PCM WAV at target_sample_rate.

    Returns exact audio duration in milliseconds.
    """
    if not audio_bytes:
        raise TTSError("TTS provider trả về dữ liệu âm thanh rỗng (0 bytes).")

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = output_wav_path.with_name(f"{output_wav_path.name}.tmp.wav")

    if audio_format == "pcm_s16le_24k":
        audio_bytes = pcm16_bytes_to_wav_bytes(audio_bytes, sample_rate=24000, channels=1)
        audio_format = "wav"

    # Fast pure-Python path when payload is already WAV and FFmpeg isn't needed or isn't provided.
    if audio_format == "wav":
        try:
            data, src_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            mono = _to_mono_float32(data)
            if src_sr != target_sample_rate:
                if ffmpeg_path:
                    _transcode_via_ffmpeg(
                        audio_bytes, ".wav", tmp_wav, target_sample_rate, ffmpeg_path
                    )
                    tmp_wav.replace(output_wav_path)
                    return measure_wav_duration_ms(output_wav_path)
                mono = _resample_linear_mono(mono, src_sr, target_sample_rate)
            sf.write(str(tmp_wav), mono, target_sample_rate, subtype="PCM_16", format="WAV")
            tmp_wav.replace(output_wav_path)
            return measure_wav_duration_ms(output_wav_path)
        except Exception:
            if not ffmpeg_path:
                raise

    if not ffmpeg_path:
        raise TTSError(
            f"Cần FFmpeg để giải mã định dạng '{audio_format}' sang WAV {target_sample_rate}Hz."
        )

    suffix = f".{audio_format}"
    _transcode_via_ffmpeg(audio_bytes, suffix, tmp_wav, target_sample_rate, ffmpeg_path)
    tmp_wav.replace(output_wav_path)
    return measure_wav_duration_ms(output_wav_path)


def _transcode_via_ffmpeg(
    audio_bytes: bytes,
    suffix: str,
    output_wav: Path,
    sample_rate: int,
    ffmpeg_path: str,
) -> None:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as src_file:
        src_file.write(audio_bytes)
        src_path = Path(src_file.name)
    try:
        cmd = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0 or not output_wav.is_file():
            raise TTSError(f"FFmpeg giải mã audio thất bại: {proc.stderr.strip()}")
    finally:
        src_path.unlink(missing_ok=True)


def normalize_loudness_wav(
    input_wav: Path,
    output_wav: Path,
    *,
    target_lufs: float = -14.0,
    sample_rate: int = 48000,
    ffmpeg_path: str | None = None,
) -> bool:
    """Normalize narration loudness to EBU R128 target LUFS via FFmpeg loudnorm (or NumPy fallback).

    Returns True if FFmpeg loudnorm succeeded, False if NumPy RMS fallback was used.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_wav.with_name(f"{output_wav.name}.norm.wav")

    if ffmpeg_path:
        cmd = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_wav),
            "-af",
            f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp_out),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 44:
                tmp_out.replace(output_wav)
                return True
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("FFmpeg loudnorm failed (%s); falling back to NumPy RMS normalization.", exc)
        finally:
            tmp_out.unlink(missing_ok=True)

    # Pure-NumPy fallback: scale RMS toward target dBFS and soft-clamp peak at -1.5 dBFS.
    data, sr = sf.read(str(input_wav), dtype="float32", always_2d=False)
    mono = _to_mono_float32(data)
    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
    if rms > 1e-6:
        target_rms = float(10.0 ** (target_lufs / 20.0))
        gain = min(target_rms / rms, 10.0)
        mono = mono * gain
        peak_limit = float(10.0 ** (-1.5 / 20.0))
        peak = float(np.max(np.abs(mono)))
        if peak > peak_limit:
            mono = mono * (peak_limit / peak)
    sf.write(str(tmp_out), mono, sr, subtype="PCM_16", format="WAV")
    tmp_out.replace(output_wav)
    return False


def stitch_segments(
    segments: list[Segment],
    segment_wav_paths: dict[str, Path],
    segment_word_timings: dict[str, list[WordTiming]],
    output_wav_path: Path,
    *,
    sample_rate: int = 48000,
    target_lufs: float = -14.0,
    ffmpeg_path: str | None = None,
    apply_loudnorm: bool = True,
) -> StitchResult:
    """Concatenate segment WAVs with exact pacing silences and emit absolute timing metadata."""
    if not segments:
        raise TTSError("Không có đoạn thoại nào để ghép audio.")

    ordered = sorted(segments, key=lambda s: s.order)
    chunks: list[np.ndarray] = []
    segment_timings: list[SegmentTiming] = []
    all_words: list[WordTiming] = []
    cursor_samples = 0

    for seg in ordered:
        wav_path = segment_wav_paths.get(seg.id)
        if wav_path is None or not wav_path.is_file():
            raise TTSError(f"Thiếu file audio WAV cho đoạn #{seg.order + 1} ({seg.id}).")

        if seg.pause_before_ms > 0:
            before_n = int(round(seg.pause_before_ms * sample_rate / 1000.0))
            chunks.append(np.zeros(before_n, dtype=np.float32))
            cursor_samples += before_n

        start_ms = int(round(cursor_samples * 1000.0 / sample_rate))

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        mono = _to_mono_float32(data)
        if sr != sample_rate:
            mono = _resample_linear_mono(mono, sr, sample_rate)
        chunks.append(mono)
        cursor_samples += len(mono)

        end_ms = int(round(cursor_samples * 1000.0 / sample_rate))

        segment_timings.append(
            SegmentTiming(
                segment_id=seg.id,
                order=seg.order,
                text=seg.text,
                start_ms=start_ms,
                end_ms=end_ms,
                pause_before_ms=seg.pause_before_ms,
                pause_after_ms=seg.pause_after_ms,
            )
        )

        for wt in segment_word_timings.get(seg.id, []):
            shifted_start = start_ms + wt.start_ms
            shifted_end = max(shifted_start, start_ms + wt.end_ms)
            all_words.append(
                WordTiming(word=wt.word, start_ms=shifted_start, end_ms=shifted_end)
            )

        if seg.pause_after_ms > 0:
            after_n = int(round(seg.pause_after_ms * sample_rate / 1000.0))
            chunks.append(np.zeros(after_n, dtype=np.float32))
            cursor_samples += after_n

    combined = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    raw_wav = output_wav_path.with_name(f"{output_wav_path.stem}_raw.wav")
    sf.write(str(raw_wav), combined, sample_rate, subtype="PCM_16", format="WAV")

    used_ffmpeg_norm = False
    if apply_loudnorm:
        used_ffmpeg_norm = normalize_loudness_wav(
            raw_wav,
            output_wav_path,
            target_lufs=target_lufs,
            sample_rate=sample_rate,
            ffmpeg_path=ffmpeg_path,
        )
        raw_wav.unlink(missing_ok=True)
    else:
        raw_wav.replace(output_wav_path)

    total_duration_ms = measure_wav_duration_ms(output_wav_path)
    timings_path = output_wav_path.with_name("narration_timings.json")
    timings_payload: dict[str, Any] = {
        "total_duration_ms": total_duration_ms,
        "sample_rate": sample_rate,
        "segments": [
            {
                "segment_id": st.segment_id,
                "order": st.order,
                "text": st.text,
                "start_ms": st.start_ms,
                "end_ms": st.end_ms,
                "pause_before_ms": st.pause_before_ms,
                "pause_after_ms": st.pause_after_ms,
            }
            for st in segment_timings
        ],
        "words": [wt.model_dump() for wt in all_words],
    }
    atomic_write_text(
        timings_path, json.dumps(timings_payload, ensure_ascii=False, indent=2) + "\n"
    )

    return StitchResult(
        output_wav_path=output_wav_path,
        timings_json_path=timings_path,
        total_duration_ms=total_duration_ms,
        sample_rate=sample_rate,
        normalized_with_ffmpeg=used_ffmpeg_norm,
        segment_timings=segment_timings,
        word_timings=all_words,
    )


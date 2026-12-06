"""Local Zero-Shot voice cloning provider (.wav/.mp3 reference) via isolated workers/tts_clone."""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from src.core.gpu_lock import GpuLock
from src.tts.base import AudioFormat, SynthesisRequest, SynthesisResult, TTSError, VoiceInfo
from src.tts.stitcher import measure_wav_duration_ms, normalize_audio_to_wav
from src.tts.worker_client import WorkerManager

logger = logging.getLogger("audio_story_studio.tts.local_zeroshot")

ZEROSHOT_BACKENDS: tuple[VoiceInfo, ...] = (
    VoiceInfo(
        id="f5_tts_vn",
        name="F5-TTS Vietnamese (Khuyên dùng · Tự nhiên, giữ âm sắc tốt)",
        language="vi-VN",
    ),
    VoiceInfo(
        id="vieneu_tts",
        name="VieNeu-TTS (Chuyên tiếng Việt)",
        language="vi-VN",
    ),
    VoiceInfo(
        id="xtts_v2",
        name="Coqui XTTS-v2 (Đa ngôn ngữ)",
        language="multilingual",
    ),
)

_SUPPORTED_REF_EXTS: dict[str, AudioFormat] = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".flac": "flac",
    ".ogg": "ogg",
}


def trim_silence_and_clamp(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = 0.01,
    pad_ms: int = 100,
    max_duration_sec: float = 30.0,
) -> np.ndarray:
    """Trim leading/trailing silence and clamp reference audio to max_duration_sec."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    if len(arr) == 0:
        return arr

    non_silent = np.flatnonzero(np.abs(arr) >= threshold)
    if len(non_silent) > 0:
        pad = int(round(pad_ms * sample_rate / 1000.0))
        start = max(0, int(non_silent[0]) - pad)
        end = min(len(arr), int(non_silent[-1]) + 1 + pad)
        arr = arr[start:end]

    max_samples = int(round(max_duration_sec * sample_rate))
    if len(arr) > max_samples:
        arr = arr[:max_samples]
    return arr


def prepare_reference_audio(
    source_path: Path,
    cache_dir: Path,
    *,
    ffmpeg_path: str | None = None,
    min_duration_sec: float = 3.0,
    max_duration_sec: float = 30.0,
) -> tuple[Path, int]:
    """Validate, convert to 24kHz mono WAV, silence-trim, and cache a reference voice sample."""
    if not source_path.is_file():
        raise TTSError(f"Không tìm thấy file giọng mẫu tham chiếu: {source_path}")

    fmt = _SUPPORTED_REF_EXTS.get(source_path.suffix.lower())
    if fmt is None:
        raise TTSError(
            f"Định dạng file giọng mẫu '{source_path.suffix}' chưa hỗ trợ (dùng .wav, .mp3, .flac, .ogg)."
        )

    stat = source_path.stat()
    key = hashlib.sha256(
        f"{source_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    ).hexdigest()[:16]
    ref_dir = cache_dir / "ref_audio"
    ref_dir.mkdir(parents=True, exist_ok=True)
    cached_wav = ref_dir / f"ref_{key}.wav"

    if cached_wav.is_file() and cached_wav.stat().st_size > 44:
        return cached_wav, measure_wav_duration_ms(cached_wav)

    raw_wav = ref_dir / f"raw_{key}.wav"
    try:
        normalize_audio_to_wav(
            source_path.read_bytes(),
            fmt,
            raw_wav,
            target_sample_rate=24000,
            ffmpeg_path=ffmpeg_path,
        )
        data, sr = sf.read(str(raw_wav), dtype="float32", always_2d=False)
        cleaned = trim_silence_and_clamp(data, sr, max_duration_sec=max_duration_sec)
        duration_sec = len(cleaned) / max(1, sr)
        if duration_sec < min_duration_sec:
            raise TTSError(
                f"File giọng mẫu quá ngắn sau khi lọc khoảng lặng ({duration_sec:.1f}s). "
                f"Cần tối thiểu {min_duration_sec:.0f}s (khuyên dùng 5–30s giọng nói rõ, ít tạp âm)."
            )
        tmp_out = cached_wav.with_name(f"{cached_wav.name}.tmp.wav")
        sf.write(str(tmp_out), cleaned, sr, subtype="PCM_16", format="WAV")
        tmp_out.replace(cached_wav)
    finally:
        raw_wav.unlink(missing_ok=True)

    return cached_wav, measure_wav_duration_ms(cached_wav)


class LocalZeroShotTTSProvider:
    """Zero-Shot local voice cloning adapter bridged to isolated workers/tts_clone/."""

    id = "local_zeroshot"
    display_name = "Clone cục bộ Zero-Shot (.wav/.mp3 · RTX 4050)"
    requires_api_key = False
    supports_word_timings = False
    requires_gpu = True

    def __init__(
        self,
        worker_manager: WorkerManager,
        gpu_lock: GpuLock,
        *,
        cache_dir: Path,
        ffmpeg_path: str | None = None,
    ) -> None:
        self._workers = worker_manager
        self._gpu_lock = gpu_lock
        self._cache_dir = cache_dir
        self._ffmpeg_path = ffmpeg_path

    def list_voices(self) -> list[VoiceInfo]:
        return list(ZEROSHOT_BACKENDS)

    def check_credentials(self) -> tuple[bool, str]:
        status = self._workers.inspect_status("tts_clone", run_ping=True)
        return status.ping_ok, status.details

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        ref_raw = str(req.extra.get("reference_audio_path", "")).strip()
        if not ref_raw:
            raise TTSError(
                "Chưa chọn file giọng mẫu (.wav/.mp3 dài 5–30s) cho chế độ Zero-Shot Clone."
            )

        backend = str(req.extra.get("zeroshot_backend") or req.voice_id or "f5_tts_vn").strip()
        if backend not in {"f5_tts_vn", "vieneu_tts", "xtts_v2"}:
            backend = "f5_tts_vn"

        prepared_ref, _ = prepare_reference_audio(
            Path(ref_raw),
            self._cache_dir,
            ffmpeg_path=self._ffmpeg_path,
        )
        speed = max(0.5, min(2.0, 1.0 + (req.rate_percent / 100.0)))

        with tempfile.TemporaryDirectory(prefix="ast_zs_") as tmp_dir:
            out_wav = Path(tmp_dir) / "zeroshot_out.wav"
            with self._gpu_lock.lease("local_zeroshot"):
                result = self._workers.request(
                    "tts_clone",
                    "synthesize",
                    {
                        "text": req.text,
                        "reference_wav": str(prepared_ref),
                        "reference_text": str(req.extra.get("reference_text", "")),
                        "backend": backend,
                        "output_wav": str(out_wav),
                        "speed": round(speed, 2),
                        "language": "vi",
                    },
                    timeout_sec=240.0,
                )
            resolved_out = Path(str(result.get("output_wav") or out_wav))
            if not resolved_out.is_file():
                raise TTSError("Worker Zero-Shot không tạo ra file output_wav.")
            audio_bytes = resolved_out.read_bytes()
            sr = int(result.get("sample_rate") or 24000)
            dur_ms = int(result.get("duration_ms") or 0)
            logger.info(
                "Zero-Shot (%s) synthesized segment (%dms audio in %sms, peak_vram=%s MiB, device=%s)",
                backend,
                dur_ms,
                result.get("inference_ms", "?"),
                result.get("peak_vram_mib", "?"),
                result.get("device", "?"),
            )

        return SynthesisResult(
            audio_bytes=audio_bytes,
            audio_format="wav",
            sample_rate=sr,
            duration_ms=dur_ms,
        )


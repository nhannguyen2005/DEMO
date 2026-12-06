"""Local RVC (.pth + .index) voice conversion over EdgeTTS preserving Vietnamese WordBoundary timings."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from src.core.gpu_lock import GpuLock
from src.tts.base import SynthesisRequest, SynthesisResult, TTSError, TTSProvider, VoiceInfo
from src.tts.providers.edge_tts_provider import EDGE_DEFAULT_VOICES, EdgeTTSProvider
from src.tts.stitcher import normalize_audio_to_wav
from src.tts.worker_client import WorkerManager

logger = logging.getLogger("audio_story_studio.tts.local_rvc")


class LocalRVCTTSProvider:
    """Two-stage Vietnam MMO voice clone: EdgeTTS (exact tones + timings) -> RVC (.pth/.index) GPU."""

    id = "local_rvc"
    display_name = "Clone cục bộ RVC (.pth/.index + EdgeTTS · RTX 4050)"
    requires_api_key = False
    supports_word_timings = True
    requires_gpu = True

    def __init__(
        self,
        worker_manager: WorkerManager,
        gpu_lock: GpuLock,
        *,
        base_provider: TTSProvider | None = None,
        ffmpeg_path: str | None = None,
    ) -> None:
        self._workers = worker_manager
        self._gpu_lock = gpu_lock
        self._base_provider: TTSProvider = base_provider or EdgeTTSProvider()
        self._ffmpeg_path = ffmpeg_path

    def list_voices(self) -> list[VoiceInfo]:
        return list(EDGE_DEFAULT_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        status = self._workers.inspect_status("rvc", run_ping=True)
        return status.ping_ok, status.details

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        model_raw = str(req.extra.get("rvc_model_path", "")).strip()
        index_raw = str(req.extra.get("rvc_index_path", "")).strip()
        if not model_raw:
            raise TTSError("Chưa chọn file model RVC (.pth) trên máy.")
        model_path = Path(model_raw)
        if not model_path.is_file():
            raise TTSError(f"Không tìm thấy file model RVC (.pth): {model_path}")
        if index_raw and not Path(index_raw).is_file():
            raise TTSError(f"Không tìm thấy file RVC .index: {index_raw}")

        # Stage 1 (CPU/Network, outside GPU lock): synthesize accurate Vietnamese speech + WordBoundary.
        base_result = self._base_provider.synthesize_segment(req)

        with tempfile.TemporaryDirectory(prefix="ast_rvc_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            base_wav = tmp_root / "base_edge.wav"
            converted_wav = tmp_root / "rvc_out.wav"

            normalize_audio_to_wav(
                base_result.audio_bytes,
                base_result.audio_format,
                base_wav,
                target_sample_rate=48000,
                ffmpeg_path=self._ffmpeg_path,
            )

            # Stage 2 (GPU exclusive lease): convert voice timbre via isolated workers/rvc/.
            with self._gpu_lock.lease("local_rvc"):
                result = self._workers.request(
                    "rvc",
                    "convert",
                    {
                        "input_wav": str(base_wav),
                        "model_path": str(model_path),
                        "index_path": index_raw,
                        "output_wav": str(converted_wav),
                        "f0_up_key": int(req.extra.get("rvc_pitch_shift", 0)),
                        "f0_method": str(req.extra.get("f0_method", "rmvpe") or "rmvpe"),
                        "index_rate": float(req.extra.get("rvc_index_rate", 0.5)),
                        "protect": float(req.extra.get("rvc_protect", 0.33)),
                    },
                    timeout_sec=240.0,
                )

            resolved_out = Path(str(result.get("output_wav") or converted_wav))
            if not resolved_out.is_file():
                raise TTSError("Worker RVC không tạo ra file output_wav.")
            audio_bytes = resolved_out.read_bytes()
            sr = int(result.get("sample_rate") or 48000)
            dur_ms = int(result.get("duration_ms") or 0)
            logger.info(
                "RVC converted segment (%dms audio in %sms, peak_vram=%s MiB, device=%s)",
                dur_ms,
                result.get("inference_ms", "?"),
                result.get("peak_vram_mib", "?"),
                result.get("device", "?"),
            )

        # Preserve exact EdgeTTS WordBoundary timings (RVC is strictly frame-aligned 1:1 in time).
        return SynthesisResult(
            audio_bytes=audio_bytes,
            audio_format="wav",
            sample_rate=sr,
            duration_ms=dur_ms,
            word_timings=list(base_result.word_timings),
        )


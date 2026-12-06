"""Local pre-rendered audio import adapter (.wav/.mp3/.flac/.ogg)."""

from __future__ import annotations

from pathlib import Path

from src.tts.base import AudioFormat, SynthesisRequest, SynthesisResult, TTSError, VoiceInfo

_EXT_MAP: dict[str, AudioFormat] = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".flac": "flac",
}


class LocalAudioImportProvider:
    """Allows importing an externally synthesized or recorded narration audio file directly."""

    id = "local_import"
    display_name = "Import file Audio giọng đọc có sẵn (.wav/.mp3)"
    requires_api_key = False
    supports_word_timings = False
    requires_gpu = False

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id="local_import", name="File audio trên máy", language="vi-VN")]

    def check_credentials(self) -> tuple[bool, str]:
        return True, "Chọn file .wav / .mp3 / .flac / .ogg có sẵn trên máy."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        raw_path = str(req.extra.get("imported_audio_path", "")).strip()
        if not raw_path:
            raise TTSError("Chưa chọn file audio giọng đọc trên máy.")
        path = Path(raw_path)
        if not path.is_file():
            raise TTSError(f"Không tìm thấy file audio: {path}")
        fmt = _EXT_MAP.get(path.suffix.lower())
        if fmt is None:
            raise TTSError(
                f"Định dạng audio '{path.suffix}' chưa được hỗ trợ (dùng .wav, .mp3, .flac, .ogg)."
            )
        return SynthesisResult(audio_bytes=path.read_bytes(), audio_format=fmt)


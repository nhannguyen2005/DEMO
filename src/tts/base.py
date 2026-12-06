"""Unified TTSProvider protocol, request/result dataclasses, and provider errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from src.core.models import WordTiming

AudioFormat = Literal["wav", "mp3", "ogg", "flac", "pcm_s16le_24k"]


class TTSError(RuntimeError):
    """Base error raised by any TTS provider."""


class TTSAuthError(TTSError):
    """Raised when a provider API key or credential is missing or rejected (401/403)."""


class TTSRateLimitError(TTSError):
    """Raised when a TTS API returns 429 / quota exhausted."""


class TTSCancelledError(TTSError):
    """Raised when the user cancels an active synthesis batch."""


@dataclass(frozen=True)
class VoiceInfo:
    """Metadata describing a selectable TTS voice."""

    id: str
    name: str
    language: str = "vi-VN"
    gender: str = ""
    description: str = ""


@dataclass(frozen=True)
class SynthesisRequest:
    """Normalized request sent to any TTSProvider for a single script segment."""

    text: str
    voice_id: str
    rate_percent: int = 0
    pitch_semitones: float = 0.0
    sample_rate: int = 48000
    model_id: str = ""
    style_instruction: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesisResult:
    """Raw synthesized audio payload and optional word-level timings."""

    audio_bytes: bytes
    audio_format: AudioFormat
    sample_rate: int = 0
    duration_ms: int = 0
    word_timings: list[WordTiming] = field(default_factory=list)


class TTSProvider(Protocol):
    """Unified adapter contract implemented by EdgeTTS, Cloud APIs, and local workers."""

    id: str
    display_name: str
    requires_api_key: bool
    supports_word_timings: bool
    requires_gpu: bool

    def list_voices(self) -> list[VoiceInfo]: ...

    def check_credentials(self) -> tuple[bool, str]: ...

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult: ...


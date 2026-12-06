"""Central registry discovering and instantiating all built-in, Cloud API, and local TTS providers."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.models import TTSProviderId
from src.core.secrets import SecretStore
from src.tts.base import SynthesisRequest, SynthesisResult, TTSError, TTSProvider, VoiceInfo
from src.tts.providers.edge_tts_provider import EdgeTTSProvider
from src.tts.providers.elevenlabs_tts import ElevenLabsTTSProvider
from src.tts.providers.fish_audio_tts import FishAudioTTSProvider
from src.tts.providers.fpt_tts import FPTAiTTSProvider
from src.tts.providers.gemini_tts import GeminiTTSProvider, GoogleCloudTTSProvider
from src.tts.providers.local_import import LocalAudioImportProvider
from src.tts.providers.minimax_tts import MiniMaxTTSProvider
from src.tts.providers.openai_tts import OpenAITTSProvider
from src.tts.providers.vbee_tts import VbeeTTSProvider
from src.tts.providers.viettel_tts import ViettelAiTTSProvider


class _PendingLocalCloneProvider:
    """Placeholder until Pass 3 wires isolated workers/tts_clone and workers/rvc."""

    requires_api_key = False
    supports_word_timings = False
    requires_gpu = True

    def __init__(self, provider_id: str, display_name: str, supports_words: bool = False) -> None:
        self.id = provider_id
        self.display_name = display_name
        self.supports_word_timings = supports_words

    def list_voices(self) -> list[VoiceInfo]:
        return [VoiceInfo(id=self.id, name="Dùng file giọng clone trên máy (Pass 3)", language="vi-VN")]

    def check_credentials(self) -> tuple[bool, str]:
        return False, "Worker clone giọng cục bộ (RTX 4050) sẽ được kích hoạt ở Pass 3."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        raise TTSError(
            f"Nguồn '{self.display_name}' thuộc Pass 3 (Local Voice Clone Workers). "
            "Hãy chuyển sang EdgeTTS / Cloud API hoặc triển khai tiếp Pass 3."
        )


@dataclass(frozen=True)
class ProviderDescriptor:
    """UI display metadata for a registered TTS provider."""

    id: TTSProviderId
    display_name: str
    group: str
    requires_api_key: bool
    requires_gpu: bool


PROVIDER_CATALOG: tuple[ProviderDescriptor, ...] = (
    ProviderDescriptor("edge_tts", "EdgeTTS (Miễn phí · Word Timings)", "Miễn phí", False, False),
    ProviderDescriptor("gemini_tts", "Gemini TTS (API Key Pool)", "Cloud AI API", True, False),
    ProviderDescriptor("google_cloud_tts", "Google Cloud TTS (Neural2 / WaveNet)", "Cloud AI API", True, False),
    ProviderDescriptor("elevenlabs", "ElevenLabs (Multilingual v2 · Timestamps)", "Cloud AI API", True, False),
    ProviderDescriptor("openai_tts", "OpenAI TTS (gpt-4o-mini-tts / Custom URL)", "Cloud AI API", True, False),
    ProviderDescriptor("vbee", "Vbee TTS (Giọng truyện Việt Nam)", "Cloud VN API", True, False),
    ProviderDescriptor("fpt_ai", "FPT.AI TTS (3 miền · Async)", "Cloud VN API", True, False),
    ProviderDescriptor("viettel_ai", "Viettel AI TTS (Bắc/Trung/Nam)", "Cloud VN API", True, False),
    ProviderDescriptor("fish_audio", "Fish Audio (API · Reference ID)", "Cloud Clone API", True, False),
    ProviderDescriptor("minimax", "MiniMax Audio (Speech-02 HD)", "Cloud Clone API", True, False),
    ProviderDescriptor("local_zeroshot", "Clone cục bộ Zero-Shot (.wav/.mp3) [Pass 3]", "Local Clone GPU", False, True),
    ProviderDescriptor("local_rvc", "Clone cục bộ RVC (.pth/.index + EdgeTTS) [Pass 3]", "Local Clone GPU", False, True),
    ProviderDescriptor("local_import", "Import file Audio có sẵn (.wav/.mp3)", "Local Utility", False, False),
)


class TTSRegistry:
    """Factory creating configured TTSProvider instances bound to a SecretStore."""

    def __init__(self, secret_store: SecretStore) -> None:
        self._secrets = secret_store

    def list_descriptors(self) -> list[ProviderDescriptor]:
        return list(PROVIDER_CATALOG)

    def create(self, provider_id: TTSProviderId) -> TTSProvider:
        if provider_id == "edge_tts":
            return EdgeTTSProvider()
        if provider_id == "gemini_tts":
            return GeminiTTSProvider(self._secrets)
        if provider_id == "google_cloud_tts":
            return GoogleCloudTTSProvider(self._secrets)
        if provider_id == "elevenlabs":
            return ElevenLabsTTSProvider(self._secrets)
        if provider_id == "openai_tts":
            return OpenAITTSProvider(self._secrets)
        if provider_id == "vbee":
            return VbeeTTSProvider(self._secrets)
        if provider_id == "fpt_ai":
            return FPTAiTTSProvider(self._secrets)
        if provider_id == "viettel_ai":
            return ViettelAiTTSProvider(self._secrets)
        if provider_id == "fish_audio":
            return FishAudioTTSProvider(self._secrets)
        if provider_id == "minimax":
            return MiniMaxTTSProvider(self._secrets)
        if provider_id == "local_import":
            return LocalAudioImportProvider()
        if provider_id == "local_zeroshot":
            return _PendingLocalCloneProvider(
                "local_zeroshot", "Clone cục bộ Zero-Shot (.wav/.mp3)"
            )
        if provider_id == "local_rvc":
            return _PendingLocalCloneProvider(
                "local_rvc", "Clone cục bộ RVC (.pth/.index + EdgeTTS)", supports_words=True
            )
        raise TTSError(f"Không nhận diện được TTS provider: {provider_id}")

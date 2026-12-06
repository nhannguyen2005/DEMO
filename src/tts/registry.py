"""Central registry discovering and instantiating all built-in, Cloud API, and local TTS providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.gpu_lock import GpuLock
from src.core.models import TTSProviderId
from src.core.secrets import SecretStore
from src.tts.base import TTSError, TTSProvider
from src.tts.providers.edge_tts_provider import EdgeTTSProvider
from src.tts.providers.elevenlabs_tts import ElevenLabsTTSProvider
from src.tts.providers.fish_audio_tts import FishAudioTTSProvider
from src.tts.providers.fpt_tts import FPTAiTTSProvider
from src.tts.providers.gemini_tts import GeminiTTSProvider, GoogleCloudTTSProvider
from src.tts.providers.local_import import LocalAudioImportProvider
from src.tts.providers.local_rvc import LocalRVCTTSProvider
from src.tts.providers.local_zeroshot import LocalZeroShotTTSProvider
from src.tts.providers.minimax_tts import MiniMaxTTSProvider
from src.tts.providers.openai_tts import OpenAITTSProvider
from src.tts.providers.vbee_tts import VbeeTTSProvider
from src.tts.providers.viettel_tts import ViettelAiTTSProvider
from src.tts.worker_client import WorkerManager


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
    ProviderDescriptor("local_zeroshot", "Clone cục bộ Zero-Shot (.wav/.mp3 · GPU)", "Local Clone GPU", False, True),
    ProviderDescriptor("local_rvc", "Clone cục bộ RVC (.pth/.index + EdgeTTS · GPU)", "Local Clone GPU", False, True),
    ProviderDescriptor("local_import", "Import file Audio có sẵn (.wav/.mp3)", "Local Utility", False, False),
)


class TTSRegistry:
    """Factory creating configured TTSProvider instances bound to SecretStore & local workers."""

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        worker_manager: WorkerManager | None = None,
        gpu_lock: GpuLock | None = None,
        cache_dir: Path | None = None,
        ffmpeg_path: str | None = None,
    ) -> None:
        self._secrets = secret_store
        self._workers = worker_manager
        self._gpu_lock = gpu_lock or GpuLock()
        self._cache_dir = cache_dir or (Path.cwd() / "cache")
        self._ffmpeg_path = ffmpeg_path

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
            workers = self._workers or WorkerManager(Path.cwd())
            return LocalZeroShotTTSProvider(
                worker_manager=workers,
                gpu_lock=self._gpu_lock,
                cache_dir=self._cache_dir,
                ffmpeg_path=self._ffmpeg_path,
            )
        if provider_id == "local_rvc":
            workers = self._workers or WorkerManager(Path.cwd())
            return LocalRVCTTSProvider(
                worker_manager=workers,
                gpu_lock=self._gpu_lock,
                ffmpeg_path=self._ffmpeg_path,
            )
        raise TTSError(f"Không nhận diện được TTS provider: {provider_id}")

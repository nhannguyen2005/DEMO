"""Fish Audio API TTS adapter (supports reference voice IDs and cloned voices)."""

from __future__ import annotations

from typing import Any

import httpx

from src.core.secrets import SecretKey, SecretStore
from src.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSAuthError,
    TTSError,
    TTSRateLimitError,
    VoiceInfo,
)

FISH_DEFAULT_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(
        id="",
        name="Giọng mặc định (hoặc nhập Reference ID clone của bạn)",
        language="multilingual",
    ),
)


class FishAudioTTSProvider:
    """Fish Audio REST TTS adapter."""

    id = "fish_audio"
    display_name = "Fish Audio (API · Hỗ trợ Reference ID)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://api.fish.audio/v1/tts"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def list_voices(self) -> list[VoiceInfo]:
        return list(FISH_DEFAULT_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.FISH_AUDIO_API_KEY):
            return False, "Chưa nhập Fish Audio API Key."
        return True, "Đã cấu hình Fish Audio API Key."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.FISH_AUDIO_API_KEY)
        if not api_key:
            raise TTSAuthError("Thiếu Fish Audio API Key.")

        speed = max(0.5, min(2.0, 1.0 + (req.rate_percent / 100.0)))
        payload: dict[str, Any] = {
            "text": req.text,
            "format": "wav",
            "prosody": {"speed": round(speed, 2), "volume": 0},
        }
        if req.voice_id.strip():
            payload["reference_id"] = req.voice_id.strip()

        client = self._http or httpx.Client(timeout=60.0)
        close_after = self._http is None
        try:
            resp = client.post(
                self.ENDPOINT,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
        finally:
            if close_after:
                client.close()

        if resp.status_code in {401, 403}:
            raise TTSAuthError("Fish Audio từ chối API Key (401/403).")
        if resp.status_code == 429:
            raise TTSRateLimitError("Fish Audio vượt giới hạn 429.")
        if resp.status_code >= 400:
            raise TTSError(f"Fish Audio lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        return SynthesisResult(audio_bytes=resp.content, audio_format="wav", sample_rate=44100)


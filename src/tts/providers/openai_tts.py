"""OpenAI TTS adapter (gpt-4o-mini-tts / tts-1 / tts-1-hd + custom Base URL)."""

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

OPENAI_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="onyx", name="Onyx (Nam trầm kể chuyện)", language="multilingual", gender="Male"),
    VoiceInfo(id="nova", name="Nova (Nữ tự nhiên)", language="multilingual", gender="Female"),
    VoiceInfo(id="ash", name="Ash (Nam rõ nét)", language="multilingual", gender="Male"),
    VoiceInfo(id="coral", name="Coral (Nữ ấm áp)", language="multilingual", gender="Female"),
    VoiceInfo(id="sage", name="Sage (Điềm đạm)", language="multilingual"),
    VoiceInfo(id="alloy", name="Alloy (Trung tính)", language="multilingual"),
    VoiceInfo(id="echo", name="Echo (Nam nhẹ)", language="multilingual", gender="Male"),
    VoiceInfo(id="fable", name="Fable (Diễn cảm)", language="multilingual"),
    VoiceInfo(id="shimmer", name="Shimmer (Nữ dịu)", language="multilingual", gender="Female"),
)


class OpenAITTSProvider:
    """OpenAI Audio Speech API adapter with optional OpenAI-compatible Base URL."""

    id = "openai_tts"
    display_name = "OpenAI TTS (gpt-4o-mini-tts / Custom URL)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def _base_url(self) -> str:
        custom = self._secrets.get(SecretKey.OPENAI_BASE_URL).rstrip("/")
        return custom or self.DEFAULT_BASE_URL

    def list_voices(self) -> list[VoiceInfo]:
        return list(OPENAI_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.OPENAI_API_KEY):
            return False, "Chưa nhập OpenAI API Key."
        return True, f"Đã cấu hình OpenAI TTS ({self._base_url()})."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.OPENAI_API_KEY)
        if not api_key:
            raise TTSAuthError("Thiếu OpenAI API Key.")

        model = req.model_id.strip() or "gpt-4o-mini-tts"
        voice = req.voice_id.strip() or "onyx"
        speed = max(0.25, min(4.0, 1.0 + (req.rate_percent / 100.0)))

        payload: dict[str, Any] = {
            "model": model,
            "voice": voice,
            "input": req.text,
            "response_format": "wav",
            "speed": speed,
        }
        if model == "gpt-4o-mini-tts" and req.style_instruction.strip():
            payload["instructions"] = req.style_instruction.strip()

        url = f"{self._base_url()}/audio/speech"
        client = self._http or httpx.Client(timeout=60.0)
        close_after = self._http is None
        try:
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
        finally:
            if close_after:
                client.close()

        if resp.status_code in {401, 403}:
            raise TTSAuthError("OpenAI TTS từ chối API Key (401/403).")
        if resp.status_code == 429:
            raise TTSRateLimitError("OpenAI TTS vượt giới hạn 429.")
        if resp.status_code >= 400:
            raise TTSError(f"OpenAI TTS lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        return SynthesisResult(audio_bytes=resp.content, audio_format="wav", sample_rate=24000)


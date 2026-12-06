"""FPT.AI Vietnamese TTS adapter with robust async-URL retry polling."""

from __future__ import annotations

import time
from collections.abc import Callable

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

FPT_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="banmai", name="Ban Mai (Nữ miền Bắc)", language="vi-VN", gender="Female"),
    VoiceInfo(id="leminh", name="Lê Minh (Nam miền Bắc)", language="vi-VN", gender="Male"),
    VoiceInfo(id="thuminh", name="Thu Minh (Nữ miền Bắc)", language="vi-VN", gender="Female"),
    VoiceInfo(id="myan", name="Mỹ An (Nữ miền Trung)", language="vi-VN", gender="Female"),
    VoiceInfo(id="giahuy", name="Gia Huy (Nam miền Trung)", language="vi-VN", gender="Male"),
    VoiceInfo(id="linhsan", name="Linh San (Nữ miền Nam)", language="vi-VN", gender="Female"),
    VoiceInfo(id="lannhi", name="Lan Nhi (Nữ miền Nam)", language="vi-VN", gender="Female"),
    VoiceInfo(id="ngoclam", name="Ngọc Lam (Nữ miền Trung)", language="vi-VN", gender="Female"),
)


def _rate_percent_to_fpt_speed(rate_percent: int) -> str:
    # FPT speed accepts integers from -3 to +3.
    mapped = int(round(rate_percent / 15.0))
    return str(max(-3, min(3, mapped)))


class FPTAiTTSProvider:
    """FPT.AI TTS v5 adapter handling asynchronous audio URL readiness polling."""

    id = "fpt_ai"
    display_name = "FPT.AI TTS (Giọng Việt 3 miền · Async)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://api.fpt.ai/hmi/tts/v5"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_poll_attempts: int = 12,
        initial_poll_delay_sec: float = 0.8,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client
        self._sleep = sleep_fn
        self._max_poll = max(1, max_poll_attempts)
        self._initial_delay = initial_poll_delay_sec

    def list_voices(self) -> list[VoiceInfo]:
        return list(FPT_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.FPT_AI_API_KEY):
            return False, "Chưa nhập FPT.AI API Key."
        return True, "Đã cấu hình FPT.AI API Key."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.FPT_AI_API_KEY)
        if not api_key:
            raise TTSAuthError("Thiếu FPT.AI API Key.")

        voice = req.voice_id.strip() or "banmai"
        headers = {
            "api-key": api_key,
            "voice": voice,
            "speed": _rate_percent_to_fpt_speed(req.rate_percent),
            "format": "mp3",
        }

        client = self._http or httpx.Client(timeout=45.0)
        close_after = self._http is None
        try:
            resp = client.post(
                self.ENDPOINT,
                headers=headers,
                content=req.text.encode("utf-8"),
            )
            if resp.status_code in {401, 403}:
                raise TTSAuthError("FPT.AI từ chối API Key (401/403).")
            if resp.status_code == 429:
                raise TTSRateLimitError("FPT.AI vượt giới hạn 429.")
            if resp.status_code >= 400:
                raise TTSError(f"FPT.AI lỗi HTTP {resp.status_code}: {resp.text[:240]}")

            payload = resp.json()
            if int(payload.get("error", 0)) != 0:
                raise TTSError(f"FPT.AI báo lỗi: {payload.get('message', payload)}")

            async_url = str(payload.get("async") or "").strip()
            if not async_url:
                raise TTSError("FPT.AI không trả về đường dẫn 'async' audio.")

            audio_bytes = self._poll_async_audio(client, async_url)
            fmt = "wav" if async_url.lower().endswith(".wav") else "mp3"
            return SynthesisResult(audio_bytes=audio_bytes, audio_format=fmt)  # type: ignore[arg-type]
        finally:
            if close_after:
                client.close()

    def _poll_async_audio(self, client: httpx.Client, async_url: str) -> bytes:
        delay = self._initial_delay
        last_status = 0
        for _ in range(self._max_poll):
            dl = client.get(async_url)
            last_status = dl.status_code
            content_type = dl.headers.get("content-type", "").lower()
            is_audio_or_bin = (
                "audio" in content_type
                or "octet-stream" in content_type
                or ("text/html" not in content_type and "application/xml" not in content_type)
            )
            if dl.status_code == 200 and is_audio_or_bin and len(dl.content) > 128:
                return dl.content
            self._sleep(delay)
            delay = min(4.0, delay * 1.4)

        raise TTSError(
            f"FPT.AI audio chưa sẵn sàng sau {self._max_poll} lần poll (HTTP cuối: {last_status})."
        )


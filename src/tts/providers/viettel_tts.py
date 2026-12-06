"""Viettel AI Vietnamese TTS API adapter."""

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

VIETTEL_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="hn-quynhanh", name="Quỳnh Anh (Nữ miền Bắc)", language="vi-VN", gender="Female"),
    VoiceInfo(id="hn-tienquan", name="Tiến Quân (Nam miền Bắc)", language="vi-VN", gender="Male"),
    VoiceInfo(id="hn-phuongtrang", name="Phương Trang (Nữ miền Bắc)", language="vi-VN", gender="Female"),
    VoiceInfo(id="hcm-diemmy", name="Diễm My (Nữ miền Nam)", language="vi-VN", gender="Female"),
    VoiceInfo(id="hcm-minhquan", name="Minh Quân (Nam miền Nam)", language="vi-VN", gender="Male"),
    VoiceInfo(id="hue-baoquoc", name="Bảo Quốc (Nam miền Trung)", language="vi-VN", gender="Male"),
    VoiceInfo(id="hue-maingoc", name="Mai Ngọc (Nữ miền Trung)", language="vi-VN", gender="Female"),
)


class ViettelAiTTSProvider:
    """Viettel AI Speech Synthesis REST adapter."""

    id = "viettel_ai"
    display_name = "Viettel AI TTS (Giọng Bắc/Trung/Nam)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://viettelai.vn/tts/speech_synthesis"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def list_voices(self) -> list[VoiceInfo]:
        return list(VIETTEL_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.VIETTEL_AI_TOKEN):
            return False, "Chưa nhập Viettel AI Token."
        return True, "Đã cấu hình Viettel AI Token."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        token = self._secrets.get(SecretKey.VIETTEL_AI_TOKEN)
        if not token:
            raise TTSAuthError("Thiếu Viettel AI Token.")

        voice = req.voice_id.strip() or "hn-quynhanh"
        speed = max(0.7, min(1.3, 1.0 + (req.rate_percent / 100.0)))
        payload: dict[str, Any] = {
            "text": req.text,
            "voice": voice,
            "speed": round(speed, 2),
            "tts_return_option": 2,  # 2 = wav, 3 = mp3
            "token": token,
            "without_filter": False,
        }

        client = self._http or httpx.Client(timeout=45.0)
        close_after = self._http is None
        try:
            resp = client.post(
                self.ENDPOINT,
                headers={"Content-Type": "application/json", "token": token},
                json=payload,
            )
        finally:
            if close_after:
                client.close()

        if resp.status_code in {401, 403}:
            raise TTSAuthError("Viettel AI từ chối Token (401/403).")
        if resp.status_code == 429:
            raise TTSRateLimitError("Viettel AI vượt giới hạn 429.")
        if resp.status_code >= 400:
            raise TTSError(f"Viettel AI lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        content_type = resp.headers.get("content-type", "").lower()
        if "json" in content_type:
            raise TTSError(f"Viettel AI trả về lỗi JSON thay vì audio: {resp.text[:240]}")

        fmt = "mp3" if "mpeg" in content_type or "mp3" in content_type else "wav"
        return SynthesisResult(audio_bytes=resp.content, audio_format=fmt)  # type: ignore[arg-type]


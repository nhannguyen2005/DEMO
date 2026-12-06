"""Vbee Vietnamese TTS API adapter (supports direct audio link and async request polling)."""

from __future__ import annotations

import time
from collections.abc import Callable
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

VBEE_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="hn_male_manhdung_news_48k-fhg", name="Mạnh Dũng (Hà Nội - Nam kể chuyện)", language="vi-VN", gender="Male"),
    VoiceInfo(id="hn_female_ngochuyen_full_48k-fhg", name="Ngọc Huyền (Hà Nội - Nữ truyền cảm)", language="vi-VN", gender="Female"),
    VoiceInfo(id="sg_female_thaotrinh_full_48k-fhg", name="Thảo Trinh (Sài Gòn - Nữ)", language="vi-VN", gender="Female"),
    VoiceInfo(id="sg_male_minhhoang_full_48k-fhg", name="Minh Hoàng (Sài Gòn - Nam)", language="vi-VN", gender="Male"),
    VoiceInfo(id="hue_female_huonggiang_full_48k-fhg", name="Hương Giang (Huế - Nữ)", language="vi-VN", gender="Female"),
)


class VbeeTTSProvider:
    """Vbee Cloud TTS adapter for Vietnamese audiobook voices."""

    id = "vbee"
    display_name = "Vbee TTS (Giọng truyện Việt Nam)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://vbee.vn/api/v1/tts"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_poll_attempts: int = 12,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client
        self._sleep = sleep_fn
        self._max_poll = max(1, max_poll_attempts)

    def list_voices(self) -> list[VoiceInfo]:
        return list(VBEE_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.VBEE_APP_ID) or not self._secrets.has(
            SecretKey.VBEE_TOKEN
        ):
            return False, "Cần nhập đủ Vbee App ID và Vbee Bearer Token trong Cài đặt."
        return True, "Đã cấu hình Vbee App ID & Token."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        app_id = self._secrets.get(SecretKey.VBEE_APP_ID)
        token = self._secrets.get(SecretKey.VBEE_TOKEN)
        if not app_id or not token:
            raise TTSAuthError("Thiếu Vbee App ID hoặc Vbee Bearer Token.")

        voice_code = req.voice_id.strip() or VBEE_VOICES[0].id
        speed_rate = max(0.5, min(2.0, 1.0 + (req.rate_percent / 100.0)))
        headers = {
            "Authorization": f"Bearer {token}",
            "app-id": app_id,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "app_id": app_id,
            "response_type": "indirect",
            "input_text": req.text,
            "voice_code": voice_code,
            "audio_type": "wav",
            "bitrate": 128,
            "speed_rate": round(speed_rate, 2),
        }

        client = self._http or httpx.Client(timeout=45.0)
        close_after = self._http is None
        try:
            resp = client.post(self.ENDPOINT, headers=headers, json=payload)
            if resp.status_code in {401, 403}:
                raise TTSAuthError("Vbee từ chối thông tin xác thực (401/403).")
            if resp.status_code == 429:
                raise TTSRateLimitError("Vbee vượt giới hạn 429.")
            if resp.status_code >= 400:
                raise TTSError(f"Vbee lỗi HTTP {resp.status_code}: {resp.text[:240]}")

            data = resp.json()
            result_obj = data.get("result") if isinstance(data.get("result"), dict) else data
            audio_link = str(result_obj.get("audio_link") or "")
            request_id = str(result_obj.get("request_id") or "")

            if not audio_link and request_id:
                audio_link = self._poll_request(client, headers, request_id)
            if not audio_link:
                raise TTSError("Vbee không trả về audio_link hoặc request_id hợp lệ.")

            audio_resp = client.get(audio_link)
            if audio_resp.status_code != 200 or not audio_resp.content:
                raise TTSError(f"Không tải được audio từ Vbee (HTTP {audio_resp.status_code}).")
            fmt = "mp3" if audio_link.lower().endswith(".mp3") else "wav"
            return SynthesisResult(audio_bytes=audio_resp.content, audio_format=fmt)  # type: ignore[arg-type]
        finally:
            if close_after:
                client.close()

    def _poll_request(
        self,
        client: httpx.Client,
        headers: dict[str, str],
        request_id: str,
    ) -> str:
        status_url = f"{self.ENDPOINT}/{request_id}"
        for attempt in range(self._max_poll):
            self._sleep(min(4.0, 0.5 * (attempt + 1)))
            resp = client.get(status_url, headers=headers)
            if resp.status_code >= 400:
                continue
            body = resp.json()
            res = body.get("result") if isinstance(body.get("result"), dict) else body
            status = str(res.get("status", "")).upper()
            if status in {"SUCCESS", "DONE", "COMPLETED"} and res.get("audio_link"):
                return str(res["audio_link"])
            if status in {"FAILURE", "FAILED", "ERROR"}:
                raise TTSError(f"Vbee xử lý audio thất bại: {res}")
        raise TTSError(f"Hết thời gian chờ Vbee tạo audio cho request {request_id}.")


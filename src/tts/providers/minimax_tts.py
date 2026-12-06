"""MiniMax Audio Speech-02 HD/Turbo REST TTS adapter."""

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

MINIMAX_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="Vietnamese_kindhearted_girl", name="MiniMax Vietnamese Female", language="vi-VN", gender="Female"),
    VoiceInfo(id="male-qn-qingse", name="MiniMax Narrator Male (Multilingual)", language="multilingual", gender="Male"),
    VoiceInfo(id="female-shaonv", name="MiniMax Narrator Female (Multilingual)", language="multilingual", gender="Female"),
)


class MiniMaxTTSProvider:
    """MiniMax T2A v2 adapter decoding hex audio payloads."""

    id = "minimax"
    display_name = "MiniMax Audio (Speech-02 HD / Turbo)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://api.minimax.io/v1/t2a_v2"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def list_voices(self) -> list[VoiceInfo]:
        return list(MINIMAX_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.MINIMAX_API_KEY) or not self._secrets.has(
            SecretKey.MINIMAX_GROUP_ID
        ):
            return False, "Cần nhập đủ MiniMax API Key và MiniMax Group ID."
        return True, "Đã cấu hình MiniMax API Key & Group ID."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.MINIMAX_API_KEY)
        group_id = self._secrets.get(SecretKey.MINIMAX_GROUP_ID)
        if not api_key or not group_id:
            raise TTSAuthError("Thiếu MiniMax API Key hoặc Group ID.")

        voice_id = req.voice_id.strip() or MINIMAX_VOICES[0].id
        model = req.model_id.strip() or "speech-02-hd"
        speed = max(0.5, min(2.0, 1.0 + (req.rate_percent / 100.0)))
        pitch = max(-12, min(12, int(round(req.pitch_semitones))))

        payload: dict[str, Any] = {
            "model": model,
            "text": req.text,
            "stream": False,
            "voice_setting": {
                "voice_id": voice_id,
                "speed": round(speed, 2),
                "vol": 1.0,
                "pitch": pitch,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "mp3",
                "channel": 1,
            },
        }

        client = self._http or httpx.Client(timeout=60.0)
        close_after = self._http is None
        try:
            resp = client.post(
                self.ENDPOINT,
                params={"GroupId": group_id},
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
            raise TTSAuthError("MiniMax từ chối API Key (401/403).")
        if resp.status_code == 429:
            raise TTSRateLimitError("MiniMax vượt giới hạn 429.")
        if resp.status_code >= 400:
            raise TTSError(f"MiniMax lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        body = resp.json()
        base_resp = body.get("base_resp") or {}
        if base_resp.get("status_code") not in {None, 0}:
            raise TTSError(f"MiniMax báo lỗi: {base_resp}")

        audio_hex = str((body.get("data") or {}).get("audio") or "").strip()
        if not audio_hex:
            raise TTSError("MiniMax không trả về trường data.audio.")
        try:
            audio_bytes = bytes.fromhex(audio_hex)
        except ValueError as exc:
            raise TTSError(f"MiniMax trả về chuỗi hex audio không hợp lệ: {exc}") from exc

        return SynthesisResult(audio_bytes=audio_bytes, audio_format="mp3", sample_rate=32000)


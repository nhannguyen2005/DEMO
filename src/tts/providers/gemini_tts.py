"""Gemini TTS (google-genai) and Google Cloud Text-to-Speech REST adapters."""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import httpx

from src.ai.key_pool import GeminiKeyPool, is_auth_error, is_rate_limit_error
from src.core.secrets import SecretKey, SecretStore
from src.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSAuthError,
    TTSError,
    TTSRateLimitError,
    VoiceInfo,
)

GEMINI_TTS_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="Kore", name="Kore (Rõ ràng, truyền cảm)", language="multilingual"),
    VoiceInfo(id="Charon", name="Charon (Nam trầm kể chuyện)", language="multilingual", gender="Male"),
    VoiceInfo(id="Aoede", name="Aoede (Nữ ấm áp)", language="multilingual", gender="Female"),
    VoiceInfo(id="Fenrir", name="Fenrir (Nam mạnh mẽ, kịch tính)", language="multilingual", gender="Male"),
    VoiceInfo(id="Puck", name="Puck (Tự nhiên, linh hoạt)", language="multilingual"),
    VoiceInfo(id="Zephyr", name="Zephyr (Nhẹ nhàng)", language="multilingual"),
)

GOOGLE_CLOUD_VI_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="vi-VN-Neural2-A", name="Google Neural2-A (Nữ)", language="vi-VN", gender="Female"),
    VoiceInfo(id="vi-VN-Neural2-D", name="Google Neural2-D (Nam)", language="vi-VN", gender="Male"),
    VoiceInfo(id="vi-VN-Wavenet-A", name="Google WaveNet-A (Nữ)", language="vi-VN", gender="Female"),
    VoiceInfo(id="vi-VN-Wavenet-B", name="Google WaveNet-B (Nam)", language="vi-VN", gender="Male"),
    VoiceInfo(id="vi-VN-Wavenet-C", name="Google WaveNet-C (Nữ)", language="vi-VN", gender="Female"),
    VoiceInfo(id="vi-VN-Wavenet-D", name="Google WaveNet-D (Nam)", language="vi-VN", gender="Male"),
)


def _default_gemini_tts_call(
    *,
    api_key: str,
    model: str,
    text: str,
    voice_name: str,
    style_instruction: str,
) -> tuple[bytes, str]:
    from google import genai
    from google.genai import types

    prompt = (
        f"Đọc đoạn truyện tiếng Việt sau theo phong cách {style_instruction}:\n{text}"
        if style_instruction.strip()
        else text
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
        ),
    )

    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                data = inline.data
                mime = str(getattr(inline, "mime_type", "audio/L16;rate=24000"))
                if isinstance(data, str):
                    return base64.b64decode(data), mime
                return bytes(data), mime

    raise TTSError("Gemini TTS không trả về dữ liệu audio trong phản hồi.")


class GeminiTTSProvider:
    """Gemini 2.5 Preview TTS adapter reusing the Gemini API Key Pool."""

    id = "gemini_tts"
    display_name = "Gemini TTS (API Key Pool)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        default_model: str = "gemini-2.5-flash-preview-tts",
        sdk_caller: Callable[..., tuple[bytes, str]] = _default_gemini_tts_call,
    ) -> None:
        self._secrets = secret_store
        self._default_model = default_model
        self._sdk_caller = sdk_caller

    def list_voices(self) -> list[VoiceInfo]:
        return list(GEMINI_TTS_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        keys = self._secrets.get_gemini_keys()
        if not keys:
            return False, "Chưa nhập Gemini API Key trong Cài đặt → Gemini AI Keys."
        return True, f"Sẵn sàng ({len(keys)} Gemini key trong Key Pool)."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        keys = self._secrets.get_gemini_keys()
        if not keys:
            raise TTSAuthError("Chưa nhập Gemini API Key để dùng Gemini TTS.")

        pool = GeminiKeyPool(keys)
        model = req.model_id.strip() or self._default_model
        voice = req.voice_id.strip() or "Kore"

        last_exc: Exception | None = None
        for _ in range(max(2, pool.total_keys * 2)):
            api_key, _ = pool.acquire()
            try:
                audio_bytes, mime = self._sdk_caller(
                    api_key=api_key,
                    model=model,
                    text=req.text,
                    voice_name=voice,
                    style_instruction=req.style_instruction,
                )
                pool.mark_success(api_key)
                fmt = "wav" if "wav" in mime.lower() else "pcm_s16le_24k"
                return SynthesisResult(
                    audio_bytes=audio_bytes,
                    audio_format=fmt,  # type: ignore[arg-type]
                    sample_rate=24000,
                )
            except Exception as exc:
                last_exc = exc
                if is_auth_error(exc):
                    pool.mark_invalid(api_key)
                    if pool.valid_key_count() == 0:
                        raise TTSAuthError("Gemini API Key không hợp lệ (401/403).") from exc
                    continue
                if is_rate_limit_error(exc):
                    pool.mark_rate_limited(api_key)
                    continue
                raise TTSError(f"Lỗi Gemini TTS: {exc}") from exc

        raise TTSRateLimitError(f"Gemini TTS chạm giới hạn quota: {last_exc}") from last_exc


class GoogleCloudTTSProvider:
    """Google Cloud Text-to-Speech v1 REST adapter using API key."""

    id = "google_cloud_tts"
    display_name = "Google Cloud TTS (Neural2 / WaveNet)"
    requires_api_key = True
    supports_word_timings = False
    requires_gpu = False

    ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def list_voices(self) -> list[VoiceInfo]:
        return list(GOOGLE_CLOUD_VI_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        if not self._secrets.has(SecretKey.GOOGLE_CLOUD_TTS_KEY):
            return False, "Chưa nhập Google Cloud TTS API Key."
        return True, "Đã cấu hình Google Cloud TTS API Key."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.GOOGLE_CLOUD_TTS_KEY)
        if not api_key:
            raise TTSAuthError("Thiếu Google Cloud TTS API Key.")

        voice_name = req.voice_id.strip() or "vi-VN-Neural2-D"
        lang_code = "-".join(voice_name.split("-")[:2]) if "-" in voice_name else "vi-VN"
        speaking_rate = max(0.25, min(2.0, 1.0 + (req.rate_percent / 100.0)))
        pitch = max(-20.0, min(20.0, float(req.pitch_semitones)))

        payload: dict[str, Any] = {
            "input": {"text": req.text},
            "voice": {"languageCode": lang_code, "name": voice_name},
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": 24000,
                "speakingRate": speaking_rate,
                "pitch": pitch,
            },
        }
        client = self._http or httpx.Client(timeout=45.0)
        close_after = self._http is None
        try:
            resp = client.post(self.ENDPOINT, params={"key": api_key}, json=payload)
        finally:
            if close_after:
                client.close()

        if resp.status_code in {401, 403}:
            raise TTSAuthError(f"Google Cloud TTS từ chối API Key ({resp.status_code}).")
        if resp.status_code == 429:
            raise TTSRateLimitError("Google Cloud TTS vượt giới hạn 429.")
        if resp.status_code >= 400:
            raise TTSError(f"Google Cloud TTS lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        body = resp.json()
        encoded = body.get("audioContent", "")
        if not encoded:
            raise TTSError("Google Cloud TTS trả về audioContent rỗng.")
        return SynthesisResult(
            audio_bytes=base64.b64decode(encoded),
            audio_format="wav",
            sample_rate=24000,
        )


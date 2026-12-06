"""ElevenLabs TTS adapter with /with-timestamps word alignment and voice discovery."""

from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from src.core.models import WordTiming
from src.core.secrets import SecretKey, SecretStore
from src.tts.base import (
    SynthesisRequest,
    SynthesisResult,
    TTSAuthError,
    TTSError,
    TTSRateLimitError,
    VoiceInfo,
)

logger = logging.getLogger("audio_story_studio.tts.elevenlabs")

ELEVENLABS_FALLBACK_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(id="21m00Tcm4TlvDq8ikWAM", name="Rachel (Multilingual v2)", language="multilingual", gender="Female"),
    VoiceInfo(id="pNInz6obpgDQGcFmaJgB", name="Adam (Nam trầm)", language="multilingual", gender="Male"),
    VoiceInfo(id="EXAVITQu4vr4xnSDxMaL", name="Bella (Truyền cảm)", language="multilingual", gender="Female"),
)


def _chars_to_word_timings(alignment: dict[str, Any] | None) -> list[WordTiming]:
    """Group ElevenLabs character-level start/end seconds into WordTiming objects."""
    if not alignment:
        return []
    chars: list[str] = list(alignment.get("characters") or [])
    starts: list[float] = list(alignment.get("character_start_times_seconds") or [])
    ends: list[float] = list(alignment.get("character_end_times_seconds") or [])
    if not chars or len(chars) != len(starts) or len(chars) != len(ends):
        return []

    words: list[WordTiming] = []
    buf: list[str] = []
    word_start_ms: int | None = None
    word_end_ms = 0

    for ch, st, en in zip(chars, starts, ends, strict=False):
        if ch.isspace():
            if buf and word_start_ms is not None:
                words.append(
                    WordTiming(
                        word="".join(buf),
                        start_ms=word_start_ms,
                        end_ms=max(word_start_ms, word_end_ms),
                    )
                )
                buf.clear()
                word_start_ms = None
        else:
            if word_start_ms is None:
                word_start_ms = max(0, int(round(st * 1000.0)))
            word_end_ms = max(word_start_ms, int(round(en * 1000.0)))
            buf.append(ch)

    if buf and word_start_ms is not None:
        words.append(
            WordTiming(
                word="".join(buf),
                start_ms=word_start_ms,
                end_ms=max(word_start_ms, word_end_ms),
            )
        )
    return words


class ElevenLabsTTSProvider:
    """ElevenLabs Multilingual v2 / Flash v2.5 adapter."""

    id = "elevenlabs"
    display_name = "ElevenLabs (Multilingual v2 · Timestamps)"
    requires_api_key = True
    supports_word_timings = True
    requires_gpu = False

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(
        self,
        secret_store: SecretStore,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._secrets = secret_store
        self._http = http_client

    def list_voices(self) -> list[VoiceInfo]:
        api_key = self._secrets.get(SecretKey.ELEVENLABS_API_KEY)
        if not api_key:
            return list(ELEVENLABS_FALLBACK_VOICES)

        client = self._http or httpx.Client(timeout=20.0)
        close_after = self._http is None
        try:
            resp = client.get(f"{self.BASE_URL}/voices", headers={"xi-api-key": api_key})
            if resp.status_code != 200:
                return list(ELEVENLABS_FALLBACK_VOICES)
            items = resp.json().get("voices") or []
            voices = [
                VoiceInfo(
                    id=str(v["voice_id"]),
                    name=str(v.get("name", v["voice_id"])),
                    language="multilingual",
                )
                for v in items
                if isinstance(v, dict) and v.get("voice_id")
            ]
            return voices or list(ELEVENLABS_FALLBACK_VOICES)
        except Exception as exc:
            logger.warning("Failed to fetch ElevenLabs voices; using fallback list: %s", exc)
            return list(ELEVENLABS_FALLBACK_VOICES)
        finally:
            if close_after:
                client.close()

    def check_credentials(self) -> tuple[bool, str]:
        api_key = self._secrets.get(SecretKey.ELEVENLABS_API_KEY)
        if not api_key:
            return False, "Chưa nhập ElevenLabs API Key."
        client = self._http or httpx.Client(timeout=15.0)
        close_after = self._http is None
        try:
            resp = client.get(f"{self.BASE_URL}/user", headers={"xi-api-key": api_key})
            if resp.status_code == 200:
                return True, "Kết nối ElevenLabs thành công."
            if resp.status_code in {401, 403}:
                return False, "ElevenLabs API Key không hợp lệ."
            return False, f"ElevenLabs trả về HTTP {resp.status_code}."
        except Exception as exc:
            return False, f"Không kết nối được ElevenLabs: {exc}"
        finally:
            if close_after:
                client.close()

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        api_key = self._secrets.get(SecretKey.ELEVENLABS_API_KEY)
        if not api_key:
            raise TTSAuthError("Thiếu ElevenLabs API Key.")

        voice_id = req.voice_id.strip() or ELEVENLABS_FALLBACK_VOICES[0].id
        model_id = req.model_id.strip() or "eleven_multilingual_v2"
        speed = max(0.7, min(1.2, 1.0 + (req.rate_percent / 100.0)))

        payload: dict[str, Any] = {
            "text": req.text,
            "model_id": model_id,
            "voice_settings": {
                "stability": float(req.extra.get("stability", 0.5)),
                "similarity_boost": float(req.extra.get("similarity_boost", 0.75)),
                "style": float(req.extra.get("style", 0.2)),
                "speed": speed,
            },
        }
        url = f"{self.BASE_URL}/text-to-speech/{voice_id}/with-timestamps"

        client = self._http or httpx.Client(timeout=60.0)
        close_after = self._http is None
        try:
            resp = client.post(
                url,
                headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
        finally:
            if close_after:
                client.close()

        if resp.status_code in {401, 403}:
            raise TTSAuthError("ElevenLabs từ chối API Key (401/403).")
        if resp.status_code == 429:
            raise TTSRateLimitError("ElevenLabs chạm giới hạn 429 / hết ký tự.")
        if resp.status_code >= 400:
            raise TTSError(f"ElevenLabs lỗi HTTP {resp.status_code}: {resp.text[:240]}")

        body = resp.json()
        audio_b64 = body.get("audio_base64", "")
        if not audio_b64:
            raise TTSError("ElevenLabs không trả về audio_base64.")
        timings = _chars_to_word_timings(body.get("alignment"))
        return SynthesisResult(
            audio_bytes=base64.b64decode(audio_b64),
            audio_format="mp3",
            sample_rate=44100,
            word_timings=timings,
        )


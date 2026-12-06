"""Mocked unit tests covering EdgeTTS and all Cloud/Local TTS provider adapters."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf

from src.core.models import WordTiming
from src.core.secrets import InMemorySecretBackend, SecretKey, SecretStore
from src.tts.base import SynthesisRequest, TTSAuthError, TTSError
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
from src.tts.registry import TTSRegistry


def _dummy_wav_bytes() -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_edge_tts_provider_formats_rate_pitch_and_word_timings() -> None:
    seen: list[tuple[str, str, str, str]] = []

    def fake_stream(text: str, voice: str, rate: str, pitch: str) -> tuple[bytes, list[WordTiming]]:
        seen.append((text, voice, rate, pitch))
        return b"ID3FAKEAUDIO", [WordTiming(word="Xin", start_ms=0, end_ms=120)]

    provider = EdgeTTSProvider(stream_runner=fake_stream)
    res = provider.synthesize_segment(
        SynthesisRequest(text="Xin chào", voice_id="vi-VN-HoaiMyNeural", rate_percent=15, pitch_semitones=-2.0)
    )
    assert res.audio_bytes == b"ID3FAKEAUDIO"
    assert res.audio_format == "mp3"
    assert res.word_timings[0].word == "Xin"
    assert seen[0] == ("Xin chào", "vi-VN-HoaiMyNeural", "+15%", "-16Hz")


def test_gemini_and_google_cloud_tts_providers() -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    secrets.set_gemini_keys(["AIzaSyKeyOne12345678901234", "AIzaSyKeyTwo12345678901234"])
    secrets.set(SecretKey.GOOGLE_CLOUD_TTS_KEY, "gctts-key-123")

    called_keys: list[str] = []

    def fake_gemini_sdk(*, api_key: str, **_: object) -> tuple[bytes, str]:
        called_keys.append(api_key)
        if api_key == "AIzaSyKeyOne12345678901234":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return b"\x00\x00" * 1000, "audio/L16;rate=24000"

    g_provider = GeminiTTSProvider(secrets, sdk_caller=fake_gemini_sdk)
    g_res = g_provider.synthesize_segment(SynthesisRequest(text="Xin chào", voice_id="Charon"))
    assert g_res.audio_format == "pcm_s16le_24k"
    assert called_keys == ["AIzaSyKeyOne12345678901234", "AIzaSyKeyTwo12345678901234"]

    wav_b64 = base64.b64encode(_dummy_wav_bytes()).decode("ascii")

    def gc_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["key"] == "gctts-key-123"
        return httpx.Response(200, json={"audioContent": wav_b64})

    gc_provider = GoogleCloudTTSProvider(secrets, http_client=_mock_client(gc_handler))
    gc_res = gc_provider.synthesize_segment(SynthesisRequest(text="Xin chào", voice_id="vi-VN-Neural2-D"))
    assert gc_res.audio_format == "wav"
    assert gc_res.audio_bytes.startswith(b"RIFF")


def test_elevenlabs_provider_parses_timestamps_and_voices() -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    secrets.set(SecretKey.ELEVENLABS_API_KEY, "el-secret-key")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["xi-api-key"] == "el-secret-key"
        if request.url.path.endswith("/voices"):
            return httpx.Response(200, json={"voices": [{"voice_id": "v1", "name": "Storyteller"}]})
        if request.url.path.endswith("/with-timestamps"):
            return httpx.Response(
                200,
                json={
                    "audio_base64": base64.b64encode(b"FAKE_MP3_BYTES").decode("ascii"),
                    "alignment": {
                        "characters": list("Xin chào"),
                        "character_start_times_seconds": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
                        "character_end_times_seconds": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45],
                    },
                },
            )
        return httpx.Response(200, json={"subscription": {}})

    provider = ElevenLabsTTSProvider(secrets, http_client=_mock_client(handler))
    assert provider.list_voices()[0].id == "v1"
    res = provider.synthesize_segment(SynthesisRequest(text="Xin chào", voice_id="v1"))
    assert res.audio_bytes == b"FAKE_MP3_BYTES"
    assert [(w.word, w.start_ms, w.end_ms) for w in res.word_timings] == [
        ("Xin", 0, 150),
        ("chào", 200, 450),
    ]


def test_openai_vbee_fpt_viettel_fish_minimax_and_local_import(tmp_path: Path) -> None:
    secrets = SecretStore(backend=InMemorySecretBackend())
    secrets.set(SecretKey.OPENAI_API_KEY, "sk-test-openai-1234567890")
    secrets.set(SecretKey.OPENAI_BASE_URL, "https://proxy.local/v1")
    secrets.set(SecretKey.VBEE_APP_ID, "app-1")
    secrets.set(SecretKey.VBEE_TOKEN, "vbee-tok")
    secrets.set(SecretKey.FPT_AI_API_KEY, "fpt-key")
    secrets.set(SecretKey.VIETTEL_AI_TOKEN, "vt-tok")
    secrets.set(SecretKey.FISH_AUDIO_API_KEY, "fish-key")
    secrets.set(SecretKey.MINIMAX_API_KEY, "mm-key")
    secrets.set(SecretKey.MINIMAX_GROUP_ID, "grp-99")

    wav_bytes = _dummy_wav_bytes()

    # OpenAI TTS with custom Base URL
    def openai_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://proxy.local/v1/audio/speech"
        return httpx.Response(200, content=wav_bytes)

    oa = OpenAITTSProvider(secrets, http_client=_mock_client(openai_handler))
    assert oa.synthesize_segment(SynthesisRequest(text="Chào", voice_id="onyx")).audio_bytes == wav_bytes

    # Vbee async polling (request_id -> PENDING -> SUCCESS -> download wav)
    vbee_polls = 0

    def vbee_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vbee_polls
        if request.method == "POST":
            return httpx.Response(200, json={"result": {"request_id": "req-42"}})
        if str(request.url).endswith("/req-42"):
            vbee_polls += 1
            if vbee_polls == 1:
                return httpx.Response(200, json={"result": {"status": "IN_PROGRESS"}})
            return httpx.Response(
                200,
                json={"result": {"status": "SUCCESS", "audio_link": "https://cdn.vbee.vn/out.wav"}},
            )
        return httpx.Response(200, content=wav_bytes)

    vbee = VbeeTTSProvider(secrets, http_client=_mock_client(vbee_handler), sleep_fn=lambda _: None)
    assert vbee.synthesize_segment(SynthesisRequest(text="Chào", voice_id="hn_male")).audio_bytes == wav_bytes
    assert vbee_polls == 2

    # FPT.AI async URL readiness polling (2 retries before audio ready)
    fpt_gets = 0
    fake_mp3 = b"ID3" + (b"\x01" * 200)

    def fpt_handler(request: httpx.Request) -> httpx.Response:
        nonlocal fpt_gets
        if request.method == "POST":
            return httpx.Response(200, json={"error": 0, "async": "https://file.fpt.ai/audio/a.mp3"})
        fpt_gets += 1
        if fpt_gets < 3:
            return httpx.Response(404, text="not ready")
        return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=fake_mp3)

    fpt = FPTAiTTSProvider(secrets, http_client=_mock_client(fpt_handler), sleep_fn=lambda _: None)
    fpt_res = fpt.synthesize_segment(SynthesisRequest(text="Chào", voice_id="banmai"))
    assert fpt_res.audio_bytes == fake_mp3
    assert fpt_gets == 3

    # Viettel AI
    vt = ViettelAiTTSProvider(
        secrets,
        http_client=_mock_client(lambda _: httpx.Response(200, headers={"content-type": "audio/wav"}, content=wav_bytes)),
    )
    assert vt.synthesize_segment(SynthesisRequest(text="Chào", voice_id="hn-quynhanh")).audio_bytes == wav_bytes

    # Fish Audio
    fish = FishAudioTTSProvider(
        secrets, http_client=_mock_client(lambda _: httpx.Response(200, content=wav_bytes))
    )
    assert fish.synthesize_segment(SynthesisRequest(text="Chào", voice_id="ref-abc")).audio_bytes == wav_bytes

    # MiniMax hex audio decode
    mm_hex = fake_mp3.hex()
    mm = MiniMaxTTSProvider(
        secrets,
        http_client=_mock_client(
            lambda _: httpx.Response(200, json={"base_resp": {"status_code": 0}, "data": {"audio": mm_hex}})
        ),
    )
    assert mm.synthesize_segment(SynthesisRequest(text="Chào", voice_id="v")).audio_bytes == fake_mp3

    # Local audio import
    local_wav = tmp_path / "voiceover.wav"
    local_wav.write_bytes(wav_bytes)
    importer = LocalAudioImportProvider()
    imp_res = importer.synthesize_segment(
        SynthesisRequest(text="ignored", voice_id="local_import", extra={"imported_audio_path": str(local_wav)})
    )
    assert imp_res.audio_bytes == wav_bytes

    # Missing key raises TTSAuthError cleanly
    empty_secrets = SecretStore(backend=InMemorySecretBackend())
    with pytest.raises(TTSAuthError):
        OpenAITTSProvider(empty_secrets).synthesize_segment(SynthesisRequest(text="x", voice_id="onyx"))

    # Registry instantiates every declared provider
    registry = TTSRegistry(secrets)
    for desc in registry.list_descriptors():
        inst = registry.create(desc.id)
        assert inst.id == desc.id
    with pytest.raises(TTSError):
        registry.create("local_rvc").synthesize_segment(SynthesisRequest(text="x", voice_id="v"))


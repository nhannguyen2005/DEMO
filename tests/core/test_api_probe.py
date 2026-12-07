"""Unit tests for zero-billing Gemini and Cloud TTS API key connection probes (mocked HTTP)."""

from __future__ import annotations

import httpx
import pytest

from src.core.api_probe import (
    check_all_configured_tts,
    check_gemini_api_key,
    check_gemini_key_pool,
    check_tts_api_credentials,
    format_check_results,
    list_gemini_models,
)
from src.core.secrets import SecretKey


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("status_code", "expected_ok", "expected_status"),
    [
        (200, True, "ok"),
        (401, False, "auth_error"),
        (403, False, "auth_error"),
        (429, True, "rate_limited"),
        (503, False, "network_error"),
    ],
    ids=["http_200_ok", "http_401_bad_key", "http_403_forbidden", "http_429_rate_limited", "http_503_down"],
)
def test_check_gemini_api_key_statuses(
    status_code: int, expected_ok: bool, expected_status: str
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/models"
        assert request.headers["x-goog-api-key"] == "AIzaSyValidTestKey1234567890"
        return httpx.Response(status_code, json={"models": [{"name": "models/gemini-2.5-flash"}]})

    with _mock_client(_handler) as client:
        res = check_gemini_api_key("AIzaSyValidTestKey1234567890", http_client=client)

    assert res.ok is expected_ok
    assert res.status == expected_status
    assert "AIzaSyValidTestKey1234567890" not in res.message


def test_check_gemini_key_pool_masks_keys_and_redacts_network_errors() -> None:
    raw_k1 = "AIzaSyGoodKey111111111111111"
    raw_k2 = "AIzaSyBrokenKey2222222222222"

    def _handler(request: httpx.Request) -> httpx.Response:
        key = request.headers.get("x-goog-api-key", "")
        if key == raw_k1:
            return httpx.Response(200, json={"models": []})
        raise httpx.ConnectError(f"Connection refused for {raw_k2}")

    with _mock_client(_handler) as client:
        results = check_gemini_key_pool([raw_k1, raw_k2], http_client=client)

    assert len(results) == 2
    assert results[0].ok is True
    assert results[1].ok is False
    assert results[1].status == "network_error"
    # Raw secrets must never leak into service labels or error messages.
    all_ok, summary = format_check_results(results)
    assert all_ok is False
    assert raw_k1 not in summary
    assert raw_k2 not in summary
    assert "[REDACTED]" in results[1].message


def test_check_tts_api_credentials_across_all_cloud_providers() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.elevenlabs.io":
            if request.headers.get("xi-api-key") == "el-good":
                return httpx.Response(
                    200, json={"subscription": {"character_count": 2000, "character_limit": 10000}}
                )
            return httpx.Response(401)
        if host == "custom.openai.local":
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini-tts"}]})
        if host == "texttospeech.googleapis.com":
            return httpx.Response(200, json={"voices": [{"name": "vi-VN-Neural2-D"}]})
        if host == "vbee.vn":
            return httpx.Response(200, json={"status": 1})
        if host == "api.fpt.ai":
            return httpx.Response(400, json={"error": 1, "message": "Empty text"})
        if host == "viettelai.vn":
            return httpx.Response(400, json={"message": "Empty text"})
        if host == "api.fish.audio":
            return httpx.Response(200, json={"credit": "5.00"})
        if host == "api.minimax.io":
            if request.headers.get("Authorization") == "Bearer mm-bad":
                return httpx.Response(200, json={"base_resp": {"status_code": 1004}})
            return httpx.Response(200, json={"base_resp": {"status_code": 2013}})
        return httpx.Response(404)

    vals: dict[SecretKey, str] = {
        SecretKey.ELEVENLABS_API_KEY: "el-good",
        SecretKey.OPENAI_API_KEY: "sk-test-openai",
        SecretKey.OPENAI_BASE_URL: "https://custom.openai.local/v1",
        SecretKey.GOOGLE_CLOUD_TTS_KEY: "AIzaSyGCloud123456789012345",
        SecretKey.VBEE_APP_ID: "app-1",
        SecretKey.VBEE_TOKEN: "tok-1",
        SecretKey.FPT_AI_API_KEY: "fpt-key-1",
        SecretKey.VIETTEL_AI_TOKEN: "vt-tok-1",
        SecretKey.FISH_AUDIO_API_KEY: "fish-key-1",
        SecretKey.MINIMAX_API_KEY: "mm-good",
        SecretKey.MINIMAX_GROUP_ID: "grp-1",
    }

    with _mock_client(_handler) as client:
        all_results = check_all_configured_tts(vals, http_client=client)
        assert len(all_results) == 8
        assert all(r.ok for r in all_results)
        el = next(r for r in all_results if r.service == "ElevenLabs")
        assert "8,000/10,000" in el.message

        bad_el = check_tts_api_credentials(
            "elevenlabs", {SecretKey.ELEVENLABS_API_KEY: "el-bad"}, http_client=client
        )
        assert bad_el.ok is False
        assert bad_el.status == "auth_error"

        bad_mm = check_tts_api_credentials(
            "minimax",
            {SecretKey.MINIMAX_API_KEY: "mm-bad", SecretKey.MINIMAX_GROUP_ID: "grp-1"},
            http_client=client,
        )
        assert bad_mm.ok is False
        assert bad_mm.status == "auth_error"


def test_list_gemini_models_filters_non_text_and_orders_active_models_first() -> None:
    payload = {
        "models": [
            {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.8-flash-tts", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3-pro-image", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-3.8-live", "supportedGenerationMethods": ["bidiGenerateContent"]},
            {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        ]
    }
    with _mock_client(lambda _req: httpx.Response(200, json=payload)) as client:
        models = list_gemini_models("AIzaSyValidKey1234567890", http_client=client)

    assert models == [
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
        "gemini-3.8-flash",
        "gemini-2.5-flash",
    ]



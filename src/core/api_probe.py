"""Lightweight, zero-billing API key connection probes for Gemini and all Cloud TTS providers."""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from src.core.secrets import SecretKey, mask_secret, redact_secrets

logger = logging.getLogger("audio_story_studio.core.api_probe")

ProbeStatus = Literal["ok", "auth_error", "rate_limited", "network_error", "missing"]


@dataclass(frozen=True)
class ApiCheckResult:
    """Normalized outcome of testing a single API key or provider credential set."""

    service: str
    ok: bool
    status: ProbeStatus
    latency_ms: int
    message: str


def _safe_error_text(exc: Exception, forbidden: tuple[str, ...]) -> str:
    return redact_secrets(str(exc), forbidden)


def check_gemini_api_key(
    api_key: str,
    *,
    label: str = "Gemini API",
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> ApiCheckResult:
    """Verify a Gemini API key using the free read-only /v1beta/models endpoint (0 tokens billed)."""
    key = api_key.strip()
    if not key:
        return ApiCheckResult(
            service=label,
            ok=False,
            status="missing",
            latency_ms=0,
            message="Chưa nhập Gemini API Key.",
        )

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    client = http_client or httpx.Client(timeout=timeout_sec)
    close_after = http_client is None
    t0 = time.perf_counter()
    try:
        resp = client.get(
            url,
            params={"pageSize": 1},
            headers={"x-goog-api-key": key},
        )
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        if resp.status_code == 200:
            return ApiCheckResult(
                service=label,
                ok=True,
                status="ok",
                latency_ms=elapsed_ms,
                message=f"Kết nối thành công ({elapsed_ms} ms).",
            )
        if resp.status_code in {400, 401, 403}:
            return ApiCheckResult(
                service=label,
                ok=False,
                status="auth_error",
                latency_ms=elapsed_ms,
                message=f"API Key không hợp lệ hoặc bị từ chối (HTTP {resp.status_code}).",
            )
        if resp.status_code == 429:
            return ApiCheckResult(
                service=label,
                ok=True,
                status="rate_limited",
                latency_ms=elapsed_ms,
                message=f"Key hợp lệ nhưng đang bị giới hạn tốc độ (HTTP 429 · {elapsed_ms} ms).",
            )
        return ApiCheckResult(
            service=label,
            ok=False,
            status="network_error",
            latency_ms=elapsed_ms,
            message=f"Gemini phản hồi bất thường (HTTP {resp.status_code}).",
        )
    except Exception as exc:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        return ApiCheckResult(
            service=label,
            ok=False,
            status="network_error",
            latency_ms=elapsed_ms,
            message=f"Lỗi kết nối mạng: {_safe_error_text(exc, (key,))}",
        )
    finally:
        if close_after:
            client.close()


def check_gemini_key_pool(
    keys: list[str],
    *,
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> list[ApiCheckResult]:
    """Probe each key in a Gemini Key Pool and return per-key masked diagnostics."""
    cleaned = [k.strip() for k in keys if k.strip()]
    if not cleaned:
        return [
            ApiCheckResult(
                service="Gemini Key Pool",
                ok=False,
                status="missing",
                latency_ms=0,
                message="Chưa nhập Gemini API Key nào.",
            )
        ]

    results: list[ApiCheckResult] = []
    client = http_client or httpx.Client(timeout=timeout_sec)
    close_after = http_client is None
    try:
        for idx, key in enumerate(cleaned, start=1):
            label = f"Gemini Key #{idx} ({mask_secret(key)})"
            results.append(
                check_gemini_api_key(
                    key,
                    label=label,
                    timeout_sec=timeout_sec,
                    http_client=client,
                )
            )
    finally:
        if close_after:
            client.close()
    return results


_NON_TEXT_MODEL_TOKENS: tuple[str, ...] = (
    "-tts",
    "-image",
    "embedding",
    "-live",
    "transcribe",
    "robotics",
    "computer-use",
    "nano-banana",
    "native-audio",
    "decision",
    "customtools",
)

_PREFERRED_MODEL_ORDER: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-pro-latest",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
)


def list_gemini_models(
    api_key: str,
    *,
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> list[str]:
    """Fetch available text generateContent Gemini model IDs for an API key (0 tokens billed)."""
    key = api_key.strip()
    if not key:
        raise ValueError("Chưa nhập Gemini API Key để tải danh sách model.")

    client = http_client or httpx.Client(timeout=timeout_sec)
    close_after = http_client is None
    try:
        resp = client.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"pageSize": 100},
            headers={"x-goog-api-key": key},
        )
        if resp.status_code in {401, 403}:
            raise RuntimeError(f"Gemini API Key không hợp lệ (HTTP {resp.status_code}).")
        if resp.status_code >= 400:
            raise RuntimeError(f"Không tải được danh sách model Gemini (HTTP {resp.status_code}).")

        raw_models = resp.json().get("models") or []
    finally:
        if close_after:
            client.close()

    discovered: list[str] = []
    for entry in raw_models:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(entry.get("name", "")).strip()
        model_id = raw_name.removeprefix("models/")
        if not model_id.startswith("gemini-"):
            continue
        lower = model_id.lower()
        if any(tok in lower for tok in _NON_TEXT_MODEL_TOKENS):
            continue
        if model_id not in discovered:
            discovered.append(model_id)

    rank = {name: idx for idx, name in enumerate(_PREFERRED_MODEL_ORDER)}
    # Put preferred active models first, newer 3.x/4.x next, and legacy 2.x at the bottom.
    discovered.sort(
        key=lambda m: (
            0 if m in rank else (2 if m.startswith("gemini-2.") else 1),
            rank.get(m, 999),
            m,
        )
    )
    return discovered


TTS_PROBE_SERVICES: tuple[tuple[str, str], ...] = (
    ("elevenlabs", "ElevenLabs"),
    ("openai_tts", "OpenAI TTS"),
    ("google_cloud_tts", "Google Cloud TTS"),
    ("vbee", "Vbee TTS"),
    ("fpt_ai", "FPT.AI TTS"),
    ("viettel_ai", "Viettel AI TTS"),
    ("fish_audio", "Fish Audio"),
    ("minimax", "MiniMax Audio"),
)


def check_tts_api_credentials(
    service_id: str,
    values: dict[SecretKey, str],
    *,
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> ApiCheckResult:
    """Verify credentials for a Cloud TTS provider using a non-billing read/auth probe."""
    vals = {k: v.strip() for k, v in values.items()}
    forbidden = tuple(v for v in vals.values() if len(v) >= 6)

    client = http_client or httpx.Client(timeout=timeout_sec)
    close_after = http_client is None
    t0 = time.perf_counter()

    def _elapsed() -> int:
        return int(round((time.perf_counter() - t0) * 1000))

    try:
        if service_id == "elevenlabs":
            key = vals.get(SecretKey.ELEVENLABS_API_KEY, "")
            if not key:
                return ApiCheckResult("ElevenLabs", False, "missing", 0, "Chưa nhập ElevenLabs API Key.")
            resp = client.get("https://api.elevenlabs.io/v1/user", headers={"xi-api-key": key})
            ms = _elapsed()
            if resp.status_code == 200:
                quota_note = ""
                try:
                    sub = resp.json().get("subscription") or {}
                    used = sub.get("character_count")
                    limit = sub.get("character_limit")
                    if isinstance(used, int) and isinstance(limit, int) and limit > 0:
                        quota_note = f" · còn {max(0, limit - used):,}/{limit:,} ký tự"
                except Exception:
                    quota_note = ""
                return ApiCheckResult("ElevenLabs", True, "ok", ms, f"Kết nối thành công ({ms} ms{quota_note}).")
            if resp.status_code in {401, 403}:
                return ApiCheckResult("ElevenLabs", False, "auth_error", ms, "API Key không hợp lệ (401/403).")
            return ApiCheckResult("ElevenLabs", False, "network_error", ms, f"HTTP {resp.status_code}.")

        if service_id == "openai_tts":
            key = vals.get(SecretKey.OPENAI_API_KEY, "")
            if not key:
                return ApiCheckResult("OpenAI TTS", False, "missing", 0, "Chưa nhập OpenAI API Key.")
            base = vals.get(SecretKey.OPENAI_BASE_URL, "").rstrip("/") or "https://api.openai.com/v1"
            resp = client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
            ms = _elapsed()
            if resp.status_code == 200:
                return ApiCheckResult("OpenAI TTS", True, "ok", ms, f"Kết nối thành công tới {base} ({ms} ms).")
            if resp.status_code in {401, 403}:
                return ApiCheckResult("OpenAI TTS", False, "auth_error", ms, "OpenAI API Key bị từ chối (401/403).")
            if resp.status_code == 429:
                return ApiCheckResult("OpenAI TTS", True, "rate_limited", ms, f"Key hợp lệ nhưng gặp 429 ({ms} ms).")
            return ApiCheckResult("OpenAI TTS", False, "network_error", ms, f"HTTP {resp.status_code} từ {base}.")

        if service_id == "google_cloud_tts":
            key = vals.get(SecretKey.GOOGLE_CLOUD_TTS_KEY, "")
            if not key:
                return ApiCheckResult("Google Cloud TTS", False, "missing", 0, "Chưa nhập Google Cloud TTS API Key.")
            resp = client.get(
                "https://texttospeech.googleapis.com/v1/voices",
                params={"languageCode": "vi-VN", "key": key},
            )
            ms = _elapsed()
            if resp.status_code == 200:
                voices_cnt = len(resp.json().get("voices") or [])
                return ApiCheckResult(
                    "Google Cloud TTS",
                    True,
                    "ok",
                    ms,
                    f"Kết nối thành công ({voices_cnt} giọng vi-VN · {ms} ms).",
                )
            if resp.status_code in {400, 401, 403}:
                return ApiCheckResult(
                    "Google Cloud TTS",
                    False,
                    "auth_error",
                    ms,
                    f"API Key không hợp lệ hoặc chưa bật Cloud TTS API (HTTP {resp.status_code}).",
                )
            return ApiCheckResult("Google Cloud TTS", False, "network_error", ms, f"HTTP {resp.status_code}.")

        if service_id == "vbee":
            app_id = vals.get(SecretKey.VBEE_APP_ID, "")
            token = vals.get(SecretKey.VBEE_TOKEN, "")
            if not app_id or not token:
                return ApiCheckResult("Vbee TTS", False, "missing", 0, "Cần nhập đủ Vbee App ID và Bearer Token.")
            resp = client.get(
                "https://vbee.vn/api/v1/voices",
                headers={"Authorization": f"Bearer {token}", "app-id": app_id},
            )
            ms = _elapsed()
            if resp.status_code == 200:
                return ApiCheckResult("Vbee TTS", True, "ok", ms, f"Kết nối Vbee thành công ({ms} ms).")
            if resp.status_code in {401, 403}:
                return ApiCheckResult("Vbee TTS", False, "auth_error", ms, "Vbee App ID hoặc Token không hợp lệ (401/403).")
            return ApiCheckResult("Vbee TTS", False, "network_error", ms, f"Vbee trả về HTTP {resp.status_code}.")

        if service_id == "fpt_ai":
            key = vals.get(SecretKey.FPT_AI_API_KEY, "")
            if not key:
                return ApiCheckResult("FPT.AI TTS", False, "missing", 0, "Chưa nhập FPT.AI API Key.")
            # Empty body probes auth without synthesizing billable text.
            resp = client.post(
                "https://api.fpt.ai/hmi/tts/v5",
                headers={"api-key": key, "voice": "banmai"},
                content=b"",
            )
            ms = _elapsed()
            if resp.status_code in {401, 403}:
                return ApiCheckResult("FPT.AI TTS", False, "auth_error", ms, "FPT.AI API Key bị từ chối (401/403).")
            if resp.status_code == 429:
                return ApiCheckResult("FPT.AI TTS", True, "rate_limited", ms, f"Key hợp lệ nhưng chạm giới hạn 429 ({ms} ms).")
            if resp.status_code in {200, 400}:
                return ApiCheckResult("FPT.AI TTS", True, "ok", ms, f"Xác thực FPT.AI thành công ({ms} ms).")
            return ApiCheckResult("FPT.AI TTS", False, "network_error", ms, f"FPT.AI trả về HTTP {resp.status_code}.")

        if service_id == "viettel_ai":
            token = vals.get(SecretKey.VIETTEL_AI_TOKEN, "")
            if not token:
                return ApiCheckResult("Viettel AI TTS", False, "missing", 0, "Chưa nhập Viettel AI Token.")
            resp = client.post(
                "https://viettelai.vn/tts/speech_synthesis",
                headers={"Content-Type": "application/json", "token": token},
                json={"text": "", "voice": "hn-quynhanh", "token": token},
            )
            ms = _elapsed()
            if resp.status_code in {401, 403}:
                return ApiCheckResult("Viettel AI TTS", False, "auth_error", ms, "Viettel AI Token bị từ chối (401/403).")
            if resp.status_code in {200, 400}:
                return ApiCheckResult("Viettel AI TTS", True, "ok", ms, f"Xác thực Viettel AI thành công ({ms} ms).")
            return ApiCheckResult("Viettel AI TTS", False, "network_error", ms, f"Viettel AI trả về HTTP {resp.status_code}.")

        if service_id == "fish_audio":
            key = vals.get(SecretKey.FISH_AUDIO_API_KEY, "")
            if not key:
                return ApiCheckResult("Fish Audio", False, "missing", 0, "Chưa nhập Fish Audio API Key.")
            resp = client.get(
                "https://api.fish.audio/wallet/self/api-credit",
                headers={"Authorization": f"Bearer {key}"},
            )
            ms = _elapsed()
            if resp.status_code == 200:
                return ApiCheckResult("Fish Audio", True, "ok", ms, f"Kết nối Fish Audio thành công ({ms} ms).")
            if resp.status_code in {401, 403}:
                return ApiCheckResult("Fish Audio", False, "auth_error", ms, "Fish Audio API Key không hợp lệ (401/403).")
            return ApiCheckResult("Fish Audio", False, "network_error", ms, f"Fish Audio trả về HTTP {resp.status_code}.")

        if service_id == "minimax":
            key = vals.get(SecretKey.MINIMAX_API_KEY, "")
            group_id = vals.get(SecretKey.MINIMAX_GROUP_ID, "")
            if not key or not group_id:
                return ApiCheckResult("MiniMax Audio", False, "missing", 0, "Cần nhập đủ MiniMax API Key và Group ID.")
            resp = client.post(
                "https://api.minimax.io/v1/t2a_v2",
                params={"GroupId": group_id},
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": "speech-02-hd", "text": ""},
            )
            ms = _elapsed()
            if resp.status_code in {401, 403}:
                return ApiCheckResult("MiniMax Audio", False, "auth_error", ms, "MiniMax API Key bị từ chối (401/403).")
            if resp.status_code in {200, 400}:
                with contextlib.suppress(ValueError):
                    code = (resp.json().get("base_resp") or {}).get("status_code")
                    if code in {1004, 2049}:
                        return ApiCheckResult(
                            "MiniMax Audio",
                            False,
                            "auth_error",
                            ms,
                            f"MiniMax từ chối API Key / Group ID (code {code}).",
                        )
                return ApiCheckResult("MiniMax Audio", True, "ok", ms, f"Xác thực MiniMax thành công ({ms} ms).")
            return ApiCheckResult("MiniMax Audio", False, "network_error", ms, f"MiniMax trả về HTTP {resp.status_code}.")

        return ApiCheckResult(service_id, False, "missing", 0, f"Không hỗ trợ kiểm tra cho dịch vụ '{service_id}'.")
    except Exception as exc:
        ms = _elapsed()
        return ApiCheckResult(
            service=service_id,
            ok=False,
            status="network_error",
            latency_ms=ms,
            message=f"Lỗi kết nối mạng: {_safe_error_text(exc, forbidden)}",
        )
    finally:
        if close_after:
            client.close()


def check_all_configured_tts(
    values: dict[SecretKey, str],
    *,
    timeout_sec: float = 12.0,
    http_client: httpx.Client | None = None,
) -> list[ApiCheckResult]:
    """Check every Cloud TTS provider that has at least one non-empty credential entered."""
    configured_map: tuple[tuple[str, tuple[SecretKey, ...]], ...] = (
        ("elevenlabs", (SecretKey.ELEVENLABS_API_KEY,)),
        ("openai_tts", (SecretKey.OPENAI_API_KEY,)),
        ("google_cloud_tts", (SecretKey.GOOGLE_CLOUD_TTS_KEY,)),
        ("vbee", (SecretKey.VBEE_APP_ID, SecretKey.VBEE_TOKEN)),
        ("fpt_ai", (SecretKey.FPT_AI_API_KEY,)),
        ("viettel_ai", (SecretKey.VIETTEL_AI_TOKEN,)),
        ("fish_audio", (SecretKey.FISH_AUDIO_API_KEY,)),
        ("minimax", (SecretKey.MINIMAX_API_KEY, SecretKey.MINIMAX_GROUP_ID)),
    )
    targets = [
        sid for sid, keys in configured_map if any(values.get(k, "").strip() for k in keys)
    ]
    if not targets:
        return [
            ApiCheckResult(
                service="AI TTS API Keys",
                ok=False,
                status="missing",
                latency_ms=0,
                message="Chưa nhập API Key của dịch vụ TTS nào để kiểm tra.",
            )
        ]

    client = http_client or httpx.Client(timeout=timeout_sec)
    close_after = http_client is None
    try:
        return [
            check_tts_api_credentials(sid, values, timeout_sec=timeout_sec, http_client=client)
            for sid in targets
        ]
    finally:
        if close_after:
            client.close()


def format_check_results(results: list[ApiCheckResult]) -> tuple[bool, str]:
    """Format a list of ApiCheckResult into (all_ok, multiline Vietnamese summary)."""
    lines: list[str] = []
    all_ok = bool(results)
    for res in results:
        icon = "✓" if res.ok else "✗"
        if res.status == "rate_limited":
            icon = "⚠"
        if not res.ok:
            all_ok = False
        lines.append(f"{icon} {res.service}: {res.message}")
    return all_ok, "\n".join(lines)

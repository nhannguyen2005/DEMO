"""Encrypted API key storage via OS keyring and log redaction helpers."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable
from enum import StrEnum
from typing import Protocol

import keyring
from keyring.errors import PasswordDeleteError

KEYRING_SERVICE = "AudioStoryStudio"


class SecretKey(StrEnum):
    """Canonical credential slot identifiers stored in Windows Credential Locker."""

    GEMINI_API_KEYS = "gemini_api_keys"
    ELEVENLABS_API_KEY = "elevenlabs_api_key"
    OPENAI_API_KEY = "openai_api_key"
    OPENAI_BASE_URL = "openai_base_url"
    GOOGLE_CLOUD_TTS_KEY = "google_cloud_tts_key"
    VBEE_APP_ID = "vbee_app_id"
    VBEE_TOKEN = "vbee_token"
    FPT_AI_API_KEY = "fpt_ai_api_key"
    VIETTEL_AI_TOKEN = "viettel_ai_token"
    FISH_AUDIO_API_KEY = "fish_audio_api_key"
    MINIMAX_API_KEY = "minimax_api_key"
    MINIMAX_GROUP_ID = "minimax_group_id"


NON_SENSITIVE_SLOTS = frozenset({SecretKey.OPENAI_BASE_URL})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key|token)=)[^&\s]+", re.IGNORECASE),
)


class SecretBackend(Protocol):
    """Storage backend interface allowing isolated in-memory tests."""

    def get_password(self, service: str, username: str) -> str | None: ...
    def set_password(self, service: str, username: str, password: str) -> None: ...
    def delete_password(self, service: str, username: str) -> None: ...


class KeyringBackend:
    """Production backend using OS keyring (Windows Credential Manager / DPAPI)."""

    def get_password(self, service: str, username: str) -> str | None:
        return keyring.get_password(service, username)

    def set_password(self, service: str, username: str, password: str) -> None:
        keyring.set_password(service, username, password)

    def delete_password(self, service: str, username: str) -> None:
        with contextlib.suppress(PasswordDeleteError):
            keyring.delete_password(service, username)


class InMemorySecretBackend:
    """Ephemeral backend for automated tests (never writes to OS Credential Manager)."""

    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self._data.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._data[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self._data.pop((service, username), None)


def mask_secret(value: str) -> str:
    """Return a safe display preview like 'AIza...9f3a'."""
    cleaned = value.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub API keys and bearer tokens from text or exception logs."""
    result = text
    for secret in extra_secrets:
        token = secret.strip()
        if len(token) >= 6 and token in result:
            result = result.replace(token, "[REDACTED]")
    result = _SECRET_PATTERNS[0].sub("[REDACTED_GEMINI_KEY]", result)
    result = _SECRET_PATTERNS[1].sub("[REDACTED_API_KEY]", result)
    result = _SECRET_PATTERNS[2].sub(r"\1[REDACTED_TOKEN]", result)
    result = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", result)
    return result


class SecretStore:
    """High-level API key manager for Gemini key pools and all TTS providers."""

    def __init__(
        self,
        backend: SecretBackend | None = None,
        service: str = KEYRING_SERVICE,
    ) -> None:
        self._backend: SecretBackend = backend or KeyringBackend()
        self._service = service

    def get(self, key: SecretKey) -> str:
        value = self._backend.get_password(self._service, key.value)
        return value.strip() if value else ""

    def set(self, key: SecretKey, value: str) -> None:
        cleaned = value.strip()
        if not cleaned:
            self.delete(key)
            return
        self._backend.set_password(self._service, key.value, cleaned)

    def delete(self, key: SecretKey) -> None:
        self._backend.delete_password(self._service, key.value)

    def has(self, key: SecretKey) -> bool:
        if key == SecretKey.GEMINI_API_KEYS:
            return bool(self.get_gemini_keys())
        return bool(self.get(key))

    def get_gemini_keys(self) -> list[str]:
        raw = self.get(SecretKey.GEMINI_API_KEYS)
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(k).strip() for k in parsed if str(k).strip()]
        except json.JSONDecodeError:
            pass
        return [line.strip() for line in raw.splitlines() if line.strip()]

    def set_gemini_keys(self, keys: Iterable[str]) -> None:
        deduped: list[str] = []
        seen: set[str] = set()
        for item in keys:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        if not deduped:
            self.delete(SecretKey.GEMINI_API_KEYS)
            return
        self._backend.set_password(
            self._service,
            SecretKey.GEMINI_API_KEYS.value,
            json.dumps(deduped, ensure_ascii=False),
        )

    def active_secret_values(self) -> list[str]:
        """Return all stored secret tokens for log redaction (excludes non-secret URLs)."""
        values: list[str] = list(self.get_gemini_keys())
        for slot in SecretKey:
            if slot == SecretKey.GEMINI_API_KEYS or slot in NON_SENSITIVE_SLOTS:
                continue
            val = self.get(slot)
            if val:
                values.append(val)
        return values

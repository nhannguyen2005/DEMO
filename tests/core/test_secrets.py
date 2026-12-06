"""Tests for SecretStore, key pool management, and log redaction."""

from __future__ import annotations

import logging

from src.core.logging_setup import SecretRedactingFilter
from src.core.secrets import (
    InMemorySecretBackend,
    SecretKey,
    SecretStore,
    mask_secret,
    redact_secrets,
)


def test_secret_store_crud_and_gemini_key_pool() -> None:
    store = SecretStore(backend=InMemorySecretBackend())
    assert not store.has(SecretKey.GEMINI_API_KEYS)
    assert store.get_gemini_keys() == []

    store.set_gemini_keys(["AIzaSyTestKeyOne1234567890", "AIzaSyTestKeyOne1234567890", "  ", "AIzaSyTestKeyTwo0987654321"])
    assert store.get_gemini_keys() == [
        "AIzaSyTestKeyOne1234567890",
        "AIzaSyTestKeyTwo0987654321",
    ]
    assert store.has(SecretKey.GEMINI_API_KEYS)

    store.set(SecretKey.ELEVENLABS_API_KEY, "sk-elevenlabs-secret-token-999")
    store.set(SecretKey.OPENAI_BASE_URL, "https://api.example.com/v1")
    assert store.get(SecretKey.ELEVENLABS_API_KEY) == "sk-elevenlabs-secret-token-999"

    active = store.active_secret_values()
    assert "sk-elevenlabs-secret-token-999" in active
    assert "https://api.example.com/v1" not in active

    store.set(SecretKey.ELEVENLABS_API_KEY, "   ")
    assert not store.has(SecretKey.ELEVENLABS_API_KEY)


def test_mask_and_redact_secrets_and_log_filter() -> None:
    assert mask_secret("AIzaSyAbCdEfGhIj1234567890") == "AIza...7890"
    assert mask_secret("short") == "****"

    sample = (
        "Failed request https://host?key=AIzaSyAbCdEfGhIj1234567890123 "
        "Authorization: Bearer tok_super_secret_value_12345 "
        "openai=sk-proj-1234567890abcdefghij custom=my-vbee-secret"
    )
    redacted = redact_secrets(sample, extra_secrets=["my-vbee-secret"])
    assert "AIzaSyAbCdEfGhIj1234567890123" not in redacted
    assert "tok_super_secret_value_12345" not in redacted
    assert "sk-proj-1234567890abcdefghij" not in redacted
    assert "my-vbee-secret" not in redacted

    store = SecretStore(backend=InMemorySecretBackend())
    store.set(SecretKey.FPT_AI_API_KEY, "fpt-live-secret-987654")
    log_filter = SecretRedactingFilter(store)
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Provider error with key %s",
        args=("fpt-live-secret-987654",),
        exc_info=None,
    )
    assert log_filter.filter(record) is True
    assert "fpt-live-secret-987654" not in record.getMessage()


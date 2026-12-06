"""Tests for GeminiKeyPool rotation, 429 exponential backoff, auth disable, and cancel."""

from __future__ import annotations

import pytest

from src.ai.gemini_client import GeminiClient, GenerationCancelledError, GenerationResult
from src.ai.key_pool import GeminiKeyPool, NoAvailableGeminiKeyError


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_gemini_client_rotates_immediately_on_429_without_sleeping() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1", "key-2"], base_backoff_sec=5.0, clock=clock)
    calls: list[str] = []

    def fake_sdk(*, api_key: str, model: str, prompt: str, system_instruction: str, temperature: float) -> GenerationResult:
        calls.append(api_key)
        if api_key == "key-1":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")
        return GenerationResult(text="Dịch thành công", model=model, input_tokens=10, output_tokens=5)

    client = GeminiClient(pool, sdk_caller=fake_sdk, sleep_fn=clock.sleep)
    res = client.generate(prompt="hello", system_instruction="sys", model="gemini-2.5-flash")

    assert res.text == "Dịch thành công"
    assert calls == ["key-1", "key-2"]
    assert clock.now == 0.0


def test_gemini_client_backs_off_when_all_keys_rate_limited() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1"], base_backoff_sec=2.0, clock=clock)
    attempts = 0

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("HTTP 429 Too Many Requests")
        return GenerationResult(text="OK after backoff", model=model)

    client = GeminiClient(pool, max_attempts=5, sdk_caller=fake_sdk, sleep_fn=clock.sleep)
    res = client.generate(prompt="p", system_instruction="s", model="gemini-2.5-flash")

    assert res.text == "OK after backoff"
    assert attempts == 3
    # Backoff 1: 2.0s, Backoff 2: 4.0s -> total simulated wait = 6.0s
    assert clock.now == pytest.approx(6.0)


def test_gemini_client_disables_invalid_key_and_supports_cancel() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["bad-key", "good-key"], clock=clock)

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        if api_key == "bad-key":
            raise RuntimeError("401 API_KEY_INVALID")
        return GenerationResult(text="Recovered", model=model)

    client = GeminiClient(pool, sdk_caller=fake_sdk, sleep_fn=clock.sleep)
    assert client.generate(prompt="p", system_instruction="s", model="m").text == "Recovered"
    assert pool.valid_key_count() == 1

    with pytest.raises(GenerationCancelledError):
        client.generate(prompt="p", system_instruction="s", model="m", cancel_check=lambda: True)

    with pytest.raises(NoAvailableGeminiKeyError):
        GeminiKeyPool([])


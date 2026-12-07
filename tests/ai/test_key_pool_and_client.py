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


def test_gemini_client_auto_falls_back_when_retired_model_404_recommends_replacement() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1"], clock=clock)
    tried: list[str] = []

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        tried.append(model)
        if model == "gemini-2.5-flash":
            raise RuntimeError(
                "404 NOT_FOUND. {'error': {'code': 404, 'message': "
                "'This model models/gemini-2.5-flash is no longer available to new users. "
                "Please update your code to use models/gemini-3.5-flash-lite for the latest features.'}}"
            )
        return GenerationResult(text="Dịch tự động thành công", model=model)

    client = GeminiClient(pool, sdk_caller=fake_sdk, sleep_fn=clock.sleep)
    res = client.generate(prompt="hello", system_instruction="sys", model="models/gemini-2.5-flash")

    assert res.text == "Dịch tự động thành công"
    assert res.model == "gemini-3.5-flash-lite"
    assert tried == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]
    assert clock.now == 0.0


def test_gemini_client_fails_fast_on_unknown_model_404_without_retrying() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1"], clock=clock)
    attempts = 0

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        nonlocal attempts
        attempts += 1
        raise RuntimeError(
            "404 NOT_FOUND: models/gemini-3.5 is not found for API version v1, "
            "or is not supported for generateContent."
        )

    client = GeminiClient(pool, max_attempts=6, sdk_caller=fake_sdk, sleep_fn=clock.sleep)
    with pytest.raises(RuntimeError, match="Tải model"):
        client.generate(prompt="hello", system_instruction="sys", model="gemini-3.5")

    assert attempts == 1
    assert clock.now == 0.0


def test_gemini_client_fails_over_to_backup_model_on_503_high_demand() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1"], base_backoff_sec=10.0, clock=clock)
    tried: list[str] = []

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        tried.append(model)
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError(
                "503 UNAVAILABLE. {'error': {'code': 503, 'message': "
                "'This model is currently experiencing high demand. Spikes in demand are usually temporary.', "
                "'status': 'UNAVAILABLE'}}"
            )
        if model == "gemini-flash-latest":
            raise RuntimeError("404 NOT_FOUND: model unavailable on this tier")
        return GenerationResult(text="Dịch mượt sau failover 503", model=model)

    client = GeminiClient(
        pool,
        fallback_models=("gemini-flash-latest", "gemini-3.8-flash"),
        sdk_caller=fake_sdk,
        sleep_fn=clock.sleep,
    )
    res = client.generate(prompt="hello", system_instruction="sys", model="gemini-3.5-flash-lite")

    assert res.text == "Dịch mượt sau failover 503"
    assert res.model == "gemini-3.8-flash"
    # Retries primary once (1.5s), fails over to gemini-flash-latest (404 skipped), succeeds on gemini-3.8-flash!
    assert tried == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-flash-latest",
        "gemini-3.8-flash",
    ]
    assert clock.now == pytest.approx(1.5)


def test_gemini_client_raises_clear_503_error_when_all_fallback_models_overloaded() -> None:
    clock = _FakeClock()
    pool = GeminiKeyPool(["key-1"], clock=clock)

    def fake_sdk(*, api_key: str, model: str, **_: object) -> GenerationResult:
        raise RuntimeError("503 UNAVAILABLE: high demand")

    client = GeminiClient(
        pool,
        fallback_models=("gemini-3.8-flash",),
        sdk_caller=fake_sdk,
        sleep_fn=clock.sleep,
    )
    with pytest.raises(RuntimeError, match="503 UNAVAILABLE"):
        client.generate(prompt="hello", system_instruction="sys", model="gemini-3.5-flash-lite")




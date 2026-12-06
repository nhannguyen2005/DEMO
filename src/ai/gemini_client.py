"""Official google-genai client wrapper with multi-key rotation, backoff, and token stats."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from src.ai.key_pool import GeminiKeyPool, is_auth_error, is_rate_limit_error

logger = logging.getLogger("audio_story_studio.ai.gemini")


class GenerationCancelledError(RuntimeError):
    """Raised when the user cancels an in-flight AI operation."""


@dataclass(frozen=True)
class GenerationResult:
    """Output text and token accounting returned by a single model call."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class TextGenerator(Protocol):
    """Testable seam implemented by GeminiClient and fake test generators."""

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult: ...


def _default_sdk_call(
    *,
    api_key: str,
    model: str,
    prompt: str,
    system_instruction: str,
    temperature: float,
) -> GenerationResult:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        ),
    )
    text = (getattr(response, "text", None) or "").strip()
    usage: Any = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return GenerationResult(
        text=text,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


class GeminiClient:
    """Resilient Gemini client rotating across a GeminiKeyPool with exponential backoff."""

    def __init__(
        self,
        key_pool: GeminiKeyPool,
        *,
        max_attempts: int = 6,
        sdk_caller: Callable[..., GenerationResult] = _default_sdk_call,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key_pool = key_pool
        self._max_attempts = max(1, max_attempts)
        self._sdk_caller = sdk_caller
        self._sleep = sleep_fn

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        last_error: Exception | None = None
        attempts_budget = max(self._max_attempts, self._key_pool.total_keys * 2)

        for attempt in range(1, attempts_budget + 1):
            if cancel_check and cancel_check():
                raise GenerationCancelledError("Đã hủy tác vụ AI theo yêu cầu người dùng.")

            api_key, wait_sec = self._key_pool.acquire()
            if wait_sec > 0:
                logger.info("All Gemini keys cooling down; waiting %.2fs before retry", wait_sec)
                self._sleep_with_cancel(wait_sec, cancel_check)

            try:
                result = self._sdk_caller(
                    api_key=api_key,
                    model=model,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
                self._key_pool.mark_success(api_key)
                return result
            except GenerationCancelledError:
                raise
            except Exception as exc:
                last_error = exc
                if is_auth_error(exc):
                    logger.warning("Disabling invalid Gemini API key after auth failure.")
                    self._key_pool.mark_invalid(api_key)
                    if self._key_pool.valid_key_count() == 0:
                        raise RuntimeError(
                            "Tất cả Gemini API Key đều không hợp lệ (401/403). "
                            "Vui lòng kiểm tra lại key trong Cài đặt."
                        ) from exc
                    continue

                if is_rate_limit_error(exc):
                    delay = self._key_pool.mark_rate_limited(api_key)
                    logger.warning(
                        "Gemini rate-limited (attempt %d/%d); rotating key (cooldown %.1fs).",
                        attempt,
                        attempts_budget,
                        delay,
                    )
                    continue

                # Transient non-429 network error: brief linear retry up to 2 tries.
                if attempt < min(3, attempts_budget):
                    logger.warning("Transient Gemini error on attempt %d: %s", attempt, exc)
                    self._sleep_with_cancel(1.5 * attempt, cancel_check)
                    continue
                raise

        raise RuntimeError(
            f"Gọi Gemini thất bại sau {attempts_budget} lần thử: {last_error}"
        ) from last_error

    def _sleep_with_cancel(
        self,
        seconds: float,
        cancel_check: Callable[[], bool] | None,
    ) -> None:
        if seconds <= 0:
            return
        if cancel_check is None:
            self._sleep(seconds)
            return
        remaining = seconds
        step = 0.25
        while remaining > 0:
            if cancel_check():
                raise GenerationCancelledError("Đã hủy tác vụ AI theo yêu cầu người dùng.")
            chunk = min(step, remaining)
            self._sleep(chunk)
            remaining -= chunk


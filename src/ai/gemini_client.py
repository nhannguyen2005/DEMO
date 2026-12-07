"""Official google-genai client wrapper with multi-key rotation, backoff, and token stats."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from src.ai.key_pool import (
    GeminiKeyPool,
    extract_recommended_model,
    is_auth_error,
    is_model_not_found_error,
    is_overload_503_error,
    is_rate_limit_error,
)

logger = logging.getLogger("audio_story_studio.ai.gemini")

# Healthy Flash-tier fallback chain used automatically when the selected model hits 503 high demand.
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-flash-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
)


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
    cfg_kwargs: dict[str, Any] = {"system_instruction": system_instruction}
    if temperature is not None:
        cfg_kwargs["temperature"] = temperature
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        # Newer Gemini 3.5+ flash-lite models may reject custom temperature values with 400.
        if "temperature" in str(exc).lower() and "temperature" in cfg_kwargs:
            logger.info("Model %s rejected custom temperature; retrying with default temperature.", model)
            cfg_kwargs.pop("temperature", None)
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        else:
            raise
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
        fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS,
        sdk_caller: Callable[..., GenerationResult] = _default_sdk_call,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key_pool = key_pool
        self._max_attempts = max(1, max_attempts)
        self._fallback_models = tuple(fallback_models)
        self._sdk_caller = sdk_caller
        self._sleep = sleep_fn

    def _next_fallback_model(self, tried_models: set[str]) -> str | None:
        for candidate in self._fallback_models:
            clean = candidate.strip().removeprefix("models/")
            if clean and clean not in tried_models:
                return clean
        return None

    def generate(
        self,
        *,
        prompt: str,
        system_instruction: str,
        model: str,
        temperature: float = 0.4,
        cancel_check: Callable[[], bool] | None = None,
    ) -> GenerationResult:
        requested_model = model.strip().removeprefix("models/")
        active_model = requested_model
        tried_models: set[str] = {active_model}
        overloaded_count_for_model = 0
        switched_due_to_overload = False
        last_error: Exception | None = None
        attempts_budget = max(
            self._max_attempts,
            self._key_pool.total_keys * 2,
            len(self._fallback_models) * 2 + 2,
        )
        rate_limit_attempts = 0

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
                    model=active_model,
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

                if is_model_not_found_error(exc):
                    recommended = extract_recommended_model(exc)
                    if recommended and recommended not in tried_models:
                        logger.warning(
                            "Gemini model '%s' is retired/unavailable (404); auto-switching to recommended '%s'.",
                            active_model,
                            recommended,
                        )
                        active_model = recommended
                        tried_models.add(recommended)
                        overloaded_count_for_model = 0
                        continue
                    if switched_due_to_overload:
                        # A fallback candidate wasn't enabled on this account; skip to next fallback.
                        nxt = self._next_fallback_model(tried_models)
                        if nxt is not None:
                            logger.warning(
                                "Fallback model '%s' unavailable (404); trying next fallback '%s'.",
                                active_model,
                                nxt,
                            )
                            active_model = nxt
                            tried_models.add(nxt)
                            overloaded_count_for_model = 0
                            continue
                    raise RuntimeError(
                        f"Model '{active_model}' không tồn tại hoặc đã ngừng hỗ trợ trên API key này (404). "
                        "Hãy bấm nút 'Tải model' cạnh ô Model để chọn model đang hoạt động "
                        "(VD: gemini-3.5-flash-lite, gemini-flash-latest, gemini-3.8-flash)."
                    ) from exc

                if is_overload_503_error(exc):
                    overloaded_count_for_model += 1
                    # Retry primary model once briefly; if still 503 high demand, fail over immediately!
                    if overloaded_count_for_model == 1 and not switched_due_to_overload:
                        logger.warning(
                            "Gemini model '%s' returned 503 high demand; retrying once after 1.5s.",
                            active_model,
                        )
                        self._sleep_with_cancel(1.5, cancel_check)
                        continue

                    nxt = self._next_fallback_model(tried_models)
                    if nxt is not None:
                        logger.warning(
                            "Gemini model '%s' overloaded (503 UNAVAILABLE); auto-failing over to '%s'.",
                            active_model,
                            nxt,
                        )
                        active_model = nxt
                        tried_models.add(nxt)
                        overloaded_count_for_model = 0
                        switched_due_to_overload = True
                        continue

                    raise RuntimeError(
                        f"Máy chủ Google Gemini đang quá tải cao điểm (503 UNAVAILABLE) trên các model "
                        f"({', '.join(sorted(tried_models))}). Vui lòng thử lại sau 30–60 giây hoặc "
                        "chọn model khác bằng nút 'Tải model'."
                    ) from exc

                if is_rate_limit_error(exc):
                    rate_limit_attempts += 1
                    if rate_limit_attempts >= max(self._max_attempts, self._key_pool.total_keys * 2):
                        break
                    delay = self._key_pool.mark_rate_limited(api_key)
                    logger.warning(
                        "Gemini rate-limited (attempt %d/%d); rotating key (cooldown %.1fs).",
                        rate_limit_attempts,
                        max(self._max_attempts, self._key_pool.total_keys * 2),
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


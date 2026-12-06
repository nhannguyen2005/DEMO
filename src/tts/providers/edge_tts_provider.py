"""Free built-in EdgeTTS provider with native WordBoundary timestamp extraction."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from src.core.models import WordTiming
from src.tts.base import SynthesisRequest, SynthesisResult, TTSError, VoiceInfo

EDGE_DEFAULT_VOICES: tuple[VoiceInfo, ...] = (
    VoiceInfo(
        id="vi-VN-NamMinhNeural",
        name="Nam Minh (Việt Nam - Nam, trầm ấm kể chuyện)",
        language="vi-VN",
        gender="Male",
    ),
    VoiceInfo(
        id="vi-VN-HoaiMyNeural",
        name="Hoài My (Việt Nam - Nữ, truyền cảm)",
        language="vi-VN",
        gender="Female",
    ),
    VoiceInfo(
        id="en-US-AndrewMultilingualNeural",
        name="Andrew Multilingual (Đa ngôn ngữ - Nam)",
        language="multilingual",
        gender="Male",
    ),
    VoiceInfo(
        id="en-US-EmmaMultilingualNeural",
        name="Emma Multilingual (Đa ngôn ngữ - Nữ)",
        language="multilingual",
        gender="Female",
    ),
)


def _format_rate(rate_percent: int) -> str:
    clamped = max(-50, min(100, int(rate_percent)))
    return f"{clamped:+d}%"


def _format_pitch(pitch_semitones: float) -> str:
    # Approximate semitone shift into Hz offset accepted by EdgeTTS (+-50Hz).
    hz = max(-50, min(50, int(round(pitch_semitones * 8.0))))
    return f"{hz:+d}Hz"


async def _default_edge_stream(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
) -> tuple[bytes, list[WordTiming]]:
    import edge_tts

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    audio_chunks: list[bytes] = []
    timings: list[WordTiming] = []
    async for chunk in communicate.stream():
        chunk_type = chunk.get("type")
        if chunk_type == "audio":
            data = chunk.get("data")
            if isinstance(data, (bytes, bytearray)):
                audio_chunks.append(bytes(data))
        elif chunk_type == "WordBoundary":
            word = str(chunk.get("text", "")).strip()
            offset_ticks = int(chunk.get("offset", 0))
            duration_ticks = int(chunk.get("duration", 0))
            if word:
                start_ms = max(0, offset_ticks // 10_000)
                end_ms = max(start_ms, (offset_ticks + duration_ticks) // 10_000)
                timings.append(WordTiming(word=word, start_ms=start_ms, end_ms=end_ms))
    return b"".join(audio_chunks), timings


class EdgeTTSProvider:
    """Built-in free Microsoft Edge Neural TTS adapter."""

    id = "edge_tts"
    display_name = "EdgeTTS (Miễn phí · Có Word Timings)"
    requires_api_key = False
    supports_word_timings = True
    requires_gpu = False

    def __init__(
        self,
        stream_runner: Callable[[str, str, str, str], Any] | None = None,
    ) -> None:
        self._stream_runner = stream_runner

    def list_voices(self) -> list[VoiceInfo]:
        return list(EDGE_DEFAULT_VOICES)

    def check_credentials(self) -> tuple[bool, str]:
        return True, "EdgeTTS miễn phí, không cần API key."

    def synthesize_segment(self, req: SynthesisRequest) -> SynthesisResult:
        voice = req.voice_id.strip() or "vi-VN-NamMinhNeural"
        rate_str = _format_rate(req.rate_percent)
        pitch_str = _format_pitch(req.pitch_semitones)

        try:
            if self._stream_runner is not None:
                audio_bytes, timings = self._stream_runner(req.text, voice, rate_str, pitch_str)
            else:
                audio_bytes, timings = asyncio.run(
                    _default_edge_stream(req.text, voice, rate_str, pitch_str)
                )
        except Exception as exc:
            raise TTSError(f"Lỗi EdgeTTS khi tổng hợp đoạn thoại: {exc}") from exc

        if not audio_bytes:
            raise TTSError("EdgeTTS trả về luồng audio rỗng (kiểm tra kết nối mạng hoặc văn bản).")

        return SynthesisResult(
            audio_bytes=audio_bytes,
            audio_format="mp3",
            sample_rate=24000,
            word_timings=timings,
        )


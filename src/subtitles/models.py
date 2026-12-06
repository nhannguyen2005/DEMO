"""Pydantic v2 models for narration timing ingestion and subtitle export outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from src.core.models import SubtitleConfig, SubtitleCue, WordTiming

__all__ = [
    "NarrationSegmentSpan",
    "NarrationTimings",
    "SubtitleConfig",
    "SubtitleCue",
    "SubtitleExportResult",
    "WordTiming",
]


class NarrationSegmentSpan(BaseModel):
    """Single narrated segment boundary read from work/narration_timings.json."""

    model_config = ConfigDict(validate_assignment=True, str_strip_whitespace=True)

    segment_id: str = Field(min_length=1)
    order: int = Field(ge=0)
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    pause_before_ms: int = Field(default=0, ge=0)
    pause_after_ms: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_span(self) -> Self:
        if self.end_ms < self.start_ms:
            raise PydanticCustomError(
                "invalid_time_range",
                "NarrationSegmentSpan end_ms ({end}) must be >= start_ms ({start})",
                {"start": self.start_ms, "end": self.end_ms},
            )
        return self


class NarrationTimings(BaseModel):
    """Structured schema for work/narration_timings.json emitted by src/tts/stitcher.py."""

    model_config = ConfigDict(validate_assignment=True)

    total_duration_ms: int = Field(default=0, ge=0)
    sample_rate: int = Field(default=48000, ge=8000)
    segments: list[NarrationSegmentSpan] = Field(default_factory=list)
    words: list[WordTiming] = Field(default_factory=list)

    @classmethod
    def from_json_file(cls, path: Path) -> NarrationTimings:
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file timing audio: {path}")
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class SubtitleExportResult(BaseModel):
    """Artifact paths and metadata emitted after generating project subtitles."""

    srt_path: Path
    ass_path: Path
    cue_count: int = Field(ge=0)
    source_used: str
    font_resolved: str
    font_fallback_used: bool = False


"""Unit tests for canonical Project, OverlayItem, Segment, and Subtitle schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.models import (
    SCHEMA_VERSION,
    OverlayItem,
    Project,
    Segment,
    SubtitleCue,
    WordTiming,
)


def test_project_round_trip_and_aspect_ratio_switch() -> None:
    project = Project(name="Tiên Nghịch - Chương 01")
    assert project.schema_version == SCHEMA_VERSION
    assert project.aspect_ratio == "16:9"
    assert (project.resolution.width, project.resolution.height) == (1920, 1080)
    assert project.subtitle_config.max_chars_per_line == 42

    project.set_aspect_ratio("9:16")
    assert project.aspect_ratio == "9:16"
    assert (project.resolution.width, project.resolution.height) == (1080, 1920)
    assert project.subtitle_config.max_chars_per_line == 24

    project.segments.append(Segment(order=0, text="Đêm khuya thanh vắng.", pause_after_ms=700))
    project.timeline.overlays.append(
        OverlayItem(kind="image", source_path="assets/logo.png", x=0.8, y=0.05, w=0.15, h=0.1)
    )

    encoded = project.model_dump_json()
    restored = Project.model_validate_json(encoded)
    assert restored.project_id == project.project_id
    assert restored.resolution == project.resolution
    assert restored.segments[0].pause_after_ms == 700
    assert restored.timeline.overlays[0].x == 0.8


def test_overlay_rejects_raw_pixel_coordinates() -> None:
    with pytest.raises(ValidationError):
        OverlayItem(x=120.0, y=0.1, w=0.2, h=0.2)

    with pytest.raises(ValidationError):
        OverlayItem(x=0.1, y=0.1, w=0.0, h=0.2)


def test_subtitle_cue_and_word_timing_validate_monotonic_timestamps() -> None:
    cue = SubtitleCue(
        index=1,
        start_ms=100,
        end_ms=900,
        text="Xin chào",
        words=[WordTiming(word="Xin", start_ms=100, end_ms=400)],
    )
    assert cue.end_ms > cue.start_ms

    with pytest.raises(ValidationError):
        SubtitleCue(index=1, start_ms=1000, end_ms=500, text="Bad order")

    with pytest.raises(ValidationError):
        WordTiming(word="Bad", start_ms=500, end_ms=200)


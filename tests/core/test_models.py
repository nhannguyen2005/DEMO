"""Unit tests for canonical Pydantic v2 models, runtime assignment validation, and constraints."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.models import (
    SCHEMA_VERSION,
    AIConfig,
    BgmClip,
    ExportPreset,
    OverlayItem,
    Project,
    Segment,
    SubtitleConfig,
    SubtitleCue,
    VideoClip,
    WordTiming,
)


def test_project_round_trip_and_aspect_ratio_switch() -> None:
    project = Project(name="  Tiên Nghịch - Chương 01  ")
    assert project.name == "Tiên Nghịch - Chương 01"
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


@pytest.mark.parametrize(
    ("kwargs",),
    [
        pytest.param({"x": 120.0, "y": 0.1, "w": 0.2, "h": 0.2}, id="x_raw_pixels"),
        pytest.param({"x": -0.05, "y": 0.1, "w": 0.2, "h": 0.2}, id="x_negative"),
        pytest.param({"x": 0.1, "y": 0.1, "w": 0.0, "h": 0.2}, id="zero_width"),
        pytest.param({"x": 0.1, "y": 0.1, "w": 0.2, "h": 1.5}, id="height_above_one"),
    ],
)
def test_overlay_rejects_out_of_bounds_normalized_geometry(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        OverlayItem(**kwargs)


def test_validate_assignment_catches_invalid_post_init_mutations() -> None:
    overlay = OverlayItem(x=0.5, y=0.5, w=0.2, h=0.2)
    with pytest.raises(ValidationError):
        overlay.x = 640.0

    cue = SubtitleCue(index=1, start_ms=500, end_ms=1000, text="Xin chào")
    with pytest.raises(ValidationError) as exc_info:
        cue.end_ms = 200
    assert exc_info.value.errors()[0]["type"] == "invalid_time_range"


@pytest.mark.parametrize(
    ("raw_color", "expected"),
    [
        pytest.param("#ffffff", "#FFFFFF", id="lowercase_white"),
        pytest.param(" #facc15 ", "#FACC15", id="padded_gold"),
        pytest.param("#00A3FF", "#00A3FF", id="mixed_blue"),
    ],
)
def test_subtitle_and_overlay_hex_color_normalization(raw_color: str, expected: str) -> None:
    cfg = SubtitleConfig(primary_color=raw_color, outline_color="#000000")
    assert cfg.primary_color == expected
    ov = OverlayItem(text_color=raw_color)
    assert ov.text_color == expected


@pytest.mark.parametrize(
    "bad_color",
    [
        pytest.param("#FFF", id="short_3_digit"),
        pytest.param("FFFFFF", id="missing_hash"),
        pytest.param("red", id="named_color"),
        pytest.param("#GGGGGG", id="non_hex_chars"),
    ],
)
def test_invalid_hex_color_raises_custom_error(bad_color: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        SubtitleConfig(primary_color=bad_color)
    assert exc_info.value.errors()[0]["type"] == "invalid_hex_color"


def test_clip_ai_config_export_and_schema_version_guards() -> None:
    with pytest.raises(ValidationError):
        VideoClip(source_path="bg.mp4", start_ms=5000, end_ms=1000)

    with pytest.raises(ValidationError):
        VideoClip(source_path="bg.mp4", trim_in_ms=4000, trim_out_ms=2000)

    with pytest.raises(ValidationError):
        BgmClip(source_path="bgm.mp3", start_ms=3000, end_ms=1000)

    with pytest.raises(ValidationError):
        AIConfig(chunk_char_limit=1000, context_overlap_chars=1200)

    with pytest.raises(ValidationError):
        ExportPreset(audio_bitrate="192mbps")

    with pytest.raises(ValidationError):
        Project(schema_version=SCHEMA_VERSION + 1)

    cue = SubtitleCue(
        index=1,
        start_ms=100,
        end_ms=900,
        text="Xin chào",
        words=[WordTiming(word="Xin", start_ms=100, end_ms=400)],
    )
    assert cue.end_ms > cue.start_ms
    with pytest.raises(ValidationError):
        WordTiming(word="Bad", start_ms=500, end_ms=200)

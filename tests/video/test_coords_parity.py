"""WYSIWYG coordinate parity and Windows FFmpeg filter path escaping tests."""

from __future__ import annotations

import pytest

from src.video.coords import (
    compute_safe_zone_rect,
    escape_ffmpeg_drawtext,
    escape_ffmpeg_filter_path,
    normalized_to_pixels,
    pixels_to_normalized,
)


@pytest.mark.parametrize(
    ("canvas_w", "canvas_h", "nx", "ny", "nw", "nh"),
    [
        pytest.param(1920, 1080, 0.84, 0.04, 0.12, 0.12, id="1080p_top_right_logo"),
        pytest.param(1280, 720, 0.84, 0.04, 0.12, 0.12, id="720p_preview_parity"),
        pytest.param(1080, 1920, 0.05, 0.82, 0.90, 0.10, id="9x16_vertical_banner"),
    ],
)
def test_normalized_pixel_round_trip_parity(
    canvas_w: int,
    canvas_h: int,
    nx: float,
    ny: float,
    nw: float,
    nh: float,
) -> None:
    px = normalized_to_pixels(nx, ny, nw, nh, canvas_w, canvas_h)
    back = pixels_to_normalized(px.x, px.y, px.width, px.height, canvas_w, canvas_h)

    # Round-trip error must stay strictly within 1 pixel across any resolution.
    assert abs(back.x * canvas_w - nx * canvas_w) <= 1.0
    assert abs(back.y * canvas_h - ny * canvas_h) <= 1.0
    assert abs(back.w * canvas_w - nw * canvas_w) <= 1.0
    assert abs(back.h * canvas_h - nh * canvas_h) <= 1.0


def test_same_normalized_overlay_scales_identically_between_preview_and_export() -> None:
    preview_rect = normalized_to_pixels(0.75, 0.10, 0.20, 0.15, 1280, 720)
    export_rect = normalized_to_pixels(0.75, 0.10, 0.20, 0.15, 1920, 1080)

    assert export_rect.x / 1920 == pytest.approx(preview_rect.x / 1280, abs=1e-3)
    assert export_rect.y / 1080 == pytest.approx(preview_rect.y / 720, abs=1e-3)
    assert export_rect.width / 1920 == pytest.approx(preview_rect.width / 1280, abs=1e-3)
    assert export_rect.height / 1080 == pytest.approx(preview_rect.height / 720, abs=1e-3)


def test_safe_zones_differ_appropriately_between_16x9_and_9x16() -> None:
    yt = compute_safe_zone_rect("16:9", 1920, 1080)
    tt = compute_safe_zone_rect("9:16", 1080, 1920)
    assert yt.width / 1920 == pytest.approx(0.90, abs=0.01)
    # 9:16 reserves extra right margin for TikTok/Shorts buttons.
    assert tt.width / 1080 < 0.85


@pytest.mark.parametrize(
    ("raw_path", "expected"),
    [
        pytest.param(
            r"E:\Tool\projects\tien-nghich\work\subtitles.ass",
            r"E\:/Tool/projects/tien-nghich/work/subtitles.ass",
            id="windows_drive_colon_and_backslashes",
        ),
        pytest.param(
            r"D:\Truyện [01]\sub's,v1;final.ass",
            r"D\:/Truyện \[01\]/sub\'s\,v1\;final.ass",
            id="vietnamese_brackets_quotes_commas",
        ),
    ],
)
def test_escape_ffmpeg_filter_path_handles_windows_traps(raw_path: str, expected: str) -> None:
    assert escape_ffmpeg_filter_path(raw_path) == expected


def test_escape_ffmpeg_drawtext_escapes_special_chars() -> None:
    escaped = escape_ffmpeg_drawtext("Chương 1: 100% 'Tiên Nghịch'")
    assert r"\:" in escaped
    assert "%%" in escaped
    assert r"\'" in escaped


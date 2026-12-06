"""2-second synthetic FFmpeg NVENC/x264 + watermark + Vietnamese ASS + BGM + PyAV smoke tests."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest

from src.core.config import resolve_ffmpeg_paths
from src.core.models import BgmClip, OverlayItem, Project, SubtitleCue
from src.subtitles.formatter import export_project_subtitles
from src.video.encoder import RenderProgress
from src.video.ffmpeg_locator import probe_ffmpeg_capabilities
from src.video.preview import VideoFrameGrabber, render_quick_preview
from src.video.prober import probe_media


def _write_minimal_rgba_png(path: Path, width: int = 64, height: int = 64) -> None:
    """Create a valid RGBA PNG logo using only stdlib zlib + struct (zero Pillow dependency)."""
    raw_rows = b"".join(
        b"\x00" + (b"\x3b\x82\xf6\xcc" * width) for _ in range(height)
    )

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def test_real_2s_nvenc_or_x264_quick_preview_with_logo_bgm_vietnamese_ass_and_pyav(
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    ffmpeg_path, ffprobe_path = resolve_ffmpeg_paths()
    if not ffmpeg_path or not ffprobe_path:
        pytest.skip("FFmpeg/FFprobe not installed on machine")

    caps = probe_ffmpeg_capabilities(ffmpeg_path, ffprobe_path, verify_nvenc_runtime=True)
    assert caps.is_ready
    assert caps.has_libass

    # Intentionally include spaces, brackets, and Vietnamese diacritics in directory name!
    project_dir = tmp_path / "Dự án [01] Test"
    (project_dir / "assets").mkdir(parents=True)
    (project_dir / "work").mkdir(parents=True)

    # Create synthetic assets: PNG logo, 2s narration WAV, 2s BGM WAV, and Vietnamese ASS.
    logo_path = project_dir / "assets" / "logo.png"
    _write_minimal_rgba_png(logo_path, width=96, height=96)
    (project_dir / "work" / "narration.wav").write_bytes(
        make_wav_bytes(duration_sec=2.0, sample_rate=48000, freq_hz=440.0)
    )
    (project_dir / "assets" / "bgm.wav").write_bytes(
        make_wav_bytes(duration_sec=2.0, sample_rate=48000, freq_hz=220.0, amplitude=0.1)
    )

    project = Project(name="Smoke 9:16")
    project.set_aspect_ratio("9:16")
    project.timeline.duration_ms = 2000
    project.timeline.overlays = [
        OverlayItem(kind="image", source_path="assets/logo.png", x=0.75, y=0.05, w=0.20, h=0.10, opacity=0.75)
    ]
    project.timeline.bgm_clips = [
        BgmClip(source_path="assets/bgm.wav", volume=0.25, fade_in_ms=200, fade_out_ms=300, auto_ducking=True)
    ]
    project.export_preset.codec = "h264_nvenc" if caps.has_nvenc else "libx264"

    cues = [
        SubtitleCue(index=1, start_ms=100, end_ms=1800, text="Đêm khuya thanh vắng — Tiên Nghịch tập 01.")
    ]
    export_project_subtitles(project, project_dir, cues, source_used="test")

    progress_events: list[RenderProgress] = []
    result = render_quick_preview(
        project,
        project_dir,
        ffmpeg_path=ffmpeg_path,
        playhead_ms=0,
        preview_duration_sec=2.0,
        progress_cb=progress_events.append,
    )

    assert result.output_path.is_file()
    assert result.output_path.stat().st_size > 2000
    assert len(progress_events) >= 1

    # Verify actual encoded MP4 streams & geometry via ffprobe.
    info = probe_media(result.output_path, ffprobe_path)
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (720, 1280)
    assert 1500 <= info.duration_ms <= 2600

    # Verify PyAV VideoFrameGrabber decodes RGB frames cleanly from the rendered MP4.
    with VideoFrameGrabber(result.output_path) as grabber:
        rgb = grabber.grab_rgb(500, target_width=360, target_height=640)
        assert rgb.shape == (640, 360, 3)
        assert rgb.dtype.name == "uint8"


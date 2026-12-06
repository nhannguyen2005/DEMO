"""Deterministic golden tests for FFmpeg filter_complex generation (16:9, 9:16, overlays, BGM, ASS)."""

from __future__ import annotations

from pathlib import Path

from src.core.models import (
    BgmClip,
    OverlayItem,
    Project,
    SubtitleCue,
    VideoClip,
    WordTiming,
)
from src.video.filtergraph import RenderSpec, build_ffmpeg_command
from src.video.preview import slice_subtitle_cues_for_window


def _extract_filter_complex(cmd: list[str]) -> str:
    idx = cmd.index("-filter_complex")
    return cmd[idx + 1]


def test_filtergraph_16x9_nvenc_logo_watermark_subtitles_and_bgm_ducking(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    project = Project(name="Tiên Nghịch C01")
    project.timeline.duration_ms = 60_000
    project.timeline.video_clips = [
        VideoClip(source_path="assets/bg.mp4", loop_to_fill=True, fit_mode="cover")
    ]
    project.timeline.overlays = [
        OverlayItem(
            kind="image",
            source_path="assets/logo.png",
            x=0.84,
            y=0.04,
            w=0.12,
            h=0.12,
            opacity=0.8,
            rotation_deg=15.0,
            pin_full_duration=False,
            start_ms=2000,
            end_ms=30000,
        ),
        OverlayItem(
            kind="text",
            text="Tập 01: Sơn Cốc",
            x=0.05,
            y=0.05,
            w=0.40,
            h=0.08,
            text_color="#FACC15",
            z_index=20,
        ),
    ]
    project.timeline.bgm_clips = [
        BgmClip(source_path="assets/bgm.mp3", volume=0.2, auto_ducking=True, loop_to_fill=True)
    ]

    ass_path = Path(r"E:\Truyện [01]\work\subtitles.ass")
    spec = RenderSpec(
        project=project,
        project_dir=project_dir,
        output_path=project_dir / "exports" / "out.mp4",
        width=1920,
        height=1080,
        fps=30,
        codec="h264_nvenc",
        preset="p4",
        duration_sec=60.0,
        narration_path=project_dir / "work" / "narration.wav",
        subtitle_ass_path=ass_path,
    )
    cmd = build_ffmpeg_command(spec, ffmpeg_path="ffmpeg")
    fc = _extract_filter_complex(cmd)

    assert "-stream_loop" in cmd
    assert "h264_nvenc" in cmd
    assert "-progress" in cmd and "pipe:1" in cmd
    assert "scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080" in fc
    # Normalized logo (0.84, 0.04, 0.12, 0.12) on 1920x1080 -> x=1613, y=43, w=230, h=130
    assert "scale=230:130:force_original_aspect_ratio=decrease,format=rgba" in fc
    assert "colorchannelmixer=aa=0.800" in fc
    assert "rotate=" in fc
    assert "overlay=x=1613:y=43:shortest=0:enable='between(t,2.000,30.000)'" in fc
    assert "drawtext=text='Tập 01\\: Sơn Cốc'" in fc
    # Windows drive letter & brackets MUST be escaped inside ass='...'
    assert r"ass='E\:/Truyện \[01\]/work/subtitles.ass'" in fc
    assert "sidechaincompress=threshold=0.03:ratio=6:attack=50:release=400" in fc
    assert "amix=inputs=2:duration=first" in fc


def test_filtergraph_9x16_contain_blur_multi_clip_concat_and_x264(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj_v"
    project = Project(name="TikTok Short")
    project.set_aspect_ratio("9:16")
    project.timeline.video_clips = [
        VideoClip(source_path="assets/scene1.png", start_ms=0, end_ms=4000, fit_mode="contain_blur"),
        VideoClip(source_path="assets/scene2.mp4", start_ms=4000, end_ms=10000, fit_mode="contain_black"),
    ]
    spec = RenderSpec(
        project=project,
        project_dir=project_dir,
        output_path=project_dir / "exports" / "short.mp4",
        width=1080,
        height=1920,
        fps=30,
        codec="libx264",
        preset="veryfast",
        duration_sec=10.0,
        include_subtitles=False,
    )
    cmd = build_ffmpeg_command(spec)
    fc = _extract_filter_complex(cmd)

    assert "libx264" in cmd
    assert "boxblur=20:5" in fc
    assert "pad=1080:1920" in fc
    assert "[vc0][vc1]concat=n=2:v=1:a=0[vbase]" in fc


def test_slice_subtitle_cues_for_quick_preview_shifts_timestamps_accurately() -> None:
    cues = [
        SubtitleCue(index=1, start_ms=5000, end_ms=9000, text="Trước cửa sổ"),
        SubtitleCue(
            index=2,
            start_ms=10_500,
            end_ms=14_000,
            text="Trong cửa sổ",
            words=[WordTiming(word="Trong", start_ms=10_500, end_ms=12_000)],
        ),
        SubtitleCue(index=3, start_ms=26_000, end_ms=29_000, text="Sau cửa sổ"),
    ]
    shifted = slice_subtitle_cues_for_window(cues, window_start_ms=10_000, window_duration_ms=15_000)
    assert len(shifted) == 1
    assert shifted[0].index == 1
    assert shifted[0].start_ms == 500
    assert shifted[0].end_ms == 4000
    assert shifted[0].words[0].start_ms == 500
    assert shifted[0].words[0].end_ms == 2000


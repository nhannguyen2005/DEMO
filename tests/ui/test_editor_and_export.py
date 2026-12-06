"""Headless pytest-qt tests for Tab 3 EditorWorkspace (Canvas, Timeline, QUndoStack) and Tab 4 Export."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from pathlib import Path

from pytestqt.qtbot import QtBot

from src.app.container import AppContainer
from src.core.config import resolve_ffmpeg_paths
from src.core.models import SubtitleCue
from src.core.secrets import InMemorySecretBackend, SecretStore
from src.subtitles.formatter import export_project_subtitles
from src.ui.widgets.editor_workspace import EditorWorkspace
from src.ui.widgets.export_workspace import ExportWorkspace
from src.ui.widgets.timeline_view import compute_waveform_peaks
from src.video.coords import NormalizedRect


def _write_png(path: Path, w: int = 48, h: int = 48) -> None:
    raw = b"".join(b"\x00" + (b"\xef\x44\x44\xff" * w) for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def test_editor_workspace_drag_drop_normalized_coords_and_undo_redo(
    qtbot: QtBot,
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=SecretStore(backend=InMemorySecretBackend()),
        probe_hardware=False,
    )
    project, project_dir = container.create_project("Editor Undo Test", aspect_ratio="16:9")
    project.timeline.duration_ms = 10_000
    narr_path = project_dir / "work" / "narration.wav"
    narr_path.write_bytes(make_wav_bytes(duration_sec=1.0, sample_rate=48000))
    assert len(compute_waveform_peaks(narr_path, num_buckets=32)) == 32

    logo_src = tmp_path / "brand_logo.png"
    bg_src = tmp_path / "bg_forest.png"
    bgm_src = tmp_path / "ambient.wav"
    _write_png(logo_src)
    _write_png(bg_src, w=64, h=36)
    bgm_src.write_bytes(make_wav_bytes(duration_sec=1.0, sample_rate=48000))

    ws = EditorWorkspace(container)
    qtbot.addWidget(ws)

    # Drop background image, PNG watermark, text banner, and BGM clip.
    ws.add_background_file(bg_src)
    ov = ws.add_image_overlay(logo_src, x=0.80, y=0.05, w=0.14, h=0.14)
    assert ov is not None
    ws.add_text_overlay("Chương 01")
    ws.add_bgm_file(bgm_src)

    assert len(project.timeline.video_clips) == 1
    assert len(project.timeline.overlays) == 2
    assert len(project.timeline.bgm_clips) == 1
    assert len(ws.canvas_view._overlay_items[ov.id]._handle_rects()) == 8

    # Switching to 9:16 updates scene rect and preserves normalized overlay coords.
    project.set_aspect_ratio("9:16")
    ws.load_from_project()
    assert int(ws.canvas_view._scene.sceneRect().width()) == 1080
    assert int(ws.canvas_view._scene.sceneRect().height()) == 1920
    project.set_aspect_ratio("16:9")
    ws.load_from_project()

    # Commit normalized geometry move/resize via Canvas signal -> verify Undo/Redo parity!
    old_norm = NormalizedRect(x=ov.x, y=ov.y, w=ov.w, h=ov.h)
    new_norm = NormalizedRect(x=0.10, y=0.72, w=0.22, h=0.18)
    ws._on_overlay_geometry_committed(ov.id, old_norm, new_norm)
    assert (ov.x, ov.y, ov.w, ov.h) == (0.10, 0.72, 0.22, 0.18)

    ws.undo_stack.undo()
    assert (ov.x, ov.y, ov.w, ov.h) == (old_norm.x, old_norm.y, old_norm.w, old_norm.h)

    ws.undo_stack.redo()
    assert (ov.x, ov.y, ov.w, ov.h) == (0.10, 0.72, 0.22, 0.18)

    # Subtitle Y drag + undo/redo
    orig_y = project.subtitle_config.position_y_ratio
    ws._on_subtitle_y_committed(orig_y, 0.75)
    assert project.subtitle_config.position_y_ratio == 0.75
    ws.undo_stack.undo()
    assert project.subtitle_config.position_y_ratio == orig_y

    # Timeline split at playhead 5000ms + zoom
    ws.seek_playhead(5000)
    ws.split_selected_video_clip()
    assert len(project.timeline.video_clips) == 2
    assert project.timeline.video_clips[0].end_ms == 5000
    assert project.timeline.video_clips[1].start_ms == 5000

    prev_zoom = ws.timeline_view.px_per_sec
    ws.timeline_view.zoom_in()
    assert ws.timeline_view.px_per_sec > prev_zoom

    # Persist project.json and verify normalized coords survive round-trip.
    container.save_current_project()
    reloaded, _ = container.project_store.load_project(project_dir)
    reloaded_ov = next(o for o in reloaded.timeline.overlays if o.id == ov.id)
    assert reloaded_ov.x == 0.10
    assert reloaded_ov.y == 0.72
    container.shutdown()


def test_export_workspace_renders_real_short_video_with_srt_companion(
    qtbot: QtBot,
    tmp_path: Path,
    make_wav_bytes: Callable[..., bytes],
) -> None:
    ff, fp = resolve_ffmpeg_paths()
    container = AppContainer.create_default(
        base_dir=tmp_path,
        secret_store=SecretStore(backend=InMemorySecretBackend()),
        probe_hardware=False,
    )
    container.hardware.ffmpeg_path = ff
    container.hardware.ffprobe_path = fp
    container.hardware.ffmpeg_ok = bool(ff and fp)

    project, project_dir = container.create_project("Export UI Smoke", aspect_ratio="16:9")
    project.timeline.duration_ms = 1500
    project.export_preset.codec = "libx264"
    project.export_preset.preset = "ultrafast"
    (project_dir / "work" / "narration.wav").write_bytes(
        make_wav_bytes(duration_sec=1.5, sample_rate=48000)
    )
    export_project_subtitles(
        project,
        project_dir,
        [SubtitleCue(index=1, start_ms=100, end_ms=1300, text="Xuất video thành công.")],
    )

    ws = ExportWorkspace(container)
    qtbot.addWidget(ws)
    assert "Sẵn sàng" in ws._chk_narr_pill.text()
    assert "Sẵn sàng" in ws._chk_sub_pill.text()

    if ff and fp:
        ws.start_export()
        qtbot.waitUntil(lambda: not ws._running, timeout=20_000)
        out_mp4 = Path(ws._output_edit.text())
        assert out_mp4.is_file()
        assert out_mp4.stat().st_size > 1500
        assert out_mp4.with_suffix(".srt").is_file()
    container.shutdown()

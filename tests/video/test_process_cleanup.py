"""Process cleanup tests verifying no orphan ffmpeg.exe / child processes survive cancel."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from src.core.config import resolve_ffmpeg_paths
from src.core.models import Project
from src.video.encoder import (
    RenderCancelledError,
    VideoEncoder,
    terminate_ffmpeg_process,
)
from src.video.filtergraph import RenderSpec


def test_terminate_ffmpeg_process_kills_stubborn_child_cleanly() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.poll() is None
    terminate_ffmpeg_process(proc, grace_sec=0.2)
    assert proc.poll() is not None


def test_video_encoder_cancel_stops_real_ffmpeg_and_cleans_partial_output(tmp_path: Path) -> None:
    ffmpeg_path, _ = resolve_ffmpeg_paths()
    if not ffmpeg_path:
        pytest.skip("FFmpeg not found on machine")

    project = Project(name="Cancel Test")
    out_mp4 = tmp_path / "cancelled.mp4"
    # Long 120s synthetic CPU encode that we cancel after 350ms.
    spec = RenderSpec(
        project=project,
        project_dir=tmp_path,
        output_path=out_mp4,
        width=640,
        height=360,
        fps=30,
        codec="libx264",
        preset="medium",
        duration_sec=120.0,
        include_subtitles=False,
    )
    cancel_evt = threading.Event()

    def _trigger_cancel() -> None:
        time.sleep(0.35)
        cancel_evt.set()

    timer_thread = threading.Thread(target=_trigger_cancel, daemon=True)
    timer_thread.start()

    encoder = VideoEncoder(ffmpeg_path=ffmpeg_path)
    with pytest.raises(RenderCancelledError):
        encoder.render(spec, cancel_check=cancel_evt.is_set, allow_cpu_fallback=False)

    timer_thread.join(timeout=2.0)
    assert not encoder._active_procs
    assert not out_mp4.exists()


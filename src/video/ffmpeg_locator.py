"""FFmpeg & FFprobe discovery and live encoder capability probing (NVENC / x264 / libass)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from pydantic import BaseModel

from src.core.config import KNOWN_FFMPEG_CANDIDATES, resolve_ffmpeg_paths

logger = logging.getLogger("audio_story_studio.video.ffmpeg_locator")


class FFmpegCapabilities(BaseModel):
    """Verified FFmpeg installation and encoder support on the current machine."""

    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    version_line: str = ""
    has_nvenc: bool = False
    has_libx264: bool = False
    has_libass: bool = False

    @property
    def is_ready(self) -> bool:
        return bool(self.ffmpeg_path and self.ffprobe_path)


def _test_nvenc_runtime(ffmpeg_path: str, timeout_sec: float = 5.0) -> bool:
    """Run a tiny 1-frame null encode to verify RTX NVENC actually works with current driver."""
    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1:r=10",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("NVENC runtime smoke probe failed (%s); will fall back to libx264.", exc)
        return False


def probe_ffmpeg_capabilities(
    configured_ffmpeg: str = "",
    configured_ffprobe: str = "",
    *,
    extra_candidates: tuple[Path, ...] = KNOWN_FFMPEG_CANDIDATES,
    verify_nvenc_runtime: bool = True,
) -> FFmpegCapabilities:
    """Locate FFmpeg/FFprobe and inspect libass, libx264, and h264_nvenc support."""
    ffmpeg_path, ffprobe_path = resolve_ffmpeg_paths(
        configured_ffmpeg=configured_ffmpeg,
        configured_ffprobe=configured_ffprobe,
        extra_candidates=extra_candidates,
    )
    if not ffmpeg_path:
        return FFmpegCapabilities(ffmpeg_path=None, ffprobe_path=ffprobe_path)

    version_line = ""
    has_libass = False
    has_libx264 = False
    has_nvenc = False

    try:
        ver_proc = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if ver_proc.returncode == 0 and ver_proc.stdout:
            lines = ver_proc.stdout.splitlines()
            version_line = lines[0].strip() if lines else ""
            full_out = ver_proc.stdout
            has_libass = "--enable-libass" in full_out
            has_libx264 = "--enable-libx264" in full_out
            nvenc_compiled = "--enable-nvenc" in full_out
            has_nvenc = (
                _test_nvenc_runtime(ffmpeg_path) if (nvenc_compiled and verify_nvenc_runtime) else nvenc_compiled
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Failed to inspect FFmpeg version at %s: %s", ffmpeg_path, exc)

    return FFmpegCapabilities(
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        version_line=version_line,
        has_nvenc=has_nvenc,
        has_libx264=has_libx264,
        has_libass=has_libass,
    )


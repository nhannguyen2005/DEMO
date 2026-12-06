"""Media metadata inspection via ffprobe returning validated Pydantic v2 models."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"})


class MediaInfo(BaseModel):
    """Structured ffprobe metadata for a video, image, or audio file."""

    model_config = ConfigDict(frozen=True)

    path: Path
    duration_ms: int = Field(default=0, ge=0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0.0)
    has_video: bool = False
    has_audio: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    is_image: bool = False


def parse_rational_fps(raw: str | None) -> float:
    """Parse ffprobe rational frame-rate string like '30000/1001' into float."""
    if not raw or raw in {"0/0", "N/A"}:
        return 0.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return round(num / den, 3) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(raw), 3)
    except ValueError:
        return 0.0


def probe_media(media_path: Path, ffprobe_path: str, *, timeout_sec: float = 15.0) -> MediaInfo:
    """Inspect duration, resolution, fps, and codecs of a media file using ffprobe."""
    if not media_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp media: {media_path}")
    if not ffprobe_path:
        raise RuntimeError("Thiếu đường dẫn ffprobe để đọc thông tin media.")

    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe lỗi khi đọc {media_path.name}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    width = 0
    height = 0
    fps = 0.0
    has_video = False
    has_audio = False
    video_codec = ""
    audio_codec = ""

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and not has_video:
            has_video = True
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            fps = parse_rational_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
            video_codec = str(stream.get("codec_name") or "")
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            audio_codec = str(stream.get("codec_name") or "")

    is_image = media_path.suffix.lower() in IMAGE_EXTENSIONS
    dur_raw = fmt.get("duration")
    try:
        duration_ms = 0 if is_image else max(0, int(round(float(dur_raw) * 1000.0)))
    except (TypeError, ValueError):
        duration_ms = 0

    return MediaInfo(
        path=media_path,
        duration_ms=duration_ms,
        width=width,
        height=height,
        fps=0.0 if is_image else fps,
        has_video=has_video,
        has_audio=has_audio,
        video_codec=video_codec,
        audio_codec=audio_codec,
        is_image=is_image,
    )


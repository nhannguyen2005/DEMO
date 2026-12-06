"""Single source of truth for normalized [0..1] <-> pixel geometry and FFmpeg filter escaping."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.core.models import AspectRatio


class PixelRect(BaseModel):
    """Concrete pixel geometry derived from normalized coordinates for a target canvas."""

    model_config = ConfigDict(frozen=True)

    x: int
    y: int
    width: int = Field(ge=2)
    height: int = Field(ge=2)


class NormalizedRect(BaseModel):
    """Resolution-independent [0..1] overlay geometry stored in project.json."""

    model_config = ConfigDict(frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)


def normalized_to_pixels(
    x: float,
    y: float,
    w: float,
    h: float,
    canvas_width: int,
    canvas_height: int,
) -> PixelRect:
    """Convert normalized [0..1] overlay geometry into pixel coords for Qt Canvas and FFmpeg."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError(f"Canvas dimensions must be positive (got {canvas_width}x{canvas_height}).")

    clamped_x = max(0.0, min(1.0, float(x)))
    clamped_y = max(0.0, min(1.0, float(y)))
    clamped_w = max(0.001, min(1.0, float(w)))
    clamped_h = max(0.001, min(1.0, float(h)))

    px = int(round(clamped_x * canvas_width))
    py = int(round(clamped_y * canvas_height))
    pw = max(2, int(round(clamped_w * canvas_width)))
    ph = max(2, int(round(clamped_h * canvas_height)))

    # Clamp dimensions so overlay never overflows canvas bounds unexpectedly.
    pw = min(pw, canvas_width)
    ph = min(ph, canvas_height)
    px = max(0, min(px, canvas_width - 2))
    py = max(0, min(py, canvas_height - 2))
    return PixelRect(x=px, y=py, width=pw, height=ph)


def pixels_to_normalized(
    x: float,
    y: float,
    width: float,
    height: float,
    canvas_width: int,
    canvas_height: int,
) -> NormalizedRect:
    """Inverse transform from Qt QGraphicsItem pixel coordinates back to normalized [0..1]."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError(f"Canvas dimensions must be positive (got {canvas_width}x{canvas_height}).")

    nx = max(0.0, min(1.0, float(x) / canvas_width))
    ny = max(0.0, min(1.0, float(y) / canvas_height))
    nw = max(0.005, min(1.0, float(width) / canvas_width))
    nh = max(0.005, min(1.0, float(height) / canvas_height))
    return NormalizedRect(
        x=round(nx, 6),
        y=round(ny, 6),
        w=round(nw, 6),
        h=round(nh, 6),
    )


def compute_safe_zone_rect(
    aspect_ratio: AspectRatio,
    canvas_width: int,
    canvas_height: int,
) -> PixelRect:
    """Return UI safe-zone rectangle avoiding YouTube/TikTok/Shorts HUD overlap."""
    if aspect_ratio == "9:16":
        # TikTok / Shorts: right side has engagement buttons (~16%), bottom has captions (~20%).
        return normalized_to_pixels(0.06, 0.10, 0.78, 0.70, canvas_width, canvas_height)
    # YouTube 16:9: 5% title-safe margin on all edges.
    return normalized_to_pixels(0.05, 0.05, 0.90, 0.90, canvas_width, canvas_height)


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """Escape a Windows or POSIX filesystem path for FFmpeg filter options like ass='...'.

    FFmpeg filter syntax uses ':' to separate options and '\\' as escape char; raw 'E:\\a\\b.ass'
    fails silently on Windows unless converted to forward slashes with escaped colons & quotes.
    """
    raw = str(path).replace("\\", "/")
    escaped = raw.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    escaped = escaped.replace("[", r"\[").replace("]", r"\]")
    escaped = escaped.replace(",", r"\,").replace(";", r"\;")
    return escaped


def escape_ffmpeg_drawtext(text: str) -> str:
    """Escape dynamic caption/banner strings for FFmpeg drawtext=text='...'."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\\", r"\\")
    cleaned = cleaned.replace(":", r"\:")
    cleaned = cleaned.replace("'", r"\'")
    cleaned = cleaned.replace("%", r"%%")
    return cleaned


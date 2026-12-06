"""Vietnamese-safe SRT and ASS subtitle formatters with balanced wrapping and font fallback."""

from __future__ import annotations

import os
import re
from pathlib import Path

from src.core.config import atomic_write_text
from src.core.models import Project, Resolution, SubtitleConfig, SubtitleCue
from src.subtitles.models import SubtitleExportResult

VIETNAMESE_FONT_FALLBACKS: tuple[str, ...] = (
    "Be Vietnam Pro",
    "Roboto",
    "Montserrat",
    "Noto Sans",
    "Segoe UI",
    "Arial",
    "Tahoma",
)


def format_srt_timestamp(ms: int) -> str:
    """Format milliseconds into SRT timestamp HH:MM:SS,mmm."""
    clamped = max(0, int(ms))
    hours, rem = divmod(clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_ass_timestamp(ms: int) -> str:
    """Format milliseconds into ASS timestamp H:MM:SS.cc (centiseconds)."""
    clamped = max(0, int(ms))
    centis_total = int(round(clamped / 10.0))
    hours, rem = divmod(centis_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    seconds, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centis:02d}"


def hex_to_ass_color(hex_rgb: str, *, opacity: float = 1.0) -> str:
    """Convert #RRGGBB + opacity [0..1] into ASS &HAABBGGRR format.

    Note: ASS uses BGR byte order and inverted alpha (00 = opaque, FF = transparent).
    """
    cleaned = hex_rgb.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex RGB color, got: {hex_rgb!r}")
    rr = cleaned[0:2].upper()
    gg = cleaned[2:4].upper()
    bb = cleaned[4:6].upper()
    clamped_op = max(0.0, min(1.0, float(opacity)))
    alpha_byte = int(round((1.0 - clamped_op) * 255))
    return f"&H{alpha_byte:02X}{bb}{gg}{rr}"


def resolve_vietnamese_font(
    requested_font: str,
    *,
    font_dirs: tuple[Path, ...] | None = None,
) -> tuple[str, bool]:
    """Check if requested font exists in Windows Fonts dirs; fallback to Vietnamese-safe font."""
    req = requested_font.strip() or "Segoe UI"
    if font_dirs is None:
        dirs: list[Path] = [Path(r"C:\Windows\Fonts")]
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")
        search_dirs = tuple(d for d in dirs if d.is_dir())
    else:
        search_dirs = tuple(d for d in font_dirs if d.is_dir())

    if not search_dirs:
        return req, False

    installed_stems: set[str] = set()
    for directory in search_dirs:
        for entry in directory.iterdir():
            if entry.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                installed_stems.add(re.sub(r"[^a-z0-9]", "", entry.stem.lower()))

    def _has_font(name: str) -> bool:
        token = re.sub(r"[^a-z0-9]", "", name.lower())
        if not token:
            return False
        if token in installed_stems:
            return True
        return any(stem.startswith(token) for stem in installed_stems)

    if _has_font(req):
        return req, False

    for fallback in VIETNAMESE_FONT_FALLBACKS:
        if _has_font(fallback):
            return fallback, True

    return "Arial", True


def wrap_subtitle_lines(
    text: str,
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> list[str]:
    """Wrap Vietnamese subtitle text cleanly on word boundaries with visual line balancing."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars_per_line or max_lines <= 1:
        return [cleaned]

    words = cleaned.split(" ")
    if len(words) == 1:
        return [cleaned]

    # When 2 lines suffice, choose the split point that balances line lengths best.
    if max_lines == 2 and len(cleaned) <= max_chars_per_line * 2:
        best_split: tuple[int, str, str] | None = None
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            if len(left) <= max_chars_per_line and len(right) <= max_chars_per_line:
                imbalance = abs(len(left) - len(right))
                if best_split is None or imbalance < best_split[0]:
                    best_split = (imbalance, left, right)
        if best_split is not None:
            return [best_split[1], best_split[2]]

    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars_per_line or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    if len(lines) > max_lines:
        head = lines[: max_lines - 1]
        tail = " ".join(lines[max_lines - 1 :])
        return [*head, tail]
    return lines


def _escape_ass_text(text: str) -> str:
    # Escape curly braces and backslashes that libass treats as override tags.
    safe = text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
    return safe


def _format_karaoke_ass_text(cue: SubtitleCue, max_chars_per_line: int, max_lines: int) -> str:
    """Emit ASS {\\kf<cs>} progressive karaoke tags aligned with wrapped Vietnamese lines."""
    if not cue.words:
        lines = wrap_subtitle_lines(
            cue.text, max_chars_per_line=max_chars_per_line, max_lines=max_lines
        )
        return r"\N".join(_escape_ass_text(line) for line in lines)

    # Determine wrap breakpoints by word index from the balanced wrapped text.
    wrapped_lines = wrap_subtitle_lines(
        " ".join(w.word.strip() for w in cue.words if w.word.strip()),
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
    )
    line_word_counts = [len(line.split(" ")) for line in wrapped_lines]
    valid_words = [w for w in cue.words if w.word.strip()]

    ass_lines: list[str] = []
    cursor = 0
    for count in line_word_counts:
        slice_words = valid_words[cursor : cursor + count]
        cursor += count
        parts: list[str] = []
        for idx, wt in enumerate(slice_words):
            dur_cs = max(1, int(round(max(10, wt.end_ms - wt.start_ms) / 10.0)))
            prefix = " " if idx > 0 else ""
            parts.append(f"{prefix}{{\\kf{dur_cs}}}{_escape_ass_text(wt.word.strip())}")
        if parts:
            ass_lines.append("".join(parts))

    if cursor < len(valid_words):
        tail_parts = []
        for wt in valid_words[cursor:]:
            dur_cs = max(1, int(round(max(10, wt.end_ms - wt.start_ms) / 10.0)))
            tail_parts.append(f" {{\\kf{dur_cs}}}{_escape_ass_text(wt.word.strip())}")
        if ass_lines:
            ass_lines[-1] += "".join(tail_parts)
        else:
            ass_lines.append("".join(tail_parts).strip())

    return r"\N".join(ass_lines)


def format_srt(
    cues: list[SubtitleCue],
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> str:
    """Render SubtitleCue list into UTF-8 SubRip (.srt) text."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines = wrap_subtitle_lines(
            cue.text, max_chars_per_line=max_chars_per_line, max_lines=max_lines
        )
        if not lines:
            continue
        start = format_srt_timestamp(cue.start_ms)
        end = format_srt_timestamp(cue.end_ms)
        blocks.append(f"{idx}\n{start} --> {end}\n" + "\n".join(lines))
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def format_ass(
    cues: list[SubtitleCue],
    config: SubtitleConfig,
    resolution: Resolution,
    *,
    resolved_font: str | None = None,
) -> str:
    """Render SubtitleCue list into UTF-8 Advanced SubStation Alpha (.ass) for FFmpeg libass."""
    font_name = resolved_font or config.font_family
    font_size_px = max(16, int(round(resolution.height * config.font_size_ratio)))
    margin_v = max(12, int(round(resolution.height * (1.0 - config.position_y_ratio))))
    margin_lr = max(24, int(round(resolution.width * 0.05)))

    if config.highlight_active_word:
        primary_col = hex_to_ass_color(config.highlight_color, opacity=1.0)
        secondary_col = hex_to_ass_color(config.primary_color, opacity=1.0)
    else:
        primary_col = hex_to_ass_color(config.primary_color, opacity=1.0)
        secondary_col = primary_col

    outline_col = hex_to_ass_color(config.outline_color, opacity=1.0)
    if config.bg_box_opacity > 0.0:
        border_style = 3  # Opaque/translucent box behind text
        back_col = hex_to_ass_color("#000000", opacity=config.bg_box_opacity)
        outline_for_style = max(4, config.outline_width + 2)
        shadow_depth = 0
    else:
        border_style = 1  # Crisp outline + drop shadow
        back_col = hex_to_ass_color("#000000", opacity=0.65)
        outline_for_style = config.outline_width
        shadow_depth = 2 if config.outline_width > 0 else 0

    header = [
        "[Script Info]",
        "Title: Audio Story Studio Subtitles",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {resolution.width}",
        f"PlayResY: {resolution.height}",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Default,{font_name},{font_size_px},{primary_col},{secondary_col},"
            f"{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},"
            f"{outline_for_style},{shadow_depth},2,{margin_lr},{margin_lr},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for cue in cues:
        start = format_ass_timestamp(cue.start_ms)
        end = format_ass_timestamp(cue.end_ms)
        if config.highlight_active_word and cue.words:
            text_body = _format_karaoke_ass_text(
                cue,
                max_chars_per_line=config.max_chars_per_line,
                max_lines=config.max_lines,
            )
        else:
            lines = wrap_subtitle_lines(
                cue.text,
                max_chars_per_line=config.max_chars_per_line,
                max_lines=config.max_lines,
            )
            if not lines:
                continue
            text_body = r"\N".join(_escape_ass_text(line) for line in lines)
        events.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text_body}")

    return "\n".join(header + events) + "\n"


def export_project_subtitles(
    project: Project,
    project_dir: Path,
    cues: list[SubtitleCue],
    *,
    source_used: str = "auto_timing",
    font_dirs: tuple[Path, ...] | None = None,
) -> SubtitleExportResult:
    """Persist UTF-8 work/subtitles.srt and work/subtitles.ass and sync project.subtitle_config."""
    work_dir = project_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    srt_path = work_dir / "subtitles.srt"
    ass_path = work_dir / "subtitles.ass"

    resolved_font, fallback_used = resolve_vietnamese_font(
        project.subtitle_config.font_family,
        font_dirs=font_dirs,
    )

    srt_content = format_srt(
        cues,
        max_chars_per_line=project.subtitle_config.max_chars_per_line,
        max_lines=project.subtitle_config.max_lines,
    )
    ass_content = format_ass(
        cues,
        project.subtitle_config,
        project.resolution,
        resolved_font=resolved_font,
    )

    atomic_write_text(srt_path, srt_content, encoding="utf-8")
    atomic_write_text(ass_path, ass_content, encoding="utf-8")
    project.subtitle_config.cues = list(cues)

    return SubtitleExportResult(
        srt_path=srt_path,
        ass_path=ass_path,
        cue_count=len(cues),
        source_used=source_used,
        font_resolved=resolved_font,
        font_fallback_used=fallback_used,
    )


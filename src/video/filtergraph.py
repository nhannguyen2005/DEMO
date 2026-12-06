"""Pure deterministic FFmpeg filter_complex and CLI argument builder (WYSIWYG parity)."""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.core.models import OverlayItem, Project, VideoClip, VideoCodec
from src.video.coords import (
    escape_ffmpeg_drawtext,
    escape_ffmpeg_filter_path,
    normalized_to_pixels,
)
from src.video.prober import IMAGE_EXTENSIONS


class RenderSpec(BaseModel):
    """Fully resolved parameters for a full export or Quick Preview FFmpeg render."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project: Project
    project_dir: Path
    output_path: Path
    width: int = Field(ge=160, le=7680)
    height: int = Field(ge=160, le=7680)
    fps: int = Field(default=30, ge=1, le=120)
    codec: VideoCodec = "h264_nvenc"
    preset: str = "p4"
    cq_or_crf: int = Field(default=21, ge=10, le=45)
    audio_bitrate: str = "192k"
    start_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float | None = Field(default=None, gt=0.0)
    include_subtitles: bool = True
    narration_path: Path | None = None
    subtitle_ass_path: Path | None = None
    font_file_path: Path | None = None
    quick_preview: bool = False

    @classmethod
    def from_project(
        cls,
        project: Project,
        project_dir: Path,
        output_path: Path,
        *,
        codec_override: VideoCodec | None = None,
        start_sec: float = 0.0,
        duration_sec: float | None = None,
        quick_preview: bool = False,
        subtitle_ass_path: Path | None = None,
    ) -> RenderSpec:
        width = project.resolution.width
        height = project.resolution.height
        preset = project.export_preset.preset
        codec = codec_override or project.export_preset.codec

        if quick_preview:
            # Downscale preview cleanly to <=720p while strictly preserving aspect ratio.
            if project.aspect_ratio == "9:16":
                width, height = 720, 1280
            else:
                width, height = 1280, 720
            preset = "p1" if "nvenc" in codec else "ultrafast"

        narration = project_dir / "work" / "narration.wav"
        default_ass = project_dir / "work" / "subtitles.ass"
        resolved_ass = subtitle_ass_path if subtitle_ass_path is not None else (
            default_ass if default_ass.is_file() else None
        )

        total_dur_sec = duration_sec
        if total_dur_sec is None and project.timeline.duration_ms > 0:
            total_dur_sec = max(0.5, (project.timeline.duration_ms / 1000.0) - start_sec)

        return cls(
            project=project,
            project_dir=project_dir,
            output_path=output_path,
            width=width,
            height=height,
            fps=project.resolution.fps,
            codec=codec,
            preset=preset,
            cq_or_crf=project.export_preset.cq_or_crf,
            audio_bitrate=project.export_preset.audio_bitrate,
            start_sec=start_sec,
            duration_sec=total_dur_sec,
            include_subtitles=project.subtitle_config.enabled,
            narration_path=narration if narration.is_file() else None,
            subtitle_ass_path=resolved_ass,
            quick_preview=quick_preview,
        )


def _resolve_asset(project_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (project_dir / path)


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _fit_filter_expr(
    in_label: str,
    out_label: str,
    *,
    width: int,
    height: int,
    fps: int,
    fit_mode: str,
    prefix_tag: str,
) -> str:
    if fit_mode == "contain_blur":
        bg_r = f"{prefix_tag}_bgr"
        fg_r = f"{prefix_tag}_fgr"
        bg_b = f"{prefix_tag}_bgb"
        fg_f = f"{prefix_tag}_fgf"
        return (
            f"[{in_label}]split=2[{bg_r}][{fg_r}];"
            f"[{bg_r}]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=20:5[{bg_b}];"
            f"[{fg_r}]scale={width}:{height}:force_original_aspect_ratio=decrease[{fg_f}];"
            f"[{bg_b}][{fg_f}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={fps}[{out_label}]"
        )
    if fit_mode == "contain_black":
        return (
            f"[{in_label}]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps}[{out_label}]"
        )
    # Default: cover (crop-fill)
    return (
        f"[{in_label}]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps}[{out_label}]"
    )


def _enable_expr(ov: OverlayItem, start_sec: float) -> str:
    if ov.pin_full_duration or (ov.start_ms == 0 and ov.end_ms == 0):
        return ""
    s = max(0.0, (ov.start_ms / 1000.0) - start_sec)
    if ov.end_ms > ov.start_ms:
        e = max(s, (ov.end_ms / 1000.0) - start_sec)
        return f":enable='between(t,{s:.3f},{e:.3f})'"
    return f":enable='gte(t,{s:.3f})'"


def _build_video_base_chain(
    spec: RenderSpec,
    clips: list[VideoClip],
    input_args: list[str],
    filter_parts: list[str],
    next_input_idx: int,
) -> tuple[str, int]:
    w, h, fps = spec.width, spec.height, spec.fps
    valid_clips = [c for c in clips if c.source_path.strip()]

    if not valid_clips:
        dur = spec.duration_sec or 5.0
        input_args.extend(["-f", "lavfi", "-i", f"color=c=#111318:s={w}x{h}:r={fps}:d={dur:.3f}"])
        filter_parts.append(f"[{next_input_idx}:v]setsar=1,format=yuv420p[vbase]")
        return "vbase", next_input_idx + 1

    if len(valid_clips) == 1:
        clip = valid_clips[0]
        src = _resolve_asset(spec.project_dir, clip.source_path)
        idx = next_input_idx
        if _is_image_file(src):
            input_args.extend(["-loop", "1", "-framerate", str(fps), "-i", str(src)])
            if clip.ken_burns:
                total_frames = max(fps, int(round((spec.duration_sec or 10.0) * fps)))
                pre_w = int(round(w * 1.15))
                filter_parts.append(
                    f"[{idx}:v]scale={pre_w}:-2,"
                    f"zoompan=z='min(zoom+0.0005,1.12)':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={total_frames}:s={w}x{h}:fps={fps},setsar=1[vbase]"
                )
            else:
                filter_parts.append(
                    _fit_filter_expr(
                        f"{idx}:v",
                        "vbase",
                        width=w,
                        height=h,
                        fps=fps,
                        fit_mode=clip.fit_mode,
                        prefix_tag="v0",
                    )
                )
        else:
            if clip.loop_to_fill:
                input_args.extend(["-stream_loop", "-1"])
            if clip.trim_in_ms > 0:
                input_args.extend(["-ss", f"{clip.trim_in_ms / 1000.0:.3f}"])
            input_args.extend(["-i", str(src)])
            filter_parts.append(
                _fit_filter_expr(
                    f"{idx}:v",
                    "vbase",
                    width=w,
                    height=h,
                    fps=fps,
                    fit_mode=clip.fit_mode,
                    prefix_tag="v0",
                )
            )
        return "vbase", next_input_idx + 1

    # Multi-clip video/image sequence concatenated cleanly.
    concat_labels: list[str] = []
    idx = next_input_idx
    for clip_i, clip in enumerate(valid_clips):
        src = _resolve_asset(spec.project_dir, clip.source_path)
        clip_dur_sec = (
            max(0.2, (clip.end_ms - clip.start_ms) / 1000.0)
            if clip.end_ms > clip.start_ms
            else 5.0
        )
        if _is_image_file(src):
            input_args.extend(
                ["-loop", "1", "-framerate", str(fps), "-t", f"{clip_dur_sec:.3f}", "-i", str(src)]
            )
        else:
            if clip.loop_to_fill:
                input_args.extend(["-stream_loop", "-1"])
            if clip.trim_in_ms > 0:
                input_args.extend(["-ss", f"{clip.trim_in_ms / 1000.0:.3f}"])
            input_args.extend(["-t", f"{clip_dur_sec:.3f}", "-i", str(src)])

        out_lbl = f"vc{clip_i}"
        filter_parts.append(
            _fit_filter_expr(
                f"{idx}:v",
                out_lbl,
                width=w,
                height=h,
                fps=fps,
                fit_mode=clip.fit_mode,
                prefix_tag=f"v{clip_i}",
            )
        )
        concat_labels.append(f"[{out_lbl}]")
        idx += 1

    filter_parts.append(
        f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=1:a=0[vbase]"
    )
    return "vbase", idx


def build_ffmpeg_command(
    spec: RenderSpec,
    *,
    ffmpeg_path: str = "ffmpeg",
) -> list[str]:
    """Build a complete, deterministic FFmpeg CLI argument list from a RenderSpec."""
    input_args: list[str] = []
    filter_parts: list[str] = []
    next_idx = 0

    # 1. Background visual track (V1)
    v_cur, next_idx = _build_video_base_chain(
        spec,
        spec.project.timeline.video_clips,
        input_args,
        filter_parts,
        next_idx,
    )

    # 2. Overlays: Logos, Watermarks, and Text Banners (sorted by z_index)
    overlays = sorted(spec.project.timeline.overlays, key=lambda o: o.z_index)
    for ov_i, ov in enumerate(overlays):
        rect = normalized_to_pixels(ov.x, ov.y, ov.w, ov.h, spec.width, spec.height)
        enable = _enable_expr(ov, spec.start_sec)
        next_v = f"vov{ov_i}"

        if ov.kind == "image" and ov.source_path.strip():
            ov_path = _resolve_asset(spec.project_dir, ov.source_path)
            ov_in = next_idx
            next_idx += 1
            input_args.extend(["-i", str(ov_path)])

            ov_tag = f"ovimg{ov_i}"
            chain = [
                f"scale={rect.width}:{rect.height}:force_original_aspect_ratio=decrease",
                "format=rgba",
            ]
            if ov.opacity < 0.999:
                chain.append(f"colorchannelmixer=aa={ov.opacity:.3f}")
            if abs(ov.rotation_deg) > 0.01:
                rad = math.radians(ov.rotation_deg)
                chain.append(f"rotate={rad:.6f}:c=none:ow=rotw(iw):oh=roth(ih)")

            filter_parts.append(f"[{ov_in}:v]{','.join(chain)}[{ov_tag}]")
            filter_parts.append(
                f"[{v_cur}][{ov_tag}]overlay=x={rect.x}:y={rect.y}:shortest=0{enable}[{next_v}]"
            )
            v_cur = next_v

        elif ov.kind == "text" and ov.text.strip():
            font_px = max(14, int(round(rect.height * 0.72)))
            escaped_txt = escape_ffmpeg_drawtext(ov.text)
            font_opt = ""
            if spec.font_file_path is not None:
                font_opt = f":fontfile='{escape_ffmpeg_filter_path(spec.font_file_path)}'"
            filter_parts.append(
                f"[{v_cur}]drawtext=text='{escaped_txt}':x={rect.x}:y={rect.y}"
                f":fontsize={font_px}:fontcolor={ov.text_color}@{ov.opacity:.2f}"
                f"{font_opt}{enable}[{next_v}]"
            )
            v_cur = next_v

    # 3. Burn-in Vietnamese ASS Subtitles
    if (
        spec.include_subtitles
        and spec.project.subtitle_config.enabled
        and spec.subtitle_ass_path is not None
    ):
        escaped_ass = escape_ffmpeg_filter_path(spec.subtitle_ass_path)
        filter_parts.append(f"[{v_cur}]ass='{escaped_ass}'[vsub]")
        v_cur = "vsub"

    filter_parts.append(f"[{v_cur}]format=yuv420p[vout]")

    # 4. Audio Mixing: Narration (A1) + optional BGM with Auto-Ducking (A2)
    has_audio = False
    narr_idx: int | None = None
    if spec.narration_path is not None:
        if spec.start_sec > 0.0:
            input_args.extend(["-ss", f"{spec.start_sec:.3f}"])
        if spec.duration_sec is not None:
            input_args.extend(["-t", f"{spec.duration_sec:.3f}"])
        input_args.extend(["-i", str(spec.narration_path)])
        narr_idx = next_idx
        next_idx += 1
        has_audio = True

    bgm_clips = [b for b in spec.project.timeline.bgm_clips if b.source_path.strip()]
    if narr_idx is not None and bgm_clips:
        bgm = bgm_clips[0]
        bgm_path = _resolve_asset(spec.project_dir, bgm.source_path)
        if bgm.loop_to_fill:
            input_args.extend(["-stream_loop", "-1"])
        if spec.start_sec > 0.0:
            input_args.extend(["-ss", f"{spec.start_sec:.3f}"])
        input_args.extend(["-i", str(bgm_path)])
        bgm_idx = next_idx
        next_idx += 1

        bgm_filters = ["aresample=48000", f"volume={bgm.volume:.3f}"]
        if bgm.fade_in_ms > 0 and spec.start_sec == 0.0:
            bgm_filters.append(f"afade=t=in:st=0:d={bgm.fade_in_ms / 1000.0:.3f}")
        if bgm.fade_out_ms > 0 and spec.duration_sec is not None:
            fade_d = min(bgm.fade_out_ms / 1000.0, spec.duration_sec * 0.5)
            fade_st = max(0.0, spec.duration_sec - fade_d)
            bgm_filters.append(f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}")
        filter_parts.append(f"[{bgm_idx}:a]{','.join(bgm_filters)}[bgm_shaped]")

        if bgm.auto_ducking:
            filter_parts.append(f"[{narr_idx}:a]aresample=48000,asplit=2[narr_mix][narr_sc]")
            filter_parts.append(
                "[bgm_shaped][narr_sc]sidechaincompress="
                "threshold=0.03:ratio=6:attack=50:release=400[bgm_ducked]"
            )
            filter_parts.append(
                "[narr_mix][bgm_ducked]amix=inputs=2:duration=first:"
                "dropout_transition=0:normalize=0[aout]"
            )
        else:
            filter_parts.append(f"[{narr_idx}:a]aresample=48000[narr_mix]")
            filter_parts.append(
                "[narr_mix][bgm_shaped]amix=inputs=2:duration=first:"
                "dropout_transition=0:normalize=0[aout]"
            )
    elif narr_idx is not None:
        filter_parts.append(f"[{narr_idx}:a]aresample=48000[aout]")

    # 5. Assemble final CLI command
    cmd: list[str] = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        *input_args,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[vout]",
    ]

    if has_audio:
        cmd.extend(["-map", "[aout]"])

    if spec.duration_sec is not None:
        cmd.extend(["-t", f"{spec.duration_sec:.3f}"])

    if spec.codec in {"h264_nvenc", "hevc_nvenc"}:
        nvenc_preset = spec.preset if spec.preset in {"p1", "p2", "p3", "p4", "p5", "p6", "p7"} else "p4"
        cmd.extend(
            [
                "-c:v",
                spec.codec,
                "-preset",
                nvenc_preset,
                "-rc",
                "vbr",
                "-cq",
                str(spec.cq_or_crf),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        x264_preset = (
            spec.preset
            if spec.preset in {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"}
            else "veryfast"
        )
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                x264_preset,
                "-crf",
                str(spec.cq_or_crf),
                "-pix_fmt",
                "yuv420p",
            ]
        )

    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", spec.audio_bitrate, "-ar", "48000"])

    if spec.output_path.suffix.lower() == ".mp4":
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(spec.output_path))
    return cmd


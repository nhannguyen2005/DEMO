"""Dual-tier preview backend: PyAV fast frame grabber + exact 15s FFmpeg NVENC Quick Preview."""

from __future__ import annotations

import collections
import logging
from pathlib import Path

import av
import numpy as np

from src.core.config import atomic_write_text
from src.core.gpu_lock import GpuLock
from src.core.models import Project, SubtitleCue, WordTiming
from src.subtitles.formatter import format_ass, resolve_vietnamese_font
from src.video.encoder import CancelCheck, ProgressCallback, RenderResult, VideoEncoder
from src.video.filtergraph import RenderSpec

logger = logging.getLogger("audio_story_studio.video.preview")


class VideoFrameGrabber:
    """Seeks and decodes RGB video frames via PyAV with a small bounded LRU cache."""

    def __init__(self, source_path: Path, *, max_cache_frames: int = 32) -> None:
        if not source_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp video: {source_path}")
        self._source_path = source_path
        self._max_cache = max(4, max_cache_frames)
        self._cache: collections.OrderedDict[tuple[int, int, int], np.ndarray] = (
            collections.OrderedDict()
        )
        self._container = av.open(str(source_path))
        self._video_stream = next(
            (s for s in self._container.streams if s.type == "video"),
            None,
        )
        if self._video_stream is None:
            self._container.close()
            raise ValueError(f"Tệp không có luồng video: {source_path}")

    @property
    def duration_ms(self) -> int:
        if self._container.duration is not None:
            return max(0, int(round(self._container.duration / 1000.0)))
        if self._video_stream and self._video_stream.duration and self._video_stream.time_base:
            return max(0, int(round(float(self._video_stream.duration * self._video_stream.time_base) * 1000.0)))
        return 0

    def grab_rgb(
        self,
        timestamp_ms: int,
        *,
        target_width: int = 640,
        target_height: int = 360,
        loop: bool = True,
    ) -> np.ndarray:
        """Return an RGB uint8 NumPy array (H, W, 3) for the frame nearest timestamp_ms."""
        dur = self.duration_ms
        effective_ms = max(0, int(timestamp_ms))
        if loop and dur > 0:
            effective_ms = effective_ms % dur

        # Quantize cache bucket to ~40ms (~25fps) for smooth scrubbing reuse.
        bucket_ms = (effective_ms // 40) * 40
        cache_key = (bucket_ms, target_width, target_height)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        assert self._video_stream is not None
        time_base = self._video_stream.time_base
        seek_pts = int((effective_ms / 1000.0) / float(time_base)) if time_base else 0
        try:
            self._container.seek(seek_pts, stream=self._video_stream, backward=True, any_frame=False)
        except av.AVError as exc:
            logger.warning("PyAV seek to %dms failed (%s); decoding from stream start.", effective_ms, exc)
            self._container.seek(0)

        chosen: av.VideoFrame | None = None
        for frame in self._container.decode(video=0):
            chosen = frame
            if frame.time is not None and frame.time * 1000.0 >= effective_ms:
                break

        if chosen is None:
            return np.zeros((target_height, target_width, 3), dtype=np.uint8)

        rgb = chosen.reformat(width=target_width, height=target_height, format="rgb24").to_ndarray()
        self._cache[cache_key] = rgb
        while len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)
        return rgb

    def close(self) -> None:
        self._cache.clear()
        self._container.close()

    def __enter__(self) -> VideoFrameGrabber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def slice_subtitle_cues_for_window(
    cues: list[SubtitleCue],
    *,
    window_start_ms: int,
    window_duration_ms: int,
) -> list[SubtitleCue]:
    """Shift subtitle cues by -window_start_ms and clamp to [0, window_duration_ms] for Quick Preview."""
    window_end_ms = window_start_ms + window_duration_ms
    sliced: list[SubtitleCue] = []
    for cue in cues:
        if cue.end_ms <= window_start_ms or cue.start_ms >= window_end_ms:
            continue
        new_start = max(0, cue.start_ms - window_start_ms)
        new_end = min(window_duration_ms, cue.end_ms - window_start_ms)
        if new_end <= new_start:
            continue
        shifted_words: list[WordTiming] = []
        for wt in cue.words:
            if wt.end_ms <= window_start_ms or wt.start_ms >= window_end_ms:
                continue
            ws = max(0, wt.start_ms - window_start_ms)
            we = max(ws, min(window_duration_ms, wt.end_ms - window_start_ms))
            shifted_words.append(WordTiming(word=wt.word, start_ms=ws, end_ms=we))
        sliced.append(
            SubtitleCue(
                index=len(sliced) + 1,
                start_ms=new_start,
                end_ms=new_end,
                text=cue.text,
                words=shifted_words,
            )
        )
    return sliced


def render_quick_preview(
    project: Project,
    project_dir: Path,
    *,
    ffmpeg_path: str,
    playhead_ms: int = 0,
    preview_duration_sec: float = 12.0,
    gpu_lock: GpuLock | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> RenderResult:
    """Render a fast 720p NVENC Quick Preview slice using the exact same FFmpeg filtergraph as export."""
    exports_dir = project_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    preview_out = exports_dir / "preview_clip.mp4"

    total_ms = project.timeline.duration_ms
    start_ms = max(0, int(playhead_ms))
    if total_ms > 0 and start_ms >= total_ms:
        start_ms = max(0, total_ms - int(preview_duration_sec * 1000))

    dur_sec = preview_duration_sec
    if total_ms > 0:
        remaining_sec = max(1.0, (total_ms - start_ms) / 1000.0)
        dur_sec = min(preview_duration_sec, remaining_sec)

    # Generate a time-shifted preview ASS file so burned-in subtitles stay 100% synced at t=0..dur_sec.
    preview_ass: Path | None = None
    if project.subtitle_config.enabled and project.subtitle_config.cues:
        shifted_cues = slice_subtitle_cues_for_window(
            project.subtitle_config.cues,
            window_start_ms=start_ms,
            window_duration_ms=int(round(dur_sec * 1000.0)),
        )
        if shifted_cues:
            work_dir = project_dir / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            preview_ass = work_dir / "preview_subtitles.ass"
            resolved_font, _ = resolve_vietnamese_font(project.subtitle_config.font_family)
            ass_content = format_ass(
                shifted_cues,
                project.subtitle_config,
                project.resolution,
                resolved_font=resolved_font,
            )
            atomic_write_text(preview_ass, ass_content, encoding="utf-8")

    spec = RenderSpec.from_project(
        project,
        project_dir,
        preview_out,
        start_sec=start_ms / 1000.0,
        duration_sec=dur_sec,
        quick_preview=True,
        subtitle_ass_path=preview_ass,
    )
    encoder = VideoEncoder(ffmpeg_path=ffmpeg_path, gpu_lock=gpu_lock)
    return encoder.render(spec, progress_cb=progress_cb, cancel_check=cancel_check)


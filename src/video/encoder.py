"""Managed FFmpeg video encoder with live progress, GPU lock, NVENC fallback, and clean termination."""

from __future__ import annotations

import collections
import contextlib
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.core.gpu_lock import GpuLock
from src.video.filtergraph import RenderSpec, build_ffmpeg_command

logger = logging.getLogger("audio_story_studio.video.encoder")


class RenderError(RuntimeError):
    """Raised when FFmpeg encoding fails."""


class RenderCancelledError(RenderError):
    """Raised when a user cancels an active FFmpeg render."""


@dataclass(frozen=True)
class RenderProgress:
    """Real-time progress parsed from FFmpeg '-progress pipe:1' output."""

    out_time_ms: int
    total_duration_ms: int
    percent: float
    fps: float
    speed: str
    message: str


@dataclass(frozen=True)
class RenderResult:
    """Completed video render summary and telemetry."""

    output_path: Path
    duration_ms: int
    elapsed_sec: float
    codec_used: str
    fell_back_to_cpu: bool


@dataclass(frozen=True)
class ExportEstimate:
    """Estimated output file size and render time before launching FFmpeg."""

    estimated_size_mb: float
    estimated_render_sec: float
    video_bitrate_kbps: int
    audio_bitrate_kbps: int
    summary_text: str


def _parse_audio_bitrate_kbps(raw: str) -> int:
    digits = "".join(ch for ch in raw if ch.isdigit())
    return max(64, min(512, int(digits))) if digits else 192


def _format_eta(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec < 60:
        return f"~{sec} giây"
    mins, rem = divmod(sec, 60)
    return f"~{mins} phút {rem:02d}s"


def estimate_export_metrics(
    *,
    duration_ms: int,
    width: int,
    height: int,
    fps: int,
    codec: str,
    cq_or_crf: int,
    audio_bitrate: str = "192k",
    has_nvenc: bool = True,
) -> ExportEstimate:
    """Estimate output .mp4 size (MB) and approximate render duration for audio-story videos."""
    dur_sec = max(1.0, duration_ms / 1000.0)
    audio_kbps = _parse_audio_bitrate_kbps(audio_bitrate)

    # Calibrated baseline video bitrate for 1080p@30fps ambient-loop audio stories at CQ/CRF 20: ~3200 kbps.
    pixel_scale = max(0.25, (width * height) / (1920.0 * 1080.0))
    fps_scale = max(0.5, fps / 30.0)
    # Every +6 CQ/CRF roughly halves bitrate; HEVC is ~30% smaller than H.264.
    quality_scale = 2.0 ** ((20.0 - cq_or_crf) / 6.0)
    codec_factor = 0.72 if codec == "hevc_nvenc" else 1.0

    video_kbps = int(round(max(400.0, 3200.0 * pixel_scale * (fps_scale**0.5) * quality_scale * codec_factor)))
    total_kbps = video_kbps + audio_kbps
    size_mb = round((total_kbps * dur_sec) / 8.0 / 1024.0, 2)

    # Throughput estimate (realtime multiplier): RTX 4050 NVENC runs ~8-12x realtime; CPU x264 ~1.5-2.5x.
    using_gpu = codec in {"h264_nvenc", "hevc_nvenc"} and has_nvenc
    realtime_speed = (9.5 if codec == "h264_nvenc" else 7.0) if using_gpu else 2.0
    realtime_speed = max(0.4, realtime_speed / (pixel_scale * (fps_scale**0.7)))
    render_sec = round(max(1.5, dur_sec / realtime_speed), 1)

    engine_tag = codec if using_gpu else "libx264 (CPU)"
    summary = (
        f"Ước lượng: ~{size_mb:.1f} MB ({width}×{height}@{fps}fps) · "
        f"Thời gian xuất {_format_eta(render_sec)} ({engine_tag})"
    )
    return ExportEstimate(
        estimated_size_mb=size_mb,
        estimated_render_sec=render_sec,
        video_bitrate_kbps=video_kbps,
        audio_bitrate_kbps=audio_kbps,
        summary_text=summary,
    )


ProgressCallback = Callable[[RenderProgress], None]
CancelCheck = Callable[[], bool]


def terminate_ffmpeg_process(
    proc: subprocess.Popen[str],
    *,
    grace_sec: float = 2.5,
) -> None:
    """Gracefully ask FFmpeg to quit ('q'), then terminate/kill so no orphan ffmpeg.exe survives."""
    try:
        if proc.poll() is None and proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.write("q\n")
                proc.stdin.flush()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=grace_sec)

        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.5)

        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1.5)
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


def _parse_out_time_ms(key: str, value: str) -> int | None:
    if key in {"out_time_us", "out_time_ms"}:
        # Note: FFmpeg confusingly emits microseconds under BOTH out_time_us and out_time_ms!
        try:
            micros = int(value)
            return max(0, micros // 1000)
        except ValueError:
            return None
    return None


class VideoEncoder:
    """Executes FFmpeg renders with GPU serialization, live progress, and automatic CPU fallback."""

    def __init__(
        self,
        ffmpeg_path: str,
        *,
        gpu_lock: GpuLock | None = None,
    ) -> None:
        self._ffmpeg_path = ffmpeg_path
        self._gpu_lock = gpu_lock or GpuLock()
        self._active_lock = threading.Lock()
        self._active_procs: set[subprocess.Popen[str]] = set()

    @property
    def ffmpeg_path(self) -> str:
        return self._ffmpeg_path

    def render(
        self,
        spec: RenderSpec,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_check: CancelCheck | None = None,
        allow_cpu_fallback: bool = True,
    ) -> RenderResult:
        """Render video according to spec; automatically retries with libx264 if NVENC fails."""
        if not self._ffmpeg_path:
            raise RenderError("Chưa cấu hình đường dẫn FFmpeg. Vui lòng mở Cài đặt → Hệ thống & FFmpeg.")

        spec.output_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        use_nvenc = spec.codec in {"h264_nvenc", "hevc_nvenc"}
        try:
            if use_nvenc:
                with self._gpu_lock.lease("ffmpeg_nvenc"):
                    self._run_once(spec, progress_cb=progress_cb, cancel_check=cancel_check)
            else:
                self._run_once(spec, progress_cb=progress_cb, cancel_check=cancel_check)

            elapsed = round(time.perf_counter() - t0, 2)
            dur_ms = int(round((spec.duration_sec or 0.0) * 1000.0))
            return RenderResult(
                output_path=spec.output_path,
                duration_ms=dur_ms,
                elapsed_sec=elapsed,
                codec_used=spec.codec,
                fell_back_to_cpu=False,
            )
        except RenderCancelledError:
            spec.output_path.unlink(missing_ok=True)
            raise
        except RenderError as exc:
            if use_nvenc and allow_cpu_fallback:
                logger.warning(
                    "NVENC render (%s) failed (%s); falling back to CPU libx264.",
                    spec.codec,
                    exc,
                )
                cpu_spec = spec.model_copy(
                    update={
                        "codec": "libx264",
                        "preset": "ultrafast" if spec.quick_preview else "veryfast",
                    }
                )
                self._run_once(cpu_spec, progress_cb=progress_cb, cancel_check=cancel_check)
                elapsed = round(time.perf_counter() - t0, 2)
                dur_ms = int(round((cpu_spec.duration_sec or 0.0) * 1000.0))
                return RenderResult(
                    output_path=cpu_spec.output_path,
                    duration_ms=dur_ms,
                    elapsed_sec=elapsed,
                    codec_used="libx264",
                    fell_back_to_cpu=True,
                )
            raise

    def _run_once(
        self,
        spec: RenderSpec,
        *,
        progress_cb: ProgressCallback | None,
        cancel_check: CancelCheck | None,
    ) -> None:
        cmd = build_ffmpeg_command(spec, ffmpeg_path=self._ffmpeg_path)
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )
        with self._active_lock:
            self._active_procs.add(proc)

        stderr_tail: collections.deque[str] = collections.deque(maxlen=40)

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            for line in proc.stderr:
                cleaned = line.rstrip()
                if cleaned:
                    stderr_tail.append(cleaned)

        stderr_thread = threading.Thread(target=_drain_stderr, name="ffmpeg-stderr", daemon=True)
        stderr_thread.start()

        total_ms = max(1, int(round((spec.duration_sec or 1.0) * 1000.0)))
        current_ms = 0
        current_fps = 0.0
        current_speed = "0x"

        # Watchdog thread polls cancel_check every 150ms even if stdout blocks between frames.
        cancelled_flag = threading.Event()
        stop_watch = threading.Event()

        def _cancel_watcher() -> None:
            while not stop_watch.is_set():
                if cancel_check and cancel_check():
                    cancelled_flag.set()
                    terminate_ffmpeg_process(proc)
                    return
                stop_watch.wait(0.15)

        watcher_thread: threading.Thread | None = None
        if cancel_check is not None:
            watcher_thread = threading.Thread(
                target=_cancel_watcher, name="ffmpeg-cancel-watch", daemon=True
            )
            watcher_thread.start()

        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    if cancelled_flag.is_set() or (cancel_check and cancel_check()):
                        cancelled_flag.set()
                        terminate_ffmpeg_process(proc)
                        raise RenderCancelledError("Đã hủy quá trình xuất video.")

                    line = raw_line.strip()
                    if "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip()

                    parsed_ms = _parse_out_time_ms(key, val)
                    if parsed_ms is not None:
                        current_ms = parsed_ms
                    elif key == "fps":
                        with contextlib.suppress(ValueError):
                            current_fps = float(val)
                    elif key == "speed":
                        current_speed = val
                    elif key == "progress":
                        pct = 100.0 if val == "end" else min(99.5, (current_ms / total_ms) * 100.0)
                        if progress_cb is not None:
                            progress_cb(
                                RenderProgress(
                                    out_time_ms=current_ms,
                                    total_duration_ms=total_ms,
                                    percent=round(pct, 1),
                                    fps=current_fps,
                                    speed=current_speed,
                                    message=(
                                        f"Đang render {spec.codec} ({pct:.1f}% · {current_speed})"
                                        if val != "end"
                                        else "Hoàn tất đóng gói video"
                                    ),
                                )
                            )

            ret = proc.wait(timeout=15.0)
        except RenderCancelledError:
            raise
        finally:
            stop_watch.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
            terminate_ffmpeg_process(proc, grace_sec=0.5)
            stderr_thread.join(timeout=1.0)
            with self._active_lock:
                self._active_procs.discard(proc)

        if cancelled_flag.is_set():
            raise RenderCancelledError("Đã hủy quá trình xuất video.")

        if ret != 0 or not spec.output_path.is_file() or spec.output_path.stat().st_size == 0:
            err_detail = " | ".join(list(stderr_tail)[-6:]) or f"FFmpeg exited with code {ret}"
            raise RenderError(f"FFmpeg render thất bại ({spec.codec}): {err_detail}")

    def cancel_all(self) -> None:
        """Force-terminate any in-flight FFmpeg processes on app close."""
        with self._active_lock:
            procs = list(self._active_procs)
            self._active_procs.clear()
        for proc in procs:
            terminate_ffmpeg_process(proc, grace_sec=1.0)


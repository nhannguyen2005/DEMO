"""Application configuration, FFmpeg path resolution, and NVIDIA GPU probing."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

KNOWN_FFMPEG_CANDIDATES: tuple[Path, ...] = (
    Path(r"D:\dowload\ffmpeg\bin\ffmpeg.exe"),
    Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
)


class AppConfig(BaseModel):
    """Non-secret application settings persisted to data/config.json."""

    model_config = ConfigDict(validate_assignment=True, str_strip_whitespace=True)

    projects_root: str = Field(default="projects", min_length=1)
    cache_root: str = Field(default="cache", min_length=1)
    data_root: str = Field(default="data", min_length=1)
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    last_project_dir: str = ""
    max_gpu_workers: int = Field(default=1, ge=1, le=1)
    idle_worker_unload_sec: int = Field(default=60, ge=5, le=600)
    ui_language: str = "vi"


class HardwareInfo(BaseModel):
    """Detected local multimedia and GPU capabilities."""

    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    ffmpeg_ok: bool = False
    gpu_name: str | None = None
    gpu_vram_mib: int | None = None
    nvenc_supported: bool = False


def _probe_sibling_ffprobe(ffmpeg_exe: Path) -> str | None:
    suffix = ".exe" if ffmpeg_exe.suffix.lower() == ".exe" else ""
    sibling = ffmpeg_exe.with_name(f"ffprobe{suffix}")
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("ffprobe")
    return found


def resolve_ffmpeg_paths(
    configured_ffmpeg: str = "",
    configured_ffprobe: str = "",
    extra_candidates: tuple[Path, ...] = KNOWN_FFMPEG_CANDIDATES,
) -> tuple[str | None, str | None]:
    """Resolve ffmpeg and ffprobe via: user config -> PATH -> known local locations."""
    ffmpeg_found: str | None = None

    if configured_ffmpeg.strip():
        candidate = Path(configured_ffmpeg.strip())
        if candidate.is_file():
            ffmpeg_found = str(candidate)

    if ffmpeg_found is None:
        in_path = shutil.which("ffmpeg")
        if in_path:
            ffmpeg_found = in_path

    if ffmpeg_found is None:
        for candidate in extra_candidates:
            if candidate.is_file():
                ffmpeg_found = str(candidate)
                break

    ffprobe_found: str | None = None
    if configured_ffprobe.strip():
        probe_candidate = Path(configured_ffprobe.strip())
        if probe_candidate.is_file():
            ffprobe_found = str(probe_candidate)

    if ffprobe_found is None and ffmpeg_found is not None:
        ffprobe_found = _probe_sibling_ffprobe(Path(ffmpeg_found))
    elif ffprobe_found is None:
        ffprobe_found = shutil.which("ffprobe")

    return ffmpeg_found, ffprobe_found


def probe_gpu_info(timeout_sec: float = 3.0) -> tuple[str | None, int | None]:
    """Query NVIDIA GPU name and total VRAM (MiB) via nvidia-smi if available."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None, None
    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, None

    if completed.returncode != 0 or not completed.stdout.strip():
        return None, None

    first_line = completed.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 2:
        return parts[0] or None, None
    try:
        vram_mib = int(float(parts[1]))
    except ValueError:
        vram_mib = None
    return parts[0] or None, vram_mib


def detect_hardware(config: AppConfig) -> HardwareInfo:
    """Detect FFmpeg, FFprobe, and NVIDIA GPU availability without crashing."""
    ffmpeg_path, ffprobe_path = resolve_ffmpeg_paths(config.ffmpeg_path, config.ffprobe_path)
    gpu_name, gpu_vram_mib = probe_gpu_info()
    ffmpeg_ok = bool(ffmpeg_path and ffprobe_path)
    nvenc_supported = bool(ffmpeg_ok and gpu_name and "nvidia" in gpu_name.lower())
    return HardwareInfo(
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        ffmpeg_ok=ffmpeg_ok,
        gpu_name=gpu_name,
        gpu_vram_mib=gpu_vram_mib,
        nvenc_supported=nvenc_supported,
    )


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via a temporary sibling file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding=encoding, newline="\n") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


class ConfigStore:
    """Loads and persists AppConfig JSON safely on disk."""

    def __init__(self, config_path: Path) -> None:
        self._config_path = config_path

    @property
    def path(self) -> Path:
        return self._config_path

    def load(self) -> AppConfig:
        if not self._config_path.is_file():
            return AppConfig()
        raw = self._config_path.read_text(encoding="utf-8")
        return AppConfig.model_validate_json(raw)

    def save(self, config: AppConfig) -> Path:
        atomic_write_text(self._config_path, config.model_dump_json(indent=2))
        return self._config_path


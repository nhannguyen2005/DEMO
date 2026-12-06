"""Dependency injection container wiring core services and active project state."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.batch.db import BatchDatabase
from src.batch.runner import BatchRunner
from src.core.cache import CacheManager
from src.core.config import AppConfig, ConfigStore, HardwareInfo, detect_hardware
from src.core.gpu_lock import GpuLock
from src.core.models import AspectRatio, Project
from src.core.project_store import ProjectStore
from src.core.secrets import SecretStore
from src.tts.worker_client import WorkerManager
from src.video.encoder import VideoEncoder

logger = logging.getLogger("audio_story_studio.app.container")


@dataclass
class AppContainer:
    """Central runtime container shared across workspaces without global singletons."""

    base_dir: Path
    config_store: ConfigStore
    config: AppConfig
    secret_store: SecretStore
    project_store: ProjectStore
    cache_manager: CacheManager
    hardware: HardwareInfo
    gpu_lock: GpuLock
    worker_manager: WorkerManager
    batch_db: BatchDatabase
    current_project: Project | None = field(default=None)
    current_project_dir: Path | None = field(default=None)
    _active_encoders: list[VideoEncoder] = field(default_factory=list)

    @classmethod
    def create_default(
        cls,
        base_dir: Path | None = None,
        secret_store: SecretStore | None = None,
        probe_hardware: bool = True,
    ) -> AppContainer:
        root = (base_dir or Path.cwd()).resolve()
        config_store = ConfigStore(root / "data" / "config.json")
        config = config_store.load()
        secrets = secret_store or SecretStore()
        project_store = ProjectStore()
        cache_dir = _resolve_path(root, config.cache_root)
        cache_manager = CacheManager(cache_dir)
        hardware = detect_hardware(config) if probe_hardware else HardwareInfo()
        gpu_lock = GpuLock()
        worker_manager = WorkerManager(root)
        batch_db = BatchDatabase(_resolve_path(root, config.data_root) / "queue.db")
        batch_db.recover_interrupted_items()

        container = cls(
            base_dir=root,
            config_store=config_store,
            config=config,
            secret_store=secrets,
            project_store=project_store,
            cache_manager=cache_manager,
            hardware=hardware,
            gpu_lock=gpu_lock,
            worker_manager=worker_manager,
            batch_db=batch_db,
        )

        # Auto-open last project if it still exists on disk.
        if config.last_project_dir:
            last_dir = Path(config.last_project_dir)
            if last_dir.is_dir():
                try:
                    container.open_project(last_dir)
                except Exception as exc:
                    logger.warning("Could not auto-open last project %s: %s", last_dir, exc)

        return container

    def projects_root_path(self) -> Path:
        return _resolve_path(self.base_dir, self.config.projects_root)

    def cache_root_path(self) -> Path:
        return _resolve_path(self.base_dir, self.config.cache_root)

    def data_root_path(self) -> Path:
        return _resolve_path(self.base_dir, self.config.data_root)

    def templates_root_path(self) -> Path:
        path = self.data_root_path() / "templates"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def refresh_hardware(self) -> HardwareInfo:
        self.hardware = detect_hardware(self.config)
        return self.hardware

    def save_config(self) -> Path:
        self.cache_manager = CacheManager(self.cache_root_path())
        return self.config_store.save(self.config)

    def create_project(self, name: str, aspect_ratio: AspectRatio = "16:9") -> tuple[Project, Path]:
        project, project_dir = self.project_store.create_project(
            self.projects_root_path(),
            name=name,
            aspect_ratio=aspect_ratio,
        )
        self.current_project = project
        self.current_project_dir = project_dir
        self.config.last_project_dir = str(project_dir)
        self.save_config()
        return project, project_dir

    def open_project(self, path: Path) -> tuple[Project, Path]:
        project, project_dir = self.project_store.load_project(path)
        self.current_project = project
        self.current_project_dir = project_dir
        self.config.last_project_dir = str(project_dir)
        self.save_config()
        return project, project_dir

    def save_current_project(self) -> Path:
        if self.current_project is None or self.current_project_dir is None:
            raise RuntimeError("No active project is currently loaded.")
        return self.project_store.save_project(
            self.current_project,
            self.current_project_dir,
            forbidden_secrets=self.secret_store.active_secret_values(),
        )

    def create_video_encoder(self) -> VideoEncoder:
        encoder = VideoEncoder(
            ffmpeg_path=self.hardware.ffmpeg_path or "",
            gpu_lock=self.gpu_lock,
        )
        self._active_encoders.append(encoder)
        return encoder

    def create_batch_runner(self) -> BatchRunner:
        return BatchRunner(
            self.batch_db,
            projects_root=self.projects_root_path(),
            project_store=self.project_store,
            cache_manager=self.cache_manager,
            secret_store=self.secret_store,
            gpu_lock=self.gpu_lock,
            worker_manager=self.worker_manager,
            ffmpeg_path=self.hardware.ffmpeg_path or None,
        )

    def shutdown(self) -> None:
        """Cleanly terminate all managed ML workers, FFmpeg processes, and SQLite DB on app exit."""
        for enc in list(self._active_encoders):
            enc.cancel_all()
        self._active_encoders.clear()
        self.worker_manager.shutdown_all()
        self.batch_db.close()


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)

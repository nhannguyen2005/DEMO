"""Atomic persistence for project.json and per-project workspace scaffolding."""

from __future__ import annotations

import logging
import re
import shutil
import unicodedata
from pathlib import Path

from src.core.config import atomic_write_text
from src.core.models import AspectRatio, Project, utc_now_iso
from src.core.secrets import redact_secrets

logger = logging.getLogger("audio_story_studio.core.project_store")

PROJECT_FILENAME = "project.json"
GLOSSARY_FILENAME = "glossary.json"

PROJECT_SUBDIRS: tuple[str, ...] = (
    "assets",
    "cache/ai",
    "cache/tts",
    "work",
    "exports",
)


def slugify_project_name(name: str) -> str:
    """Convert a Vietnamese/Unicode project name into a Windows-safe directory slug."""
    normalized = unicodedata.normalize("NFKD", name)
    ascii_only = normalized.replace("đ", "d").replace("Đ", "D")
    ascii_only = ascii_only.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return slug or "story-project"


class ProjectStore:
    """Creates, validates, loads, and atomically saves Audio Story Studio projects."""

    def create_project(
        self,
        projects_root: Path,
        name: str,
        aspect_ratio: AspectRatio = "16:9",
    ) -> tuple[Project, Path]:
        projects_root.mkdir(parents=True, exist_ok=True)
        base_slug = slugify_project_name(name)
        project_dir = projects_root / base_slug
        counter = 2
        while project_dir.exists():
            project_dir = projects_root / f"{base_slug}-{counter}"
            counter += 1

        self.ensure_project_layout(project_dir)

        project = Project(name=name.strip() or "Truyện mới")
        project.set_aspect_ratio(aspect_ratio)
        self.save_project(project, project_dir)

        glossary_file = project_dir / GLOSSARY_FILENAME
        if not glossary_file.exists():
            atomic_write_text(glossary_file, "[]\n")

        return project, project_dir

    def ensure_project_layout(self, project_dir: Path) -> None:
        project_dir.mkdir(parents=True, exist_ok=True)
        for rel in PROJECT_SUBDIRS:
            (project_dir / rel).mkdir(parents=True, exist_ok=True)

    def save_project(
        self,
        project: Project,
        project_dir: Path,
        forbidden_secrets: list[str] | None = None,
    ) -> Path:
        self.ensure_project_layout(project_dir)
        project.updated_at = utc_now_iso()
        serialized = project.model_dump_json(indent=2)

        if redact_secrets(serialized, forbidden_secrets or ()) != serialized:
            raise ValueError(
                "Refused to save project.json because it appears to contain an API key or secret."
            )

        target = project_dir / PROJECT_FILENAME
        if target.is_file():
            shutil.copy2(target, project_dir / f"{PROJECT_FILENAME}.bak")

        atomic_write_text(target, serialized + "\n")
        return target

    def load_project(self, path: Path) -> tuple[Project, Path]:
        project_file = path / PROJECT_FILENAME if path.is_dir() else path
        if not project_file.is_file():
            raise FileNotFoundError(f"Project file not found: {project_file}")
        raw = project_file.read_text(encoding="utf-8")
        project = Project.model_validate_json(raw)
        return project, project_file.parent

    def list_projects(self, projects_root: Path) -> list[tuple[str, Path]]:
        if not projects_root.is_dir():
            return []
        found: list[tuple[float, str, Path]] = []
        for child in projects_root.iterdir():
            project_file = child / PROJECT_FILENAME
            if child.is_dir() and project_file.is_file():
                try:
                    project, _ = self.load_project(project_file)
                    mtime = project_file.stat().st_mtime
                    found.append((mtime, project.name, child))
                except Exception as exc:
                    logger.warning("Skipping invalid project file %s: %s", project_file, exc)
        found.sort(key=lambda item: item[0], reverse=True)
        return [(name, pdir) for _, name, pdir in found]


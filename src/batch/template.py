"""Reusable Batch Project Template (API-key free) + natural-sort chapter importer & regex splitter."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.ai.glossary import GlossaryStore
from src.ai.importer import load_story_file
from src.core.config import atomic_write_text
from src.core.models import (
    AIConfig,
    AspectRatio,
    BgmClip,
    ExportPreset,
    GlossaryEntry,
    OverlayItem,
    Project,
    Resolution,
    SubtitleConfig,
    TTSConfig,
    VideoClip,
    VideoFitMode,
    utc_now_iso,
)
from src.core.project_store import GLOSSARY_FILENAME, slugify_project_name
from src.core.secrets import redact_secrets

BackgroundMode = Literal["fixed", "rotate_folder", "random_folder"]

STORY_FILE_EXTENSIONS: frozenset[str] = frozenset({".txt", ".docx", ".epub"})
MEDIA_BG_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".mov", ".webm", ".avi", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
)

# Default regex matching Chinese web-novel headings (第01章 / 第一章 / 第12回) or Vietnamese/English (Chương 1 / Chapter 1).
DEFAULT_CHAPTER_SPLIT_REGEX = (
    r"(?m)^\s*(?:"
    r"第\s*[0-9零一二三四五六七八九十百千万兩两]+\s*[章回节卷部]"
    r"|Chương\s+\d+"
    r"|Hồi\s+\d+"
    r"|Chapter\s+\d+"
    r")[^\n]*$"
)

_NAT_SORT_RE = re.compile(r"(\d+)")


def natural_sort_key(text: str) -> list[int | str]:
    """Sort key ordering 'ch_2.txt' before 'ch_10.txt' (human numeric order)."""
    parts = _NAT_SORT_RE.split(text.casefold())
    return [int(p) if p.isdigit() else p for p in parts]


def discover_chapter_files(folder: Path) -> list[tuple[int, str, Path]]:
    """Return natural-sorted (1-based chapter_index, title, path) for story files in a folder."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục chương truyện: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in STORY_FILE_EXTENSIONS
    ]
    files.sort(key=lambda p: natural_sort_key(p.name))
    return [(idx, p.stem, p.resolve()) for idx, p in enumerate(files, start=1)]


def split_chapters_from_text(
    full_text: str,
    *,
    pattern: str = DEFAULT_CHAPTER_SPLIT_REGEX,
) -> list[tuple[str, str]]:
    """Split a combined story string into [(chapter_title, chapter_body), ...] via regex headings."""
    cleaned = full_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    regex = re.compile(pattern, re.IGNORECASE)
    matches = list(regex.finditer(cleaned))
    if not matches:
        return [("Chương 01", cleaned)]

    chapters: list[tuple[str, str]] = []
    # Include prologue if meaningful text precedes the first heading.
    if matches[0].start() > 0:
        prologue = cleaned[: matches[0].start()].strip()
        if len(prologue) >= 40:
            chapters.append(("Mở đầu", prologue))

    for idx, match in enumerate(matches):
        heading = match.group(0).strip()
        body_start = match.start()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        body = cleaned[body_start:body_end].strip()
        if body:
            chapters.append((heading or f"Chương {len(chapters) + 1:02d}", body))
    return chapters


def split_story_file_to_chapters(
    source_file: Path,
    output_dir: Path,
    *,
    pattern: str = DEFAULT_CHAPTER_SPLIT_REGEX,
) -> list[tuple[int, str, Path]]:
    """Load a multi-chapter .txt/.docx/.epub file, split by regex, and save chapter .txt files."""
    raw = load_story_file(source_file, clean=True)
    chapters = split_chapters_from_text(raw, pattern=pattern)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[tuple[int, str, Path]] = []
    for idx, (title, body) in enumerate(chapters, start=1):
        safe_slug = slugify_project_name(title)[:48]
        out_path = output_dir / f"ch_{idx:04d}_{safe_slug}.txt"
        atomic_write_text(out_path, body + "\n")
        written.append((idx, title, out_path.resolve()))
    return written


def discover_background_media(folder: Path) -> list[str]:
    """Find natural-sorted video/image backgrounds inside a folder for rotation pools."""
    if not folder.is_dir():
        return []
    files = [
        p.resolve()
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_BG_EXTENSIONS
    ]
    files.sort(key=lambda p: natural_sort_key(p.name))
    return [str(p) for p in files]


class BatchTemplate(BaseModel):
    """Reusable MMO batch production recipe extracted from a configured Project (zero API keys)."""

    model_config = ConfigDict(validate_assignment=True, str_strip_whitespace=True)

    schema_version: int = 1
    name: str = "Template Truyện Audio"
    aspect_ratio: AspectRatio = "16:9"
    resolution: Resolution = Field(default_factory=Resolution)
    export_modes: list[AspectRatio] = Field(default_factory=lambda: ["16:9"])
    ai_config: AIConfig = Field(default_factory=AIConfig)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    tts_config: TTSConfig = Field(default_factory=TTSConfig)
    subtitle_config: SubtitleConfig = Field(default_factory=SubtitleConfig)
    export_preset: ExportPreset = Field(default_factory=ExportPreset)
    overlays: list[OverlayItem] = Field(default_factory=list)
    bgm_clips: list[BgmClip] = Field(default_factory=list)
    background_mode: BackgroundMode = "fixed"
    background_pool: list[str] = Field(default_factory=list)
    background_fit_mode: VideoFitMode = "cover"
    background_loop: bool = True
    background_ken_burns: bool = False
    skip_rewrite: bool = False
    created_at: str = Field(default_factory=utc_now_iso)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        if value < 1:
            raise ValueError("schema_version must be >= 1")
        return value

    @field_validator("export_modes")
    @classmethod
    def _validate_export_modes(cls, value: list[AspectRatio]) -> list[AspectRatio]:
        deduped: list[AspectRatio] = []
        for mode in value:
            if mode not in deduped:
                deduped.append(mode)
        return deduped or ["16:9"]

    @classmethod
    def from_project(
        cls,
        project: Project,
        project_dir: Path | None = None,
        *,
        name: str | None = None,
        export_modes: list[AspectRatio] | None = None,
        background_mode: BackgroundMode = "fixed",
        background_pool: list[str] | None = None,
        skip_rewrite: bool = False,
    ) -> BatchTemplate:
        """Capture a clean, reusable template from an existing configured Project."""

        def _abs_asset(raw_path: str) -> str:
            if not raw_path.strip():
                return ""
            p = Path(raw_path)
            if not p.is_absolute() and project_dir is not None:
                p = (project_dir / p).resolve()
            return str(p)

        # Load series glossary if present beside project.json
        glossary_entries: list[GlossaryEntry] = []
        if project_dir is not None:
            g_file = project_dir / (project.ai_config.glossary_path or GLOSSARY_FILENAME)
            if g_file.is_file():
                glossary_entries = GlossaryStore().load(g_file)

        # Copy overlays & BGM with resolved paths so batch chapters find shared logo/BGM assets.
        overlays = [
            ov.model_copy(
                update={
                    "source_path": _abs_asset(ov.source_path) if ov.kind == "image" else "",
                    "start_ms": 0,
                    "end_ms": 0 if ov.pin_full_duration else ov.end_ms,
                }
            )
            for ov in project.timeline.overlays
        ]
        bgm_clips = [
            bgm.model_copy(
                update={
                    "source_path": _abs_asset(bgm.source_path),
                    "start_ms": 0,
                    "end_ms": 0,
                }
            )
            for bgm in project.timeline.bgm_clips
        ]

        # Resolve background media pool from existing project video clips if not explicitly supplied.
        pool: list[str]
        if background_pool is not None:
            pool = [str(Path(p).resolve()) if Path(p).exists() else p for p in background_pool]
        else:
            pool = [
                _abs_asset(vc.source_path)
                for vc in project.timeline.video_clips
                if vc.source_path.strip()
            ]

        first_vc = project.timeline.video_clips[0] if project.timeline.video_clips else None
        sub_cfg = project.subtitle_config.model_copy(update={"cues": []})

        return cls(
            name=name or f"Template — {project.name}",
            aspect_ratio=project.aspect_ratio,
            resolution=project.resolution.model_copy(),
            export_modes=export_modes or [project.aspect_ratio],
            ai_config=project.ai_config.model_copy(),
            glossary=glossary_entries,
            tts_config=project.tts_config.model_copy(),
            subtitle_config=sub_cfg,
            export_preset=project.export_preset.model_copy(),
            overlays=overlays,
            bgm_clips=bgm_clips,
            background_mode=background_mode,
            background_pool=pool,
            background_fit_mode=first_vc.fit_mode if first_vc else "cover",
            background_loop=first_vc.loop_to_fill if first_vc else True,
            background_ken_burns=first_vc.ken_burns if first_vc else False,
            skip_rewrite=skip_rewrite,
        )

    def pick_background_for_chapter(
        self,
        chapter_index: int,
        *,
        rng: random.Random | None = None,
    ) -> str | None:
        """Select a background video/image path for chapter_index per background_mode."""
        valid = [p for p in self.background_pool if p.strip()]
        if not valid:
            return None
        if self.background_mode == "fixed":
            return valid[0]
        if self.background_mode == "rotate_folder":
            return valid[(max(1, chapter_index) - 1) % len(valid)]
        # random_folder: deterministic seed if rng not supplied is still reproducible per chapter if desired,
        # otherwise uses provided rng or random.choice.
        chooser = rng or random
        return chooser.choice(valid)


def save_template(
    template: BatchTemplate,
    path: Path,
    *,
    forbidden_secrets: list[str] | None = None,
) -> Path:
    """Atomically write a BatchTemplate JSON while strictly refusing any leaked API keys."""
    serialized = template.model_dump_json(indent=2)
    if redact_secrets(serialized, forbidden_secrets or ()) != serialized:
        raise ValueError(
            "Từ chối lưu Template vì phát hiện chuỗi nghi ngờ là API key / secret trong cấu hình."
        )
    atomic_write_text(path, serialized + "\n")
    return path


def load_template(path: Path) -> BatchTemplate:
    """Load and Pydantic-validate a BatchTemplate from JSON on disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file Template: {path}")
    return BatchTemplate.model_validate_json(path.read_text(encoding="utf-8"))


def apply_template_to_project(
    template: BatchTemplate,
    project: Project,
    project_dir: Path,
    *,
    chapter_index: int = 1,
    rng: random.Random | None = None,
) -> Project:
    """Hydrate a chapter Project with template AI/TTS/Subtitle/Export/Overlay/BGM/Background settings."""
    project.set_aspect_ratio(template.export_modes[0])
    project.resolution.fps = template.resolution.fps
    project.ai_config = template.ai_config.model_copy(deep=True)
    project.tts_config = template.tts_config.model_copy(deep=True)
    project.subtitle_config = template.subtitle_config.model_copy(deep=True, update={"cues": []})
    project.export_preset = template.export_preset.model_copy(deep=True)

    project.timeline.overlays = [ov.model_copy(deep=True) for ov in template.overlays]
    project.timeline.bgm_clips = [bgm.model_copy(deep=True) for bgm in template.bgm_clips]

    bg_path = template.pick_background_for_chapter(chapter_index, rng=rng)
    if bg_path:
        project.timeline.video_clips = [
            VideoClip(
                source_path=bg_path,
                start_ms=0,
                end_ms=0,
                loop_to_fill=template.background_loop,
                fit_mode=template.background_fit_mode,
                ken_burns=template.background_ken_burns,
            )
        ]
    else:
        project.timeline.video_clips = []

    if template.glossary:
        g_file = project_dir / (project.ai_config.glossary_path or GLOSSARY_FILENAME)
        GlossaryStore().save(g_file, template.glossary)

    return project

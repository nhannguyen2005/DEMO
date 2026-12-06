"""Multi-chapter MMO Batch Queue: SQLite WAL checkpoints, Templates, and GPU-serialized Runner."""

from src.batch.db import (
    STAGE_LABELS_VI,
    STAGE_ORDER,
    BatchDatabase,
    BatchItem,
    BatchItemStatus,
    BatchJob,
    BatchJobStatus,
    BatchStage,
    next_stage,
    stage_index,
)
from src.batch.gpu_lock import GpuLock
from src.batch.runner import BatchEvent, BatchPausedError, BatchRunner, BatchRunSummary
from src.batch.template import (
    DEFAULT_CHAPTER_SPLIT_REGEX,
    BackgroundMode,
    BatchTemplate,
    apply_template_to_project,
    discover_background_media,
    discover_chapter_files,
    load_template,
    natural_sort_key,
    save_template,
    split_chapters_from_text,
    split_story_file_to_chapters,
)

__all__ = [
    "BackgroundMode",
    "BatchDatabase",
    "BatchEvent",
    "BatchItem",
    "BatchItemStatus",
    "BatchJob",
    "BatchJobStatus",
    "BatchPausedError",
    "BatchRunSummary",
    "BatchRunner",
    "BatchStage",
    "BatchTemplate",
    "DEFAULT_CHAPTER_SPLIT_REGEX",
    "GpuLock",
    "STAGE_LABELS_VI",
    "STAGE_ORDER",
    "apply_template_to_project",
    "discover_background_media",
    "discover_chapter_files",
    "load_template",
    "natural_sort_key",
    "next_stage",
    "save_template",
    "split_chapters_from_text",
    "split_story_file_to_chapters",
    "stage_index",
]


"""Persistent SQLite batch queue (WAL mode) with stage-level checkpoints and crash recovery."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.core.models import utc_now_iso

logger = logging.getLogger("audio_story_studio.batch.db")

BatchJobStatus = Literal["PENDING", "RUNNING", "PAUSED", "COMPLETED", "FAILED"]
BatchItemStatus = Literal["PENDING", "RUNNING", "DONE", "FAILED", "SKIPPED"]
BatchStage = Literal[
    "IMPORTED",
    "TRANSLATED",
    "REWRITTEN",
    "POLISHED",
    "TTS_DONE",
    "SUB_DONE",
    "RENDERED",
]

STAGE_ORDER: tuple[BatchStage, ...] = (
    "IMPORTED",
    "TRANSLATED",
    "REWRITTEN",
    "POLISHED",
    "TTS_DONE",
    "SUB_DONE",
    "RENDERED",
)

STAGE_LABELS_VI: dict[BatchStage, str] = {
    "IMPORTED": "Đã nạp nguồn",
    "TRANSLATED": "Đã dịch AI",
    "REWRITTEN": "Đã viết lại",
    "POLISHED": "Đã tách nhịp",
    "TTS_DONE": "Đã tạo TTS",
    "SUB_DONE": "Đã tạo phụ đề",
    "RENDERED": "Hoàn tất MP4",
}


def stage_index(stage: BatchStage) -> int:
    """Return 0-based position of a stage in the checkpoint state machine."""
    return STAGE_ORDER.index(stage)


def next_stage(stage: BatchStage) -> BatchStage | None:
    """Return the stage immediately following ``stage``, or None if already RENDERED."""
    idx = STAGE_ORDER.index(stage)
    if idx + 1 >= len(STAGE_ORDER):
        return None
    return STAGE_ORDER[idx + 1]


class BatchJob(BaseModel):
    """Persistent header for a multi-chapter batch production job."""

    model_config = ConfigDict(validate_assignment=True, str_strip_whitespace=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str
    template_path: str
    status: BatchJobStatus = "PENDING"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class BatchItem(BaseModel):
    """Persistent checkpointed state for a single chapter inside a BatchJob."""

    model_config = ConfigDict(validate_assignment=True, str_strip_whitespace=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    job_id: str
    chapter_index: int = Field(ge=0)
    chapter_title: str
    source_path: str
    project_dir: str = ""
    stage: BatchStage = "IMPORTED"
    status: BatchItemStatus = "PENDING"
    retry_count: int = Field(default=0, ge=0)
    error_message: str | None = None
    output_video: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS batch_jobs (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    template_path   TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_items (
    id              TEXT PRIMARY KEY,
    job_id          TEXT NOT NULL REFERENCES batch_jobs(id) ON DELETE CASCADE,
    chapter_index   INTEGER NOT NULL,
    chapter_title   TEXT NOT NULL,
    source_path     TEXT NOT NULL,
    project_dir     TEXT NOT NULL,
    stage           TEXT NOT NULL,
    status          TEXT NOT NULL,
    retry_count     INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    output_video    TEXT,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_batch_items_job_order
    ON batch_items (job_id, chapter_index);
"""


class BatchDatabase:
    """Thread-safe SQLite (WAL mode) persistence for Batch Queue jobs & checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def create_job(self, name: str, template_path: str | Path) -> BatchJob:
        now = utc_now_iso()
        job = BatchJob(
            name=name.strip() or "Batch Job",
            template_path=str(template_path),
            status="PENDING",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO batch_jobs (id, name, template_path, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job.id, job.name, job.template_path, job.status, job.created_at, job.updated_at),
            )
            self._conn.commit()
        return job

    def get_job(self, job_id: str) -> BatchJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return _row_to_job(row) if row is not None else None

    def list_jobs(self) -> list[BatchJob]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_jobs ORDER BY created_at DESC"
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def update_job_status(self, job_id: str, status: BatchJobStatus) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE batch_jobs SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, job_id),
            )
            self._conn.commit()

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM batch_jobs WHERE id = ?", (job_id,))
            self._conn.commit()

    # ------------------------------------------------------------------
    # Items
    # ------------------------------------------------------------------

    def add_items(self, items: list[BatchItem]) -> list[BatchItem]:
        if not items:
            return []
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO batch_items (
                    id, job_id, chapter_index, chapter_title, source_path, project_dir,
                    stage, status, retry_count, error_message, output_video, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.id,
                        item.job_id,
                        item.chapter_index,
                        item.chapter_title,
                        item.source_path,
                        item.project_dir,
                        item.stage,
                        item.status,
                        item.retry_count,
                        item.error_message,
                        item.output_video,
                        item.updated_at,
                    )
                    for item in items
                ],
            )
            self._conn.commit()
        return items

    def get_item(self, item_id: str) -> BatchItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_items WHERE id = ?",
                (item_id,),
            ).fetchone()
        return _row_to_item(row) if row is not None else None

    def list_items(self, job_id: str) -> list[BatchItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_items WHERE job_id = ? ORDER BY chapter_index ASC",
                (job_id,),
            ).fetchall()
        return [_row_to_item(r) for r in rows]

    def update_item(
        self,
        item_id: str,
        *,
        stage: BatchStage | None = None,
        status: BatchItemStatus | None = None,
        project_dir: str | None = None,
        error_message: str | None = ...,  # type: ignore[assignment]
        output_video: str | None = ...,  # type: ignore[assignment]
        increment_retry: bool = False,
    ) -> BatchItem:
        """Atomically update selected fields on a BatchItem and persist to SQLite."""
        now = utc_now_iso()
        with self._lock:
            current = self.get_item(item_id)
            if current is None:
                raise KeyError(f"BatchItem not found: {item_id}")

            new_stage = stage if stage is not None else current.stage
            new_status = status if status is not None else current.status
            new_proj_dir = project_dir if project_dir is not None else current.project_dir
            new_err = current.error_message if error_message is ... else error_message
            new_out = current.output_video if output_video is ... else output_video
            new_retry = current.retry_count + (1 if increment_retry else 0)

            self._conn.execute(
                """
                UPDATE batch_items
                SET stage = ?, status = ?, project_dir = ?, retry_count = ?,
                    error_message = ?, output_video = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_stage,
                    new_status,
                    new_proj_dir,
                    new_retry,
                    new_err,
                    new_out,
                    now,
                    item_id,
                ),
            )
            self._conn.commit()
            updated = self.get_item(item_id)
            assert updated is not None
            return updated

    def recover_interrupted_items(self, job_id: str | None = None) -> int:
        """Reset crashed RUNNING items back to PENDING while preserving their committed stage."""
        now = utc_now_iso()
        with self._lock:
            if job_id is not None:
                cur = self._conn.execute(
                    """
                    UPDATE batch_items
                    SET status = 'PENDING', updated_at = ?
                    WHERE job_id = ? AND status = 'RUNNING'
                    """,
                    (now, job_id),
                )
                self._conn.execute(
                    """
                    UPDATE batch_jobs
                    SET status = 'PAUSED', updated_at = ?
                    WHERE id = ? AND status = 'RUNNING'
                    """,
                    (now, job_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    UPDATE batch_items
                    SET status = 'PENDING', updated_at = ?
                    WHERE status = 'RUNNING'
                    """,
                    (now,),
                )
                self._conn.execute(
                    """
                    UPDATE batch_jobs
                    SET status = 'PAUSED', updated_at = ?
                    WHERE status = 'RUNNING'
                    """,
                    (now,),
                )
            self._conn.commit()
            recovered = cur.rowcount
        if recovered:
            logger.info(
                "Recovered %d interrupted batch item(s) to PENDING (checkpoint stage preserved).",
                recovered,
            )
        return recovered

    def reset_failed_items_for_retry(self, job_id: str) -> int:
        """Re-queue FAILED items at their last committed stage without discarding progress."""
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE batch_items
                SET status = 'PENDING', error_message = NULL, updated_at = ?
                WHERE job_id = ? AND status = 'FAILED'
                """,
                (now, job_id),
            )
            if cur.rowcount > 0:
                self._conn.execute(
                    "UPDATE batch_jobs SET status = 'PENDING', updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
            self._conn.commit()
            return cur.rowcount

    def skip_item(self, item_id: str) -> BatchItem:
        return self.update_item(item_id, status="SKIPPED", error_message=None)

    def unskip_item(self, item_id: str) -> BatchItem:
        return self.update_item(item_id, status="PENDING", error_message=None)

    def job_counts(self, job_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM batch_items WHERE job_id = ? GROUP BY status",
                (job_id,),
            ).fetchall()
        counts = {"total": 0, "PENDING": 0, "RUNNING": 0, "DONE": 0, "FAILED": 0, "SKIPPED": 0}
        for row in rows:
            status = str(row["status"])
            cnt = int(row["cnt"])
            counts[status] = cnt
            counts["total"] += cnt
        return counts


def _row_to_job(row: sqlite3.Row) -> BatchJob:
    return BatchJob(
        id=str(row["id"]),
        name=str(row["name"]),
        template_path=str(row["template_path"]),
        status=row["status"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_item(row: sqlite3.Row) -> BatchItem:
    return BatchItem(
        id=str(row["id"]),
        job_id=str(row["job_id"]),
        chapter_index=int(row["chapter_index"]),
        chapter_title=str(row["chapter_title"]),
        source_path=str(row["source_path"]),
        project_dir=str(row["project_dir"]),
        stage=row["stage"],
        status=row["status"],
        retry_count=int(row["retry_count"]),
        error_message=row["error_message"],
        output_video=row["output_video"],
        updated_at=str(row["updated_at"]),
    )


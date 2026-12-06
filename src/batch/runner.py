"""Checkpointed multi-chapter BatchRunner with Pause/Resume/Retry and 6 GB VRAM GPU serialization."""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.ai.gemini_client import GeminiClient, GenerationCancelledError
from src.ai.glossary import GlossaryStore, merge_glossary_entries
from src.ai.importer import load_story_file
from src.ai.key_pool import GeminiKeyPool
from src.ai.pipeline import ScriptPipeline
from src.batch.db import BatchDatabase, BatchItem, BatchStage, stage_index
from src.batch.template import BatchTemplate, apply_template_to_project, load_template
from src.core.cache import CacheManager
from src.core.gpu_lock import GpuLock
from src.core.models import Project, TTSProviderId
from src.core.project_store import GLOSSARY_FILENAME, ProjectStore, slugify_project_name
from src.core.secrets import SecretStore, redact_secrets
from src.subtitles.aligner import SubtitleAligner
from src.subtitles.formatter import export_project_subtitles
from src.tts.base import TTSCancelledError, TTSProvider
from src.tts.engine import TTSEngine
from src.tts.registry import TTSRegistry
from src.tts.worker_client import WorkerManager
from src.video.encoder import RenderCancelledError, VideoEncoder
from src.video.filtergraph import RenderSpec

logger = logging.getLogger("audio_story_studio.batch.runner")


class BatchPausedError(RuntimeError):
    """Internal signal raised when the user pauses or stops a running batch job."""


@dataclass(frozen=True)
class BatchEvent:
    """Progress notification emitted for Tab 5 UI updates and telemetry."""

    job_id: str
    item_id: str | None
    chapter_title: str
    stage: BatchStage | None
    status: str
    completed_items: int
    total_items: int
    message: str


@dataclass
class BatchRunSummary:
    """Final aggregate counts returned when BatchRunner.run_job finishes or pauses."""

    job_id: str
    final_status: str
    done_count: int = 0
    failed_count: int = 0
    pending_count: int = 0
    skipped_count: int = 0
    paused: bool = False
    outputs: list[Path] = field(default_factory=list)


EventCallback = Callable[[BatchEvent], None]
PauseCheck = Callable[[], bool]
PipelineFactory = Callable[[], ScriptPipeline]
TTSProviderFactory = Callable[[TTSProviderId], TTSProvider]
AlignerFactory = Callable[[], SubtitleAligner]
EncoderFactory = Callable[[], VideoEncoder]


class BatchRunner:
    """Executes a BatchJob chapter-by-chapter with SQLite checkpoints and strict GPU locking."""

    def __init__(
        self,
        db: BatchDatabase,
        *,
        projects_root: Path,
        project_store: ProjectStore,
        cache_manager: CacheManager,
        secret_store: SecretStore,
        gpu_lock: GpuLock,
        worker_manager: WorkerManager | None = None,
        ffmpeg_path: str | None = None,
        pipeline_factory: PipelineFactory | None = None,
        tts_provider_factory: TTSProviderFactory | None = None,
        aligner_factory: AlignerFactory | None = None,
        encoder_factory: EncoderFactory | None = None,
        apply_loudnorm: bool = True,
        continue_on_error: bool = True,
    ) -> None:
        self._db = db
        self._projects_root = projects_root
        self._project_store = project_store
        self._cache = cache_manager
        self._secrets = secret_store
        self._gpu_lock = gpu_lock
        self._workers = worker_manager
        self._ffmpeg_path = ffmpeg_path
        self._pipeline_factory = pipeline_factory
        self._tts_provider_factory = tts_provider_factory
        self._aligner_factory = aligner_factory
        self._encoder_factory = encoder_factory
        self._apply_loudnorm = apply_loudnorm
        self._continue_on_error = continue_on_error

        self._active_lock = threading.Lock()
        self._active_encoder: VideoEncoder | None = None

    def enqueue_chapters(
        self,
        *,
        job_name: str,
        template_path: Path,
        chapters: list[tuple[int, str, Path]],
    ) -> tuple[str, list[BatchItem]]:
        """Create a persistent BatchJob and enqueue natural-sorted chapter items."""
        if not chapters:
            raise ValueError("Danh sách chương trống — không có chương nào để nạp vào hàng đợi.")
        if not template_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file Template: {template_path}")

        job = self._db.create_job(job_name, template_path.resolve())
        items = [
            BatchItem(
                job_id=job.id,
                chapter_index=idx,
                chapter_title=title,
                source_path=str(src.resolve()),
                project_dir="",
                stage="IMPORTED",
                status="PENDING",
            )
            for idx, title, src in chapters
        ]
        self._db.add_items(items)
        return job.id, items

    def cancel_active_encoder(self) -> None:
        """Immediately terminate any active FFmpeg child when user pauses or closes app."""
        with self._active_lock:
            enc = self._active_encoder
        if enc is not None:
            enc.cancel_all()

    def run_job(
        self,
        job_id: str,
        *,
        event_cb: EventCallback | None = None,
        pause_check: PauseCheck | None = None,
    ) -> BatchRunSummary:
        """Run or resume a BatchJob, advancing every PENDING item from its last committed stage."""
        job = self._db.get_job(job_id)
        if job is None:
            raise KeyError(f"Không tìm thấy BatchJob: {job_id}")

        template = load_template(Path(job.template_path))
        self._db.recover_interrupted_items(job_id)
        self._db.update_job_status(job_id, "RUNNING")

        job_slug = f"batch-{slugify_project_name(job.name)}-{job.id[:6]}"
        job_root = self._projects_root / job_slug
        job_root.mkdir(parents=True, exist_ok=True)

        # Shared series glossary evolves safely across chapters in this batch job.
        series_glossary_path = job_root / GLOSSARY_FILENAME
        glossary_store = GlossaryStore()
        if not series_glossary_path.is_file() and template.glossary:
            glossary_store.save(series_glossary_path, template.glossary)

        items = self._db.list_items(job_id)
        total_items = len(items)
        outputs: list[Path] = []
        paused = False

        for item in items:
            if item.status in {"DONE", "SKIPPED"}:
                if item.output_video:
                    for raw in item.output_video.split(";"):
                        p = Path(raw.strip())
                        if p.is_file():
                            outputs.append(p)
                continue

            if item.status == "FAILED":
                # Failed items are skipped on plain Resume unless explicitly re-queued via Retry Failed.
                continue

            if pause_check and pause_check():
                paused = True
                break

            try:
                rendered_paths = self._process_item(
                    job_id=job_id,
                    item=item,
                    template=template,
                    job_root=job_root,
                    series_glossary_path=series_glossary_path,
                    glossary_store=glossary_store,
                    total_items=total_items,
                    event_cb=event_cb,
                    pause_check=pause_check,
                )
                outputs.extend(rendered_paths)
            except (
                BatchPausedError,
                GenerationCancelledError,
                TTSCancelledError,
                RenderCancelledError,
            ):
                # Preserve last committed stage checkpoint and leave item PENDING for seamless Resume.
                self._db.update_item(item.id, status="PENDING")
                paused = True
                self._emit(
                    event_cb,
                    job_id=job_id,
                    item_id=item.id,
                    chapter_title=item.chapter_title,
                    stage=self._current_stage(item.id),
                    status="PAUSED",
                    total_items=total_items,
                    message=f"Đã tạm dừng an toàn tại '{item.chapter_title}' (giữ nguyên checkpoint).",
                )
                break
            except Exception as exc:
                safe_err = redact_secrets(str(exc), self._secrets.active_secret_values())
                logger.warning("Batch item %s (%s) failed: %s", item.id, item.chapter_title, safe_err)
                self._db.update_item(
                    item.id,
                    status="FAILED",
                    error_message=safe_err,
                    increment_retry=True,
                )
                self._emit(
                    event_cb,
                    job_id=job_id,
                    item_id=item.id,
                    chapter_title=item.chapter_title,
                    stage=self._current_stage(item.id),
                    status="FAILED",
                    total_items=total_items,
                    message=f"Lỗi ở '{item.chapter_title}': {safe_err}",
                )
                if not self._continue_on_error:
                    break

        counts = self._db.job_counts(job_id)
        if paused:
            final_status = "PAUSED"
        elif counts["FAILED"] > 0:
            final_status = "FAILED"
        elif counts["PENDING"] > 0:
            final_status = "PAUSED"
        else:
            final_status = "COMPLETED"

        self._db.update_job_status(job_id, final_status)
        self._emit(
            event_cb,
            job_id=job_id,
            item_id=None,
            chapter_title="",
            stage=None,
            status=final_status,
            total_items=total_items,
            message=(
                f"Batch {final_status}: {counts['DONE']}/{total_items} xong"
                + (f", {counts['FAILED']} lỗi" if counts["FAILED"] else "")
                + (f", {counts['PENDING']} chờ" if counts["PENDING"] else "")
            ),
        )
        return BatchRunSummary(
            job_id=job_id,
            final_status=final_status,
            done_count=counts["DONE"],
            failed_count=counts["FAILED"],
            pending_count=counts["PENDING"],
            skipped_count=counts["SKIPPED"],
            paused=paused,
            outputs=outputs,
        )

    # ------------------------------------------------------------------
    # Per-chapter checkpointed state machine
    # ------------------------------------------------------------------

    def _process_item(
        self,
        *,
        job_id: str,
        item: BatchItem,
        template: BatchTemplate,
        job_root: Path,
        series_glossary_path: Path,
        glossary_store: GlossaryStore,
        total_items: int,
        event_cb: EventCallback | None,
        pause_check: PauseCheck | None,
    ) -> list[Path]:
        self._check_paused(pause_check)
        item = self._db.update_item(item.id, status="RUNNING", error_message=None)

        # 0. Ensure chapter project directory exists and source text is imported.
        project, project_dir = self._ensure_chapter_project(item, template, job_root)
        if item.project_dir != str(project_dir):
            item = self._db.update_item(item.id, project_dir=str(project_dir))

        def _save() -> None:
            self._project_store.save_project(
                project,
                project_dir,
                forbidden_secrets=self._secrets.active_secret_values(),
            )

        def _advance(stage: BatchStage, msg: str) -> BatchItem:
            _save()
            updated = self._db.update_item(item.id, stage=stage, status="RUNNING")
            self._emit(
                event_cb,
                job_id=job_id,
                item_id=item.id,
                chapter_title=item.chapter_title,
                stage=stage,
                status="RUNNING",
                total_items=total_items,
                message=msg,
            )
            return updated

        # Stage 1: IMPORTED -> TRANSLATED
        if stage_index(item.stage) < stage_index("TRANSLATED"):
            self._check_paused(pause_check)
            self._emit(
                event_cb,
                job_id=job_id,
                item_id=item.id,
                chapter_title=item.chapter_title,
                stage=item.stage,
                status="RUNNING",
                total_items=total_items,
                message=f"[{item.chapter_title}] Đang dịch AI Gemini...",
            )
            pipeline = self._make_pipeline()
            glossary = glossary_store.load(series_glossary_path)
            translated, suggested = pipeline.translate(
                project.source.chinese_text,
                project.ai_config,
                glossary,
                extract_glossary=True,
                cancel_check=pause_check,
            )
            project.source.translated_text = translated
            if suggested:
                merged = merge_glossary_entries(glossary, suggested)
                glossary_store.save(series_glossary_path, merged)
                glossary_store.save(project_dir / GLOSSARY_FILENAME, merged)
            item = _advance("TRANSLATED", f"[{item.chapter_title}] Đã dịch xong (checkpoint TRANSLATED).")

        # Stage 2: TRANSLATED -> REWRITTEN
        if stage_index(item.stage) < stage_index("REWRITTEN"):
            self._check_paused(pause_check)
            if template.skip_rewrite:
                project.source.rewritten_text = project.source.translated_text
            else:
                self._emit(
                    event_cb,
                    job_id=job_id,
                    item_id=item.id,
                    chapter_title=item.chapter_title,
                    stage=item.stage,
                    status="RUNNING",
                    total_items=total_items,
                    message=f"[{item.chapter_title}] Đang viết lại tránh bản quyền...",
                )
                pipeline = self._make_pipeline()
                glossary = glossary_store.load(series_glossary_path)
                project.source.rewritten_text = pipeline.rewrite(
                    project.source.translated_text,
                    project.ai_config,
                    glossary,
                    cancel_check=pause_check,
                )
            item = _advance("REWRITTEN", f"[{item.chapter_title}] Đã viết lại (checkpoint REWRITTEN).")

        # Stage 3: REWRITTEN -> POLISHED
        if stage_index(item.stage) < stage_index("POLISHED"):
            self._check_paused(pause_check)
            self._emit(
                event_cb,
                job_id=job_id,
                item_id=item.id,
                chapter_title=item.chapter_title,
                stage=item.stage,
                status="RUNNING",
                total_items=total_items,
                message=f"[{item.chapter_title}] Đang trau chuốt & tách nhịp đọc...",
            )
            pipeline = self._make_pipeline()
            source_for_polish = project.source.rewritten_text or project.source.translated_text
            polished, segments = pipeline.polish_and_segment(
                source_for_polish,
                project.ai_config,
                cancel_check=pause_check,
            )
            project.source.polished_text = polished
            project.segments = segments
            item = _advance("POLISHED", f"[{item.chapter_title}] Đã tách {len(segments)} đoạn thoại (POLISHED).")

        # Stage 4: POLISHED -> TTS_DONE
        if stage_index(item.stage) < stage_index("TTS_DONE"):
            self._check_paused(pause_check)
            self._emit(
                event_cb,
                job_id=job_id,
                item_id=item.id,
                chapter_title=item.chapter_title,
                stage=item.stage,
                status="RUNNING",
                total_items=total_items,
                message=f"[{item.chapter_title}] Đang tổng hợp giọng đọc ({project.tts_config.provider})...",
            )
            provider = self._make_tts_provider(project.tts_config.provider)
            engine = TTSEngine(self._cache, ffmpeg_path=self._ffmpeg_path)
            try:
                res = engine.synthesize_project(
                    project,
                    project_dir,
                    provider,
                    apply_loudnorm=self._apply_loudnorm,
                    cancel_check=pause_check,
                )
            finally:
                # Strictly release local GPU worker VRAM before Whisper/NVENC (6 GB RTX 4050 rule).
                if provider.requires_gpu and self._workers is not None:
                    self._workers.shutdown_all()

            item = _advance(
                "TTS_DONE",
                f"[{item.chapter_title}] Đã tạo giọng đọc {res.stitch.total_duration_ms / 1000:.1f}s "
                f"(cache: {res.cache_hits}, mới: {res.synthesized_count}).",
            )

        # Stage 5: TTS_DONE -> SUB_DONE
        if stage_index(item.stage) < stage_index("SUB_DONE"):
            self._check_paused(pause_check)
            if project.subtitle_config.enabled:
                self._emit(
                    event_cb,
                    job_id=job_id,
                    item_id=item.id,
                    chapter_title=item.chapter_title,
                    stage=item.stage,
                    status="RUNNING",
                    total_items=total_items,
                    message=f"[{item.chapter_title}] Đang căn chỉnh & xuất phụ đề SRT/ASS...",
                )
                aligner = self._make_aligner()
                try:
                    cues, used_source = aligner.generate_cues(project, project_dir)
                finally:
                    if project.subtitle_config.source == "faster_whisper" and self._workers is not None:
                        self._workers.shutdown_all()
                export_project_subtitles(project, project_dir, cues)
                sub_msg = f"[{item.chapter_title}] Đã tạo {len(cues)} dòng phụ đề ({used_source})."
            else:
                sub_msg = f"[{item.chapter_title}] Bỏ qua phụ đề theo Template (SUB_DONE)."
            item = _advance("SUB_DONE", sub_msg)

        # Stage 6: SUB_DONE -> RENDERED
        rendered_paths: list[Path] = []
        if stage_index(item.stage) < stage_index("RENDERED"):
            self._check_paused(pause_check)
            encoder = self._make_encoder()
            with self._active_lock:
                self._active_encoder = encoder
            try:
                base_slug = f"ch_{item.chapter_index:04d}_{slugify_project_name(item.chapter_title)[:40]}"
                for mode in template.export_modes:
                    self._check_paused(pause_check)
                    project.set_aspect_ratio(mode)
                    if project.subtitle_config.enabled and project.subtitle_config.cues:
                        # Re-export ASS matching exact 16:9 or 9:16 PlayResX/PlayResY & line wrap!
                        export_project_subtitles(project, project_dir, project.subtitle_config.cues)

                    suffix = "16x9" if mode == "16:9" else "9x16"
                    out_mp4 = project_dir / "exports" / f"{base_slug}_{suffix}.mp4"
                    spec = RenderSpec.from_project(
                        project,
                        project_dir,
                        output_path=out_mp4,
                    )
                    self._emit(
                        event_cb,
                        job_id=job_id,
                        item_id=item.id,
                        chapter_title=item.chapter_title,
                        stage=item.stage,
                        status="RUNNING",
                        total_items=total_items,
                        message=f"[{item.chapter_title}] Đang render {mode} ({spec.codec})...",
                    )
                    result = encoder.render(spec, cancel_check=pause_check)
                    rendered_paths.append(result.output_path)

                    # Copy companion .srt next to final .mp4 for YouTube/CapCut convenience.
                    work_srt = project_dir / "work" / "subtitles.srt"
                    if work_srt.is_file():
                        shutil.copy2(work_srt, result.output_path.with_suffix(".srt"))
            finally:
                with self._active_lock:
                    self._active_encoder = None

            _save()
            output_field = "; ".join(str(p) for p in rendered_paths)
            item = self._db.update_item(
                item.id,
                stage="RENDERED",
                status="DONE",
                output_video=output_field,
                error_message=None,
            )
            self._emit(
                event_cb,
                job_id=job_id,
                item_id=item.id,
                chapter_title=item.chapter_title,
                stage="RENDERED",
                status="DONE",
                total_items=total_items,
                message=f"[{item.chapter_title}] Hoàn tất xuất {len(rendered_paths)} video.",
            )
        elif item.output_video:
            rendered_paths = [Path(p.strip()) for p in item.output_video.split(";") if p.strip()]
            self._db.update_item(item.id, status="DONE", error_message=None)

        return rendered_paths

    # ------------------------------------------------------------------
    # Helpers & Dependency Factories
    # ------------------------------------------------------------------

    def _ensure_chapter_project(
        self,
        item: BatchItem,
        template: BatchTemplate,
        job_root: Path,
    ) -> tuple[Project, Path]:
        if item.project_dir:
            existing_dir = Path(item.project_dir)
            if (existing_dir / "project.json").is_file():
                return self._project_store.load_project(existing_dir)

        chapter_slug = f"ch-{item.chapter_index:04d}-{slugify_project_name(item.chapter_title)[:36]}"
        chapter_dir = job_root / chapter_slug
        self._project_store.ensure_project_layout(chapter_dir)

        project = Project(name=item.chapter_title)
        apply_template_to_project(
            template,
            project,
            chapter_dir,
            chapter_index=item.chapter_index,
        )
        project.source.chinese_text = load_story_file(Path(item.source_path), clean=True)
        self._project_store.save_project(
            project,
            chapter_dir,
            forbidden_secrets=self._secrets.active_secret_values(),
        )
        return project, chapter_dir

    def _make_pipeline(self) -> ScriptPipeline:
        if self._pipeline_factory is not None:
            return self._pipeline_factory()
        keys = self._secrets.get_gemini_keys()
        if not keys:
            raise RuntimeError("Chưa nhập Gemini API key trong Cài đặt → API Keys.")
        client = GeminiClient(GeminiKeyPool(keys))
        return ScriptPipeline(client, cache=self._cache)

    def _make_tts_provider(self, provider_id: TTSProviderId) -> TTSProvider:
        if self._tts_provider_factory is not None:
            return self._tts_provider_factory(provider_id)
        registry = TTSRegistry(
            self._secrets,
            worker_manager=self._workers,
            gpu_lock=self._gpu_lock,
            cache_dir=self._cache.root_dir,
            ffmpeg_path=self._ffmpeg_path,
        )
        return registry.create(provider_id)

    def _make_aligner(self) -> SubtitleAligner:
        if self._aligner_factory is not None:
            return self._aligner_factory()
        return SubtitleAligner(worker_manager=self._workers, gpu_lock=self._gpu_lock)

    def _make_encoder(self) -> VideoEncoder:
        if self._encoder_factory is not None:
            return self._encoder_factory()
        return VideoEncoder(
            ffmpeg_path=self._ffmpeg_path or "",
            gpu_lock=self._gpu_lock,
        )

    def _current_stage(self, item_id: str) -> BatchStage:
        cur = self._db.get_item(item_id)
        return cur.stage if cur is not None else "IMPORTED"

    @staticmethod
    def _check_paused(pause_check: PauseCheck | None) -> None:
        if pause_check and pause_check():
            raise BatchPausedError("Batch job paused by user.")

    def _emit(
        self,
        event_cb: EventCallback | None,
        *,
        job_id: str,
        item_id: str | None,
        chapter_title: str,
        stage: BatchStage | None,
        status: str,
        total_items: int,
        message: str,
    ) -> None:
        if event_cb is None:
            return
        counts = self._db.job_counts(job_id)
        event_cb(
            BatchEvent(
                job_id=job_id,
                item_id=item_id,
                chapter_title=chapter_title,
                stage=stage,
                status=status,
                completed_items=counts["DONE"],
                total_items=total_items,
                message=message,
            )
        )

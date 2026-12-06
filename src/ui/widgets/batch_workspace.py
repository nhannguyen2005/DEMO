"""Tab 5 workspace: Multi-chapter MMO Batch Queue with Templates, Natural Sort, Pause/Resume & Retry."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.batch.db import STAGE_LABELS_VI, BatchItem, BatchJob
from src.batch.runner import BatchEvent, BatchRunner, BatchRunSummary
from src.batch.template import (
    DEFAULT_CHAPTER_SPLIT_REGEX,
    BackgroundMode,
    BatchTemplate,
    discover_background_media,
    discover_chapter_files,
    load_template,
    save_template,
    split_story_file_to_chapters,
)
from src.core.models import AspectRatio
from src.core.project_store import slugify_project_name

logger = logging.getLogger("audio_story_studio.ui.batch_workspace")


def _open_folder_in_explorer(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(folder))  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


class _BatchSignals(QObject):
    event = Signal(object)  # BatchEvent
    finished = Signal(object)  # BatchRunSummary
    failed = Signal(str)


class _BatchWorker(QRunnable):
    """Runs BatchRunner.run_job off the Qt GUI thread so drag/UI stay responsive."""

    def __init__(
        self,
        runner: BatchRunner,
        job_id: str,
        pause_event: threading.Event,
    ) -> None:
        super().__init__()
        self.signals = _BatchSignals()
        self._runner = runner
        self._job_id = job_id
        self._pause_event = pause_event

    def run(self) -> None:
        try:
            summary = self._runner.run_job(
                self._job_id,
                event_cb=lambda ev: self.signals.event.emit(ev),
                pause_check=self._pause_event.is_set,
            )
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(summary)


class BatchWorkspace(QWidget):
    """Tab 5: Multi-chapter automation queue backed by SQLite WAL checkpoints & GpuLock."""

    status_message = Signal(str)
    open_project_requested = Signal(str)  # emits chapter project_dir path

    def __init__(
        self,
        container: AppContainer,
        *,
        runner_factory: Callable[[], BatchRunner] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._container = container
        self._runner_factory = runner_factory or container.create_batch_runner
        self._current_template_path: Path | None = None
        self._current_template: BatchTemplate | None = None
        self._current_job_id: str | None = None
        self._bg_pool_override: list[str] = []

        self._running = False
        self._pause_event = threading.Event()
        self._active_runner: BatchRunner | None = None
        self._active_worker: _BatchWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        root.addWidget(self._build_template_card())
        root.addWidget(self._build_queue_controls_card())
        root.addWidget(self._build_table_card(), 1)

        self.refresh_jobs()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------

    def _build_template_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("1. Project Template dùng chung (Không lưu API Key)")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch()

        self._export_mode_combo = QComboBox()
        self._export_mode_combo.addItem("Xuất 16:9 (YouTube)", ["16:9"])
        self._export_mode_combo.addItem("Xuất 9:16 (TikTok/Shorts)", ["9:16"])
        self._export_mode_combo.addItem("Xuất CẢ 2 (16:9 + 9:16)", ["16:9", "9:16"])

        self._bg_mode_combo = QComboBox()
        self._bg_mode_combo.addItem("Nền cố định", "fixed")
        self._bg_mode_combo.addItem("Xoay vòng thư mục nền", "rotate_folder")
        self._bg_mode_combo.addItem("Ngẫu nhiên thư mục nền", "random_folder")

        self._skip_rewrite_chk = QCheckBox("Bỏ qua viết lại AI")
        self._skip_rewrite_chk.setToolTip("Chỉ dịch + trau chuốt nhịp để chạy nhanh hơn")

        header.addWidget(QLabel("Định dạng:"))
        header.addWidget(self._export_mode_combo)
        header.addWidget(QLabel("Video nền:"))
        header.addWidget(self._bg_mode_combo)
        header.addWidget(self._skip_rewrite_chk)
        layout.addLayout(header)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._template_edit = QLineEdit()
        self._template_edit.setReadOnly(True)
        self._template_edit.setPlaceholderText(
            "Chưa chọn Template (.json). Bấm 'Lưu dự án hiện tại làm Template' hoặc 'Chọn Template...'"
        )
        self._save_tpl_btn = QPushButton("Lưu dự án hiện tại làm Template")
        self._save_tpl_btn.setProperty("primary", True)
        self._save_tpl_btn.clicked.connect(self.prompt_save_template_from_current_project)

        self._load_tpl_btn = QPushButton("Chọn Template...")
        self._load_tpl_btn.clicked.connect(self.prompt_load_template)

        self._bg_folder_btn = QPushButton("Thư mục nền xoay vòng...")
        self._bg_folder_btn.clicked.connect(self.prompt_pick_background_folder)

        row.addWidget(self._template_edit, 1)
        row.addWidget(self._bg_folder_btn)
        row.addWidget(self._save_tpl_btn)
        row.addWidget(self._load_tpl_btn)
        layout.addLayout(row)

        self._template_summary_lbl = QLabel("Gợi ý: Cấu hình 1 tập mẫu ở Tab 1–4 rồi lưu thành Template.")
        self._template_summary_lbl.setObjectName("workspaceSubheading")
        layout.addWidget(self._template_summary_lbl)
        return card

    def _build_queue_controls_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        top_row.addWidget(QLabel("Job hàng loạt:"))
        self._job_combo = QComboBox()
        self._job_combo.setMinimumWidth(260)
        self._job_combo.currentIndexChanged.connect(self._on_job_selected)
        top_row.addWidget(self._job_combo, 1)

        self._import_folder_btn = QPushButton("+ Nạp thư mục chương")
        self._import_folder_btn.clicked.connect(self.prompt_import_folder)
        self._split_file_btn = QPushButton("+ Tách từ 1 file lớn (Regex)")
        self._split_file_btn.clicked.connect(self.prompt_split_single_file)
        self._delete_job_btn = QPushButton("Xóa Job")
        self._delete_job_btn.clicked.connect(self.delete_current_job)

        top_row.addWidget(self._import_folder_btn)
        top_row.addWidget(self._split_file_btn)
        top_row.addWidget(self._delete_job_btn)
        layout.addLayout(top_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self._start_btn = QPushButton("▶ Chạy / Tiếp tục (Resume)")
        self._start_btn.setProperty("primary", True)
        self._start_btn.clicked.connect(self.start_or_resume_job)

        self._pause_btn = QPushButton("⏸ Tạm dừng (Pause)")
        self._pause_btn.setEnabled(False)
        self._pause_btn.clicked.connect(self.pause_job)

        self._retry_btn = QPushButton("↻ Chạy lại chương lỗi")
        self._retry_btn.clicked.connect(self.retry_failed_items)

        self._skip_btn = QPushButton("Bỏ qua chương đang chọn")
        self._skip_btn.clicked.connect(self.toggle_skip_selected)

        self._open_chapter_btn = QPushButton("Mở chương vào Editor")
        self._open_chapter_btn.clicked.connect(self.open_selected_chapter_project)

        self._open_out_btn = QPushButton("Mở thư mục xuất")
        self._open_out_btn.clicked.connect(self.open_selected_output_folder)

        action_row.addWidget(self._start_btn)
        action_row.addWidget(self._pause_btn)
        action_row.addWidget(self._retry_btn)
        action_row.addWidget(self._skip_btn)
        action_row.addWidget(self._open_chapter_btn)
        action_row.addWidget(self._open_out_btn)
        action_row.addStretch()
        layout.addLayout(action_row)

        prog_row = QHBoxLayout()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_label = QLabel("Sẵn sàng · GPU lock: max_gpu_workers=1 (an toàn 6 GB VRAM)")
        self._progress_label.setObjectName("workspaceSubheading")
        prog_row.addWidget(self._progress_bar, 1)
        prog_row.addWidget(self._progress_label, 1)
        layout.addLayout(prog_row)
        return card

    def _build_table_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["#", "Tên chương", "Checkpoint hiện tại", "Trạng thái", "Thử lại", "Video xuất / Ghi chú lỗi"]
        )
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._table.setColumnWidth(1, 240)
        layout.addWidget(self._table)
        return card

    # ------------------------------------------------------------------
    # Template Management
    # ------------------------------------------------------------------

    def prompt_pick_background_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục chứa video/ảnh nền để xoay vòng",
            str(self._container.base_dir),
        )
        if not folder:
            return
        found = discover_background_media(Path(folder))
        if not found:
            QMessageBox.information(
                self,
                "Không có file media",
                "Không tìm thấy video (.mp4/.mov/...) hoặc ảnh (.png/.jpg) trong thư mục đã chọn.",
            )
            return
        self._bg_pool_override = found
        if self._bg_mode_combo.currentData() == "fixed":
            idx = self._bg_mode_combo.findData("rotate_folder")
            if idx >= 0:
                self._bg_mode_combo.setCurrentIndex(idx)
        self._template_summary_lbl.setText(
            f"Đã chọn {len(found)} file nền xoay vòng từ {folder}. Hãy bấm 'Lưu dự án hiện tại làm Template' để ghi vào Template."
        )
        self.status_message.emit(f"Đã nạp {len(found)} file nền cho Template.")

    def save_template_from_current_project(
        self,
        target_path: Path,
        *,
        name: str | None = None,
    ) -> BatchTemplate:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is None:
            raise RuntimeError("Hãy mở hoặc tạo một dự án mẫu trước khi lưu Template.")

        modes: list[AspectRatio] = list(self._export_mode_combo.currentData() or ["16:9"])
        bg_mode: BackgroundMode = self._bg_mode_combo.currentData() or "fixed"
        template = BatchTemplate.from_project(
            project,
            project_dir,
            name=name or f"Template — {project.name}",
            export_modes=modes,
            background_mode=bg_mode,
            background_pool=self._bg_pool_override if self._bg_pool_override else None,
            skip_rewrite=self._skip_rewrite_chk.isChecked(),
        )
        save_template(
            template,
            target_path,
            forbidden_secrets=self._container.secret_store.active_secret_values(),
        )
        self.set_template(target_path, template)
        return template

    def prompt_save_template_from_current_project(self) -> None:
        if self._container.current_project is None:
            QMessageBox.information(
                self,
                "Chưa có dự án mẫu",
                "Hãy mở hoặc cấu hình 1 dự án mẫu (Tab 1–4) rồi lưu thành Template.",
            )
            return
        default_name = f"{slugify_project_name(self._container.current_project.name)}.template.json"
        default_path = self._container.templates_root_path() / default_name
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu Batch Project Template (không chứa API key)",
            str(default_path),
            "Batch Template (*.json)",
        )
        if not chosen:
            return
        try:
            self.save_template_from_current_project(Path(chosen))
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi lưu Template", str(exc))
            return
        self.status_message.emit(f"Đã lưu Template an toàn (không có API key): {chosen}")

    def prompt_load_template(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Batch Template (.json)",
            str(self._container.templates_root_path()),
            "Batch Template (*.json)",
        )
        if not chosen:
            return
        try:
            tpl = load_template(Path(chosen))
        except Exception as exc:
            QMessageBox.critical(self, "Không đọc được Template", str(exc))
            return
        self.set_template(Path(chosen), tpl)
        self.status_message.emit(f"Đã nạp Template: {tpl.name}")

    def set_template(self, path: Path, template: BatchTemplate) -> None:
        self._current_template_path = path.resolve()
        self._current_template = template
        self._template_edit.setText(str(self._current_template_path))
        modes_txt = " + ".join(template.export_modes)
        self._template_summary_lbl.setText(
            f"Template: {template.name} · Model AI: {template.ai_config.model} · "
            f"TTS: {template.tts_config.provider} · Xuất: {modes_txt} · "
            f"Nền ({template.background_mode}): {len(template.background_pool)} file · "
            f"Glossary: {len(template.glossary)} mục"
        )

    # ------------------------------------------------------------------
    # Enqueue Chapters (Folder Natural Sort / Regex Splitter)
    # ------------------------------------------------------------------

    def enqueue_folder(self, folder: Path, *, job_name: str | None = None) -> str:
        if self._current_template_path is None or not self._current_template_path.is_file():
            raise RuntimeError("Vui lòng chọn hoặc lưu Project Template (.json) trước khi nạp chương.")
        chapters = discover_chapter_files(folder)
        if not chapters:
            raise ValueError(f"Không tìm thấy file .txt/.docx/.epub nào trong: {folder}")
        runner = self._runner_factory()
        job_id, items = runner.enqueue_chapters(
            job_name=job_name or folder.name,
            template_path=self._current_template_path,
            chapters=chapters,
        )
        self.refresh_jobs(select_job_id=job_id)
        self.status_message.emit(f"Đã nạp {len(items)} chương (natural sort) vào hàng đợi.")
        return job_id

    def prompt_import_folder(self) -> None:
        if self._current_template_path is None:
            QMessageBox.information(
                self,
                "Thiếu Template",
                "Hãy lưu dự án hiện tại làm Template hoặc chọn file Template (.json) trước.",
            )
            return
        folder = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục chứa các file chương (.txt / .docx / .epub)",
            str(self._container.base_dir),
        )
        if not folder:
            return
        try:
            self.enqueue_folder(Path(folder))
        except Exception as exc:
            QMessageBox.warning(self, "Không thể nạp thư mục chương", str(exc))

    def enqueue_split_file(
        self,
        source_file: Path,
        *,
        pattern: str = DEFAULT_CHAPTER_SPLIT_REGEX,
        job_name: str | None = None,
    ) -> str:
        if self._current_template_path is None or not self._current_template_path.is_file():
            raise RuntimeError("Vui lòng chọn hoặc lưu Project Template (.json) trước khi tách chương.")
        split_dir = (
            self._container.data_root_path()
            / "batch_splits"
            / slugify_project_name(source_file.stem)
        )
        chapters = split_story_file_to_chapters(source_file, split_dir, pattern=pattern)
        runner = self._runner_factory()
        job_id, items = runner.enqueue_chapters(
            job_name=job_name or source_file.stem,
            template_path=self._current_template_path,
            chapters=chapters,
        )
        self.refresh_jobs(select_job_id=job_id)
        self.status_message.emit(f"Đã tách {len(items)} chương từ '{source_file.name}' vào hàng đợi.")
        return job_id

    def prompt_split_single_file(self) -> None:
        if self._current_template_path is None:
            QMessageBox.information(
                self,
                "Thiếu Template",
                "Hãy lưu dự án hiện tại làm Template hoặc chọn file Template (.json) trước.",
            )
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn 1 file truyện lớn nhiều chương (.txt / .docx / .epub)",
            str(self._container.base_dir),
            "Story Files (*.txt *.docx *.epub)",
        )
        if not chosen:
            return
        regex, ok = QInputDialog.getText(
            self,
            "Biểu thức tách chương (Regex)",
            "Regex nhận diện tiêu đề chương (mặc định hỗ trợ 第X章, Chương X, Chapter X):",
            text=DEFAULT_CHAPTER_SPLIT_REGEX,
        )
        if not ok or not regex.strip():
            return
        try:
            self.enqueue_split_file(Path(chosen), pattern=regex.strip())
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi tách chương", str(exc))

    # ------------------------------------------------------------------
    # Queue Display & Controls
    # ------------------------------------------------------------------

    def refresh_jobs(self, *, select_job_id: str | None = None) -> None:
        target_id = select_job_id or self._current_job_id
        jobs: list[BatchJob] = self._container.batch_db.list_jobs()

        self._job_combo.blockSignals(True)
        self._job_combo.clear()
        chosen_idx = -1
        for i, job in enumerate(jobs):
            counts = self._container.batch_db.job_counts(job.id)
            label = f"{job.name} [{job.status} · {counts['DONE']}/{counts['total']}]"
            self._job_combo.addItem(label, job.id)
            if job.id == target_id:
                chosen_idx = i
        if jobs:
            if chosen_idx < 0:
                chosen_idx = 0
            self._job_combo.setCurrentIndex(chosen_idx)
            self._current_job_id = str(self._job_combo.currentData())
        else:
            self._current_job_id = None
        self._job_combo.blockSignals(False)

        self.refresh_current_job_table()

    def _on_job_selected(self, _index: int) -> None:
        data = self._job_combo.currentData()
        self._current_job_id = str(data) if data else None
        self.refresh_current_job_table()

    def refresh_current_job_table(self) -> None:
        self._table.setRowCount(0)
        if not self._current_job_id:
            self._progress_bar.setValue(0)
            return

        job = self._container.batch_db.get_job(self._current_job_id)
        if job is not None and not self._current_template_path:
            tpl_p = Path(job.template_path)
            if tpl_p.is_file():
                try:
                    self.set_template(tpl_p, load_template(tpl_p))
                except Exception as exc:
                    logger.warning("Failed to preload job template %s: %s", tpl_p, exc)

        items: list[BatchItem] = self._container.batch_db.list_items(self._current_job_id)
        self._table.setRowCount(len(items))
        done_cnt = 0

        for row_idx, item in enumerate(items):
            if item.status == "DONE":
                done_cnt += 1

            idx_cell = QTableWidgetItem(str(item.chapter_index))
            idx_cell.setData(Qt.ItemDataRole.UserRole, item.id)
            idx_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            title_cell = QTableWidgetItem(item.chapter_title)
            stage_label = f"{item.stage} ({STAGE_LABELS_VI.get(item.stage, item.stage)})"
            stage_cell = QTableWidgetItem(stage_label)

            status_cell = QTableWidgetItem(item.status)
            status_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if item.status == "DONE":
                status_cell.setForeground(QColor("#34D399"))
            elif item.status == "FAILED":
                status_cell.setForeground(QColor("#F87171"))
            elif item.status == "RUNNING":
                status_cell.setForeground(QColor("#60A5FA"))
            elif item.status == "SKIPPED":
                status_cell.setForeground(QColor("#94A3B8"))

            retry_cell = QTableWidgetItem(str(item.retry_count))
            retry_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            detail_text = item.error_message or item.output_video or item.source_path
            detail_cell = QTableWidgetItem(detail_text)
            detail_cell.setToolTip(detail_text)

            self._table.setItem(row_idx, 0, idx_cell)
            self._table.setItem(row_idx, 1, title_cell)
            self._table.setItem(row_idx, 2, stage_cell)
            self._table.setItem(row_idx, 3, status_cell)
            self._table.setItem(row_idx, 4, retry_cell)
            self._table.setItem(row_idx, 5, detail_cell)

        pct = int(round((done_cnt / len(items)) * 100)) if items else 0
        self._progress_bar.setValue(pct)

    def _selected_item(self) -> BatchItem | None:
        row = self._table.currentRow()
        if row < 0:
            return None
        cell = self._table.item(row, 0)
        if cell is None:
            return None
        item_id = cell.data(Qt.ItemDataRole.UserRole)
        return self._container.batch_db.get_item(str(item_id)) if item_id else None

    def start_or_resume_job(self) -> None:
        if self._running:
            return
        if not self._current_job_id:
            QMessageBox.information(self, "Chưa có Job", "Hãy nạp thư mục chương vào hàng đợi trước.")
            return

        self._running = True
        self._pause_event.clear()
        self._set_running_ui(True)

        runner = self._runner_factory()
        self._active_runner = runner
        worker = _BatchWorker(runner, self._current_job_id, self._pause_event)
        worker.signals.event.connect(self._on_batch_event)
        worker.signals.finished.connect(self._on_batch_finished)
        worker.signals.failed.connect(self._on_batch_failed)
        self._active_worker = worker
        QThreadPool.globalInstance().start(worker)

    def pause_job(self) -> None:
        if not self._running:
            return
        self._pause_event.set()
        if self._active_runner is not None:
            self._active_runner.cancel_active_encoder()
        self._progress_label.setText("Đang tạm dừng an toàn và lưu checkpoint...")
        self.status_message.emit("Đã gửi lệnh tạm dừng Batch Queue (giữ nguyên checkpoint).")

    def retry_failed_items(self) -> None:
        if self._running or not self._current_job_id:
            return
        reset_cnt = self._container.batch_db.reset_failed_items_for_retry(self._current_job_id)
        if reset_cnt == 0:
            self.status_message.emit("Không có chương nào bị lỗi để chạy lại.")
            return
        self.refresh_jobs(select_job_id=self._current_job_id)
        self.status_message.emit(f"Đã đặt lại {reset_cnt} chương lỗi về PENDING tại checkpoint gần nhất.")
        self.start_or_resume_job()

    def toggle_skip_selected(self) -> None:
        if self._running:
            return
        item = self._selected_item()
        if item is None:
            return
        if item.status == "SKIPPED":
            self._container.batch_db.unskip_item(item.id)
        else:
            self._container.batch_db.skip_item(item.id)
        self.refresh_jobs(select_job_id=self._current_job_id)

    def delete_current_job(self) -> None:
        if self._running or not self._current_job_id:
            return
        self._container.batch_db.delete_job(self._current_job_id)
        self._current_job_id = None
        self.refresh_jobs()
        self.status_message.emit("Đã xóa Batch Job khỏi hàng đợi (không xóa file đã xuất).")

    def open_selected_chapter_project(self) -> None:
        item = self._selected_item()
        if item is None or not item.project_dir or not Path(item.project_dir).is_dir():
            QMessageBox.information(
                self,
                "Chưa có thư mục dự án",
                "Chương này chưa được khởi tạo project.json. Hãy chạy hàng đợi trước.",
            )
            return
        self.open_project_requested.emit(item.project_dir)

    def open_selected_output_folder(self) -> None:
        item = self._selected_item()
        if item is not None and item.output_video:
            first_out = Path(item.output_video.split(";")[0].strip())
            if first_out.parent.is_dir():
                _open_folder_in_explorer(first_out.parent)
                return
        if item is not None and item.project_dir and Path(item.project_dir).is_dir():
            _open_folder_in_explorer(Path(item.project_dir) / "exports")
            return
        _open_folder_in_explorer(self._container.projects_root_path())

    def stop_if_running(self) -> None:
        """Called on app close to pause cleanly and terminate active FFmpeg subprocesses."""
        if self._running:
            self.pause_job()

    # ------------------------------------------------------------------
    # Async Callbacks
    # ------------------------------------------------------------------

    def _on_batch_event(self, ev: BatchEvent) -> None:
        self._progress_label.setText(ev.message)
        self.refresh_current_job_table()

    def _on_batch_finished(self, summary: BatchRunSummary) -> None:
        self._running = False
        self._active_runner = None
        self._active_worker = None
        self._set_running_ui(False)
        self.refresh_jobs(select_job_id=summary.job_id)
        msg = (
            f"Hoàn tất Batch ({summary.final_status}): {summary.done_count} xong, "
            f"{summary.failed_count} lỗi, {summary.pending_count} đang chờ."
        )
        self._progress_label.setText(msg)
        self.status_message.emit(msg)

    def _on_batch_failed(self, error_msg: str) -> None:
        self._running = False
        self._active_runner = None
        self._active_worker = None
        self._set_running_ui(False)
        self.refresh_jobs(select_job_id=self._current_job_id)
        self._progress_label.setText(f"Lỗi hệ thống Batch: {error_msg}")
        self.status_message.emit(f"Batch dừng do lỗi: {error_msg}")

    def _set_running_ui(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._pause_btn.setEnabled(running)
        self._retry_btn.setEnabled(not running)
        self._skip_btn.setEnabled(not running)
        self._import_folder_btn.setEnabled(not running)
        self._split_file_btn.setEnabled(not running)
        self._delete_job_btn.setEnabled(not running)
        self._job_combo.setEnabled(not running)


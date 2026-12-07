"""Tab 1 workspace: Chinese import, Gemini Translate/Rewrite/Polish, 3-col Diff, Glossary & Segments."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.ai.gemini_client import GeminiClient, GenerationCancelledError, TextGenerator
from src.ai.glossary import GlossaryStore, merge_glossary_entries
from src.ai.importer import clean_chinese_source, load_story_file
from src.ai.key_pool import GeminiKeyPool
from src.ai.pacing import parse_script_to_segments
from src.ai.pipeline import (
    FullPipelineResult,
    PipelineProgress,
    PipelineStats,
    ScriptPipeline,
    compute_diff_summary,
)
from src.app.container import AppContainer
from src.core.api_probe import (
    ApiCheckResult,
    check_gemini_key_pool,
    format_check_results,
    list_gemini_models,
)
from src.core.models import AIConfig, GlossaryEntry, RewriteLevel, Segment

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-pro-latest",
    "gemini-3.1-pro-preview",
)

REWRITE_LEVEL_ITEMS: tuple[tuple[str, RewriteLevel], ...] = (
    ("Nhẹ (Light — giữ sát gốc)", "light"),
    ("Trung bình (Medium — khuyên dùng)", "medium"),
    ("Sâu (Deep — kể chuyện / review)", "deep"),
)

GLOSSARY_CATEGORIES: tuple[str, ...] = ("character", "term", "title", "location", "other")


class _WorkerSignals(QObject):
    progress = Signal(object)
    finished = Signal(str, object)
    failed = Signal(str)
    cancelled = Signal()


class _PipelineRunnable(QRunnable):
    """Runs Gemini pipeline stages off the Qt main thread with cancel support."""

    def __init__(
        self,
        task_name: str,
        fn: Callable[[Callable[[PipelineProgress], None], Callable[[], bool]], Any],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.task_name = task_name
        self._fn = fn
        self._cancel_event = cancel_event
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn(
                lambda prog: self.signals.progress.emit(prog),
                self._cancel_event.is_set,
            )
        except GenerationCancelledError:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(self.task_name, result)


class ScriptWorkspace(QWidget):
    """Complete Tab 1 workspace for MMO Chinese-to-Vietnamese AI script preparation."""

    project_modified = Signal()
    status_message = Signal(str)

    def __init__(
        self,
        container: AppContainer,
        *,
        generator_factory: Callable[[], TextGenerator] | None = None,
        api_checker: Callable[[list[str]], list[ApiCheckResult]] | None = None,
        model_lister: Callable[[str], list[str]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._container = container
        self._generator_factory = generator_factory
        self._api_checker = api_checker or check_gemini_key_pool
        self._model_lister = model_lister or list_gemini_models
        self._glossary_store = GlossaryStore()
        self._glossary_entries: list[GlossaryEntry] = []
        self._pending_suggestions: list[GlossaryEntry] = []
        self._segments: list[Segment] = []
        self._rewritten_cache_text = ""
        self._polished_cache_text = ""
        self._syncing_ui = False
        self._cancel_event = threading.Event()
        self._running = False
        self._active_worker: _PipelineRunnable | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        root.addWidget(self._build_controls_panel())

        self._sub_tabs = QTabWidget()
        self._sub_tabs.addTab(self._build_three_step_tab(), "Biên soạn 3 bước")
        self._sub_tabs.addTab(self._build_diff_tab(), "So sánh đối chiếu (Diff 3 cột)")
        self._sub_tabs.addTab(self._build_glossary_tab(), "Từ điển Glossary")
        self._sub_tabs.addTab(self._build_segments_tab(), "Phân đoạn nhịp (Segments)")
        self._sub_tabs.currentChanged.connect(self._on_subtab_changed)
        root.addWidget(self._sub_tabs, 1)

        self.load_from_project()

    def _build_controls_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("workspaceCard")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)

        # Row 1: Source import + AI config controls
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self._import_btn = QPushButton("Nhập truyện (.txt/.docx/.epub)")
        self._import_btn.clicked.connect(self.prompt_import_file)
        row1.addWidget(self._import_btn)

        self._clean_cn_btn = QPushButton("Dọn rác web Trung")
        self._clean_cn_btn.clicked.connect(self.clean_source_text)
        row1.addWidget(self._clean_cn_btn)

        row1.addSpacing(8)
        row1.addWidget(QLabel("Model:"))
        self._model_combo = QComboBox()
        self._model_combo.setEditable(True)
        for model_name in DEFAULT_GEMINI_MODELS:
            self._model_combo.addItem(model_name)
        self._model_combo.setMinimumWidth(185)
        self._model_combo.currentTextChanged.connect(self._sync_config_to_project)
        row1.addWidget(self._model_combo)

        self._load_models_btn = QPushButton("Tải model")
        self._load_models_btn.setToolTip("Lấy danh sách model Gemini đang hoạt động từ API key của bạn (0 token)")
        self._load_models_btn.clicked.connect(self.refresh_gemini_models)
        row1.addWidget(self._load_models_btn)

        row1.addWidget(QLabel("Tránh bản quyền:"))
        self._rewrite_combo = QComboBox()
        for label, level in REWRITE_LEVEL_ITEMS:
            self._rewrite_combo.addItem(label, level)
        self._rewrite_combo.setCurrentIndex(1)
        self._rewrite_combo.currentIndexChanged.connect(self._sync_config_to_project)
        row1.addWidget(self._rewrite_combo)

        row1.addWidget(QLabel("Phong cách:"))
        self._style_edit = QLineEdit("kể chuyện đêm khuya truyền cảm")
        self._style_edit.setMinimumWidth(200)
        self._style_edit.textChanged.connect(self._sync_config_to_project)
        row1.addWidget(self._style_edit, 1)

        self._check_api_btn = QPushButton("Kiểm tra API Key")
        self._check_api_btn.setToolTip("Kiểm tra kết nối Gemini API Key đang lưu (miễn phí 0 token)")
        self._check_api_btn.clicked.connect(self.check_gemini_connection)
        row1.addWidget(self._check_api_btn)
        outer.addLayout(row1)

        # Row 2: Pipeline stage actions + live progress
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self._translate_btn = QPushButton("1. Dịch Trung→Việt")
        self._translate_btn.clicked.connect(self.run_translate)
        row2.addWidget(self._translate_btn)

        self._rewrite_btn = QPushButton("2. Viết lại tránh bản quyền")
        self._rewrite_btn.clicked.connect(self.run_rewrite)
        row2.addWidget(self._rewrite_btn)

        self._polish_btn = QPushButton("3. Trau chuốt & Tách nhịp")
        self._polish_btn.clicked.connect(self.run_polish)
        row2.addWidget(self._polish_btn)

        self._run_all_btn = QPushButton("Chạy tất cả (1→3)")
        self._run_all_btn.setProperty("primary", True)
        self._run_all_btn.clicked.connect(self.run_full_pipeline)
        row2.addWidget(self._run_all_btn)

        self._cancel_btn = QPushButton("Hủy")
        self._cancel_btn.setProperty("danger", True)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.cancel_running_task)
        row2.addWidget(self._cancel_btn)

        row2.addSpacing(8)
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedWidth(150)
        self._progress_bar.setTextVisible(True)
        row2.addWidget(self._progress_bar)

        self._progress_label = QLabel("Sẵn sàng")
        self._progress_label.setObjectName("workspaceSubheading")
        row2.addWidget(self._progress_label, 1)
        outer.addLayout(row2)

        return panel

    def _build_three_step_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Column 1: Chinese source
        col1 = QWidget()
        col1_l = QVBoxLayout(col1)
        col1_l.setContentsMargins(0, 0, 4, 0)
        col1_hdr = QHBoxLayout()
        col1_title = QLabel("1. Truyện Trung gốc")
        col1_title.setObjectName("sectionTitle")
        self._cn_count_label = QLabel("0 ký tự")
        self._cn_count_label.setObjectName("projectPathLabel")
        col1_hdr.addWidget(col1_title)
        col1_hdr.addStretch()
        col1_hdr.addWidget(self._cn_count_label)
        col1_l.addLayout(col1_hdr)

        self._cn_edit = QPlainTextEdit()
        self._cn_edit.setPlaceholderText("Dán chương truyện tiếng Trung hoặc bấm 'Nhập truyện'...")
        self._cn_edit.textChanged.connect(self._on_cn_changed)
        col1_l.addWidget(self._cn_edit, 1)
        splitter.addWidget(col1)

        # Column 2: Raw Vietnamese translation
        col2 = QWidget()
        col2_l = QVBoxLayout(col2)
        col2_l.setContentsMargins(4, 0, 4, 0)
        col2_hdr = QHBoxLayout()
        col2_title = QLabel("2. Bản dịch thô (VI)")
        col2_title.setObjectName("sectionTitle")
        self._trans_count_label = QLabel("0 từ")
        self._trans_count_label.setObjectName("projectPathLabel")
        col2_hdr.addWidget(col2_title)
        col2_hdr.addStretch()
        col2_hdr.addWidget(self._trans_count_label)
        col2_l.addLayout(col2_hdr)

        self._translated_edit = QPlainTextEdit()
        self._translated_edit.setPlaceholderText("Bản dịch từ Gemini AI sẽ xuất hiện tại đây (có thể sửa tay)...")
        self._translated_edit.textChanged.connect(self._on_translated_changed)
        col2_l.addWidget(self._translated_edit, 1)
        splitter.addWidget(col2)

        # Column 3: Rewritten / Polished audio script
        col3 = QWidget()
        col3_l = QVBoxLayout(col3)
        col3_l.setContentsMargins(4, 0, 0, 0)
        col3_hdr = QHBoxLayout()
        col3_title = QLabel("3. Kịch bản hoàn thiện")
        col3_title.setObjectName("sectionTitle")
        self._script_view_combo = QComboBox()
        self._script_view_combo.addItem("Bản Trau chuốt [pause]", "polished")
        self._script_view_combo.addItem("Bản Viết lại (Rewrite)", "rewritten")
        self._script_view_combo.currentIndexChanged.connect(self._on_script_mode_switched)
        col3_hdr.addWidget(col3_title)
        col3_hdr.addStretch()
        col3_hdr.addWidget(self._script_view_combo)
        col3_l.addLayout(col3_hdr)

        self._final_edit = QPlainTextEdit()
        self._final_edit.setPlaceholderText(
            "Kịch bản viết lại tránh bản quyền / trau chuốt có thẻ [pause:0.8s]..."
        )
        self._final_edit.textChanged.connect(self._on_final_script_changed)
        col3_l.addWidget(self._final_edit, 1)

        pause_bar = QHBoxLayout()
        pause_bar.setSpacing(6)
        p04 = QPushButton("+ [pause:0.4s]")
        p04.clicked.connect(lambda: self._insert_pause_tag("0.4s"))
        p08 = QPushButton("+ [pause:0.8s]")
        p08.clicked.connect(lambda: self._insert_pause_tag("0.8s"))
        p15 = QPushButton("+ [pause:1.5s]")
        p15.clicked.connect(lambda: self._insert_pause_tag("1.5s"))
        reparse_btn = QPushButton("Tách lại Segments")
        reparse_btn.clicked.connect(self.rebuild_segments_from_polished)
        pause_bar.addWidget(p04)
        pause_bar.addWidget(p08)
        pause_bar.addWidget(p15)
        pause_bar.addStretch()
        pause_bar.addWidget(reparse_btn)
        col3_l.addLayout(pause_bar)

        splitter.addWidget(col3)
        splitter.setSizes([340, 360, 420])
        layout.addWidget(splitter, 1)
        return tab

    def _build_diff_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("So sánh Bản dịch thô với:"))
        self._diff_target_combo = QComboBox()
        self._diff_target_combo.addItem("Bản Viết lại tránh bản quyền", "rewritten")
        self._diff_target_combo.addItem("Bản Trau chuốt hoàn thiện", "polished")
        self._diff_target_combo.currentIndexChanged.connect(self.refresh_diff_view)
        hdr.addWidget(self._diff_target_combo)

        self._diff_stats_label = QLabel("Khác biệt: 0.0%")
        self._diff_stats_label.setProperty("pill", "info")
        hdr.addSpacing(8)
        hdr.addWidget(self._diff_stats_label)
        hdr.addStretch()

        refresh_btn = QPushButton("Cập nhật Diff")
        refresh_btn.clicked.connect(self.refresh_diff_view)
        hdr.addWidget(refresh_btn)
        layout.addLayout(hdr)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._diff_cn_view = QPlainTextEdit()
        self._diff_cn_view.setReadOnly(True)
        self._diff_cn_view.setPlaceholderText("Bản Trung gốc...")

        self._diff_left_view = QTextBrowser()
        self._diff_right_view = QTextBrowser()

        for title_text, widget in (
            ("Bản Trung gốc", self._diff_cn_view),
            ("Bản dịch thô (đỏ/vàng: đã đổi hoặc lược bỏ)", self._diff_left_view),
            ("Kịch bản mới (xanh: đã viết lại / bổ sung)", self._diff_right_view),
        ):
            col = QWidget()
            col_l = QVBoxLayout(col)
            col_l.setContentsMargins(2, 0, 2, 0)
            lbl = QLabel(title_text)
            lbl.setObjectName("sectionTitle")
            col_l.addWidget(lbl)
            col_l.addWidget(widget, 1)
            splitter.addWidget(col)

        splitter.setSizes([320, 400, 400])
        layout.addWidget(splitter, 1)
        return tab

    def _build_glossary_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # AI suggestion strip (visible when new terms are detected)
        self._suggestion_frame = QFrame()
        self._suggestion_frame.setObjectName("infoCard")
        sug_l = QHBoxLayout(self._suggestion_frame)
        sug_l.setContentsMargins(10, 8, 10, 8)
        self._suggestion_label = QLabel("")
        apply_sug_btn = QPushButton("Gộp gợi ý vào Glossary")
        apply_sug_btn.setProperty("primary", True)
        apply_sug_btn.clicked.connect(self.apply_suggested_glossary)
        dismiss_sug_btn = QPushButton("Bỏ qua")
        dismiss_sug_btn.clicked.connect(self._dismiss_suggestions)
        sug_l.addWidget(self._suggestion_label, 1)
        sug_l.addWidget(apply_sug_btn)
        sug_l.addWidget(dismiss_sug_btn)
        self._suggestion_frame.setVisible(False)
        layout.addWidget(self._suggestion_frame)

        toolbar = QHBoxLayout()
        add_btn = QPushButton("+ Thêm thuật ngữ")
        add_btn.clicked.connect(self._add_glossary_row)
        remove_btn = QPushButton("Xóa dòng chọn")
        remove_btn.clicked.connect(self._remove_selected_glossary_rows)
        save_btn = QPushButton("Lưu Glossary")
        save_btn.setProperty("primary", True)
        save_btn.clicked.connect(self.save_glossary)
        toolbar.addWidget(add_btn)
        toolbar.addWidget(remove_btn)
        toolbar.addStretch()
        toolbar.addWidget(save_btn)
        layout.addLayout(toolbar)

        self._glossary_table = QTableWidget(0, 4)
        self._glossary_table.setHorizontalHeaderLabels(
            ["Tiếng Trung (Source)", "Tiếng Việt (Target)", "Phân loại", "Ghi chú / Xưng hô"]
        )
        header = self._glossary_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._glossary_table, 1)
        return tab

    def _build_segments_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        self._segments_summary_label = QLabel("Tổng: 0 đoạn thoại")
        self._segments_summary_label.setObjectName("sectionTitle")
        rebuild_btn = QPushButton("Đồng bộ từ Kịch bản [pause]")
        rebuild_btn.clicked.connect(self.rebuild_segments_from_polished)
        bar.addWidget(self._segments_summary_label, 1)
        bar.addWidget(rebuild_btn)
        layout.addLayout(bar)

        self._segments_table = QTableWidget(0, 5)
        self._segments_table.setHorizontalHeaderLabels(
            ["#", "Nội dung thoại", "Nghỉ trước (ms)", "Nghỉ sau (ms)", "Số từ"]
        )
        header = self._segments_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self._segments_table.itemChanged.connect(self._on_segment_cell_changed)
        layout.addWidget(self._segments_table, 1)
        return tab

    # ------------------------------------------------------------------
    # Project & Glossary synchronization
    # ------------------------------------------------------------------

    def load_from_project(self) -> None:
        self._syncing_ui = True
        try:
            project = self._container.current_project
            project_dir = self._container.current_project_dir
            if project is None:
                self._cn_edit.setPlainText("")
                self._translated_edit.setPlainText("")
                self._rewritten_cache_text = ""
                self._polished_cache_text = ""
                self._final_edit.setPlainText("")
                self._glossary_entries = []
                self._segments = []
            else:
                self._cn_edit.setPlainText(project.source.chinese_text)
                self._translated_edit.setPlainText(project.source.translated_text)
                self._rewritten_cache_text = project.source.rewritten_text
                self._polished_cache_text = project.source.polished_text
                self._show_active_script_mode()

                self._model_combo.setCurrentText(project.ai_config.model)
                idx = self._rewrite_combo.findData(project.ai_config.rewrite_level)
                if idx >= 0:
                    self._rewrite_combo.setCurrentIndex(idx)
                self._style_edit.setText(project.ai_config.storytelling_style)

                if project_dir is not None:
                    gloss_path = project_dir / project.ai_config.glossary_path
                    self._glossary_entries = self._glossary_store.load(gloss_path)
                else:
                    self._glossary_entries = []
                self._segments = list(project.segments)

            self._populate_glossary_table()
            self._populate_segments_table()
            self._update_counters()
            self.refresh_diff_view()
        finally:
            self._syncing_ui = False

    def _current_ai_config(self) -> AIConfig:
        base = (
            self._container.current_project.ai_config
            if self._container.current_project is not None
            else AIConfig()
        )
        level: RewriteLevel = self._rewrite_combo.currentData() or "medium"
        return base.model_copy(
            update={
                "model": self._model_combo.currentText().strip() or "gemini-2.5-flash",
                "rewrite_level": level,
                "storytelling_style": self._style_edit.text().strip()
                or "kể chuyện đêm khuya truyền cảm",
            }
        )

    def _sync_config_to_project(self) -> None:
        if self._syncing_ui or self._container.current_project is None:
            return
        self._container.current_project.ai_config = self._current_ai_config()
        self.project_modified.emit()

    def _on_cn_changed(self) -> None:
        if self._syncing_ui:
            return
        text = self._cn_edit.toPlainText()
        if self._container.current_project is not None:
            self._container.current_project.source.chinese_text = text
            self.project_modified.emit()
        self._update_counters()

    def _on_translated_changed(self) -> None:
        if self._syncing_ui:
            return
        text = self._translated_edit.toPlainText()
        if self._container.current_project is not None:
            self._container.current_project.source.translated_text = text
            self.project_modified.emit()
        self._update_counters()

    def _on_final_script_changed(self) -> None:
        if self._syncing_ui:
            return
        mode = self._script_view_combo.currentData()
        text = self._final_edit.toPlainText()
        if mode == "rewritten":
            self._rewritten_cache_text = text
            if self._container.current_project is not None:
                self._container.current_project.source.rewritten_text = text
        else:
            self._polished_cache_text = text
            if self._container.current_project is not None:
                self._container.current_project.source.polished_text = text
        if self._container.current_project is not None:
            self.project_modified.emit()

    def _on_script_mode_switched(self) -> None:
        self._syncing_ui = True
        try:
            self._show_active_script_mode()
        finally:
            self._syncing_ui = False

    def _show_active_script_mode(self) -> None:
        mode = self._script_view_combo.currentData()
        target = self._rewritten_cache_text if mode == "rewritten" else self._polished_cache_text
        self._final_edit.setPlainText(target)

    def _insert_pause_tag(self, duration: str) -> None:
        self._final_edit.insertPlainText(f" [pause:{duration}] ")
        self._final_edit.setFocus()

    def _update_counters(self) -> None:
        cn_len = len(self._cn_edit.toPlainText().strip())
        vi_words = len(self._translated_edit.toPlainText().split())
        self._cn_count_label.setText(f"{cn_len:,} ký tự")
        self._trans_count_label.setText(f"{vi_words:,} từ")

    def _on_subtab_changed(self, index: int) -> None:
        if index == 1:
            self.refresh_diff_view()
        elif index == 3:
            self._populate_segments_table()

    # ------------------------------------------------------------------
    # Import & Clean
    # ------------------------------------------------------------------

    def prompt_import_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file chương truyện tiếng Trung",
            str(self._container.base_dir),
            "Story Files (*.txt *.docx *.epub *.md);;All Files (*.*)",
        )
        if not selected:
            return
        self.import_story_file(Path(selected))

    def import_story_file(self, path: Path) -> None:
        try:
            content = load_story_file(path, clean=True)
        except Exception as exc:
            QMessageBox.critical(self, "Không đọc được file truyện", str(exc))
            return
        self._cn_edit.setPlainText(content)
        self.status_message.emit(f"Đã nhập {len(content):,} ký tự từ {path.name}")

    def clean_source_text(self) -> None:
        before = self._cn_edit.toPlainText()
        cleaned = clean_chinese_source(before)
        self._cn_edit.setPlainText(cleaned)
        removed = max(0, len(before) - len(cleaned))
        self.status_message.emit(f"Đã dọn rác nguồn tiếng Trung (lọc {removed} ký tự thừa).")

    # ------------------------------------------------------------------
    # Glossary management
    # ------------------------------------------------------------------

    def _read_glossary_from_table(self) -> list[GlossaryEntry]:
        entries: list[GlossaryEntry] = []
        for row in range(self._glossary_table.rowCount()):
            src_item = self._glossary_table.item(row, 0)
            tgt_item = self._glossary_table.item(row, 1)
            cat_widget = self._glossary_table.cellWidget(row, 2)
            note_item = self._glossary_table.item(row, 3)

            src = src_item.text().strip() if src_item else ""
            tgt = tgt_item.text().strip() if tgt_item else ""
            if not src or not tgt:
                continue
            category = (
                cat_widget.currentText() if isinstance(cat_widget, QComboBox) else "term"
            )
            notes = note_item.text().strip() if note_item else ""
            entries.append(
                GlossaryEntry(source=src, target=tgt, category=category, notes=notes)  # type: ignore[arg-type]
            )
        return merge_glossary_entries([], entries)

    def _populate_glossary_table(self) -> None:
        self._glossary_table.setRowCount(0)
        for entry in self._glossary_entries:
            self._append_glossary_row(entry)

    def _append_glossary_row(self, entry: GlossaryEntry | None = None) -> None:
        row = self._glossary_table.rowCount()
        self._glossary_table.insertRow(row)
        self._glossary_table.setItem(row, 0, QTableWidgetItem(entry.source if entry else ""))
        self._glossary_table.setItem(row, 1, QTableWidgetItem(entry.target if entry else ""))

        combo = QComboBox()
        for cat in GLOSSARY_CATEGORIES:
            combo.addItem(cat)
        if entry:
            combo.setCurrentText(entry.category)
        self._glossary_table.setCellWidget(row, 2, combo)
        self._glossary_table.setItem(row, 3, QTableWidgetItem(entry.notes if entry else ""))

    def _add_glossary_row(self) -> None:
        self._append_glossary_row(None)
        self._glossary_table.setCurrentCell(self._glossary_table.rowCount() - 1, 0)

    def _remove_selected_glossary_rows(self) -> None:
        selected_rows = sorted(
            {idx.row() for idx in self._glossary_table.selectedIndexes()}, reverse=True
        )
        for row in selected_rows:
            self._glossary_table.removeRow(row)

    def save_glossary(self) -> None:
        self._glossary_entries = self._read_glossary_from_table()
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is not None and project_dir is not None:
            path = project_dir / project.ai_config.glossary_path
            self._glossary_store.save(path, self._glossary_entries)
            self.status_message.emit(f"Đã lưu {len(self._glossary_entries)} mục Glossary vào {path.name}")
        else:
            self.status_message.emit(
                f"Đã cập nhật {len(self._glossary_entries)} mục Glossary (hãy tạo/mở dự án để lưu ra đĩa)."
            )

    def apply_suggested_glossary(self) -> None:
        current = self._read_glossary_from_table()
        self._glossary_entries = merge_glossary_entries(current, self._pending_suggestions)
        self._pending_suggestions = []
        self._suggestion_frame.setVisible(False)
        self._populate_glossary_table()
        self.save_glossary()

    def _dismiss_suggestions(self) -> None:
        self._pending_suggestions = []
        self._suggestion_frame.setVisible(False)

    # ------------------------------------------------------------------
    # Diff & Segments views
    # ------------------------------------------------------------------

    def refresh_diff_view(self) -> None:
        self._diff_cn_view.setPlainText(self._cn_edit.toPlainText())
        left = self._translated_edit.toPlainText()
        target_mode = self._diff_target_combo.currentData()
        right = (
            self._rewritten_cache_text
            if target_mode == "rewritten"
            else self._polished_cache_text
        )
        summary = compute_diff_summary(left, right)
        self._diff_left_view.setHtml(summary.left_html)
        self._diff_right_view.setHtml(summary.right_html)
        self._diff_stats_label.setText(
            f"Khác biệt: {summary.change_ratio_percent:.1f}% · "
            f"Dịch thô: {summary.left_words:,} từ → Mới: {summary.right_words:,} từ"
        )

    def rebuild_segments_from_polished(self) -> None:
        source_text = self._polished_cache_text or self._rewritten_cache_text or self._translated_edit.toPlainText()
        self._segments = parse_script_to_segments(source_text)
        if self._container.current_project is not None:
            self._container.current_project.segments = list(self._segments)
            self.project_modified.emit()
        self._populate_segments_table()
        self.status_message.emit(f"Đã tách kịch bản thành {len(self._segments)} đoạn thoại có nhịp.")

    def _populate_segments_table(self) -> None:
        self._segments_table.blockSignals(True)
        try:
            self._segments_table.setRowCount(0)
            total_words = 0
            total_pause_ms = 0
            for idx, seg in enumerate(self._segments):
                self._segments_table.insertRow(idx)
                words = len(seg.text.split())
                total_words += words
                total_pause_ms += seg.pause_before_ms + seg.pause_after_ms

                idx_item = QTableWidgetItem(str(idx + 1))
                idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                word_item = QTableWidgetItem(str(words))
                word_item.setFlags(word_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                self._segments_table.setItem(idx, 0, idx_item)
                self._segments_table.setItem(idx, 1, QTableWidgetItem(seg.text))
                self._segments_table.setItem(idx, 2, QTableWidgetItem(str(seg.pause_before_ms)))
                self._segments_table.setItem(idx, 3, QTableWidgetItem(str(seg.pause_after_ms)))
                self._segments_table.setItem(idx, 4, word_item)

            # Rough Vietnamese narration estimate (~150 words/minute + pauses).
            est_sec = int((total_words / 2.5) + (total_pause_ms / 1000.0))
            mins, secs = divmod(est_sec, 60)
            self._segments_summary_label.setText(
                f"Tổng: {len(self._segments)} đoạn · {total_words:,} từ · "
                f"Ước lượng đọc: ~{mins:02d}:{secs:02d}"
            )
        finally:
            self._segments_table.blockSignals(False)

    def _on_segment_cell_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        col = item.column()
        if not (0 <= row < len(self._segments)):
            return
        seg = self._segments[row]
        if col == 1:
            seg.text = item.text().strip()
        elif col in {2, 3}:
            try:
                val = max(0, min(10000, int(item.text().strip())))
            except ValueError:
                self._populate_segments_table()
                return
            if col == 2:
                seg.pause_before_ms = val
            else:
                seg.pause_after_ms = val

        if self._container.current_project is not None:
            self._container.current_project.segments = list(self._segments)
            self.project_modified.emit()

    # ------------------------------------------------------------------
    # Async Gemini pipeline execution
    # ------------------------------------------------------------------

    def _build_pipeline(self) -> ScriptPipeline:
        if self._generator_factory is not None:
            generator = self._generator_factory()
        else:
            keys = self._container.secret_store.get_gemini_keys()
            generator = GeminiClient(GeminiKeyPool(keys))
        return ScriptPipeline(generator=generator, cache=self._container.cache_manager)

    def _set_running(self, running: bool, status_text: str = "") -> None:
        self._running = running
        for btn in (
            self._import_btn,
            self._clean_cn_btn,
            self._load_models_btn,
            self._check_api_btn,
            self._translate_btn,
            self._rewrite_btn,
            self._polish_btn,
            self._run_all_btn,
        ):
            btn.setEnabled(not running)
        self._cancel_btn.setEnabled(running)
        if status_text:
            self._progress_label.setText(status_text)
        if not running:
            self._progress_bar.setValue(100 if status_text.startswith("Hoàn thành") else 0)

    def _start_background_task(
        self,
        task_name: str,
        fn: Callable[[Callable[[PipelineProgress], None], Callable[[], bool]], Any],
        initial_label: str,
    ) -> None:
        if self._running:
            return
        self._cancel_event = threading.Event()
        self._set_running(True, initial_label)
        self._progress_bar.setValue(5)

        runnable = _PipelineRunnable(task_name, fn, self._cancel_event)
        runnable.signals.progress.connect(self._on_worker_progress)
        runnable.signals.finished.connect(self._on_worker_finished)
        runnable.signals.failed.connect(self._on_worker_failed)
        runnable.signals.cancelled.connect(self._on_worker_cancelled)
        self._active_worker = runnable
        QThreadPool.globalInstance().start(runnable)

    def cancel_running_task(self) -> None:
        if self._running:
            self._cancel_event.set()
            self._progress_label.setText("Đang hủy tác vụ AI...")

    def refresh_gemini_models(self) -> None:
        """Asynchronously fetch live text generateContent models enabled for the saved Gemini key."""
        keys = self._container.secret_store.get_gemini_keys()
        if not keys:
            QMessageBox.warning(
                self,
                "Thiếu Gemini API Key",
                "Hãy nhập Gemini API Key trong Cài đặt → Gemini AI Keys trước khi tải danh sách model.",
            )
            return

        def _work(
            _progress_cb: Callable[[PipelineProgress], None],
            _cancel_check: Callable[[], bool],
        ) -> list[str]:
            return self._model_lister(keys[0])

        self._start_background_task(
            "list_models", _work, "Đang tải danh sách model Gemini từ API..."
        )

    def check_gemini_connection(self, *, show_dialog: bool = True) -> None:
        """Asynchronously probe all saved Gemini API keys without billing tokens."""
        keys = self._container.secret_store.get_gemini_keys()
        self._show_api_check_dialog = show_dialog

        def _work(
            _progress_cb: Callable[[PipelineProgress], None],
            _cancel_check: Callable[[], bool],
        ) -> list[ApiCheckResult]:
            return self._api_checker(keys)

        self._start_background_task(
            "check_api", _work, "Đang kiểm tra kết nối Gemini API Key..."
        )

    def run_translate(self) -> None:
        cn_text = self._cn_edit.toPlainText().strip()
        if not cn_text:
            QMessageBox.warning(self, "Thiếu truyện gốc", "Vui lòng dán hoặc nhập file truyện Trung trước.")
            return
        config = self._current_ai_config()
        glossary = self._read_glossary_from_table()

        def _work(progress_cb: Callable[[PipelineProgress], None], cancel_check: Callable[[], bool]) -> Any:
            pipeline = self._build_pipeline()
            stats = PipelineStats()
            translated, suggestions = pipeline.translate(
                cn_text,
                config,
                glossary,
                extract_glossary=True,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                stats=stats,
            )
            return translated, suggestions, stats

        self._start_background_task("translate", _work, "Đang dịch truyện Trung → Việt...")

    def run_rewrite(self) -> None:
        trans_text = self._translated_edit.toPlainText().strip()
        if not trans_text:
            QMessageBox.warning(self, "Thiếu bản dịch", "Cần có bản dịch tiếng Việt trước khi viết lại tránh bản quyền.")
            return
        config = self._current_ai_config()
        glossary = self._read_glossary_from_table()

        def _work(progress_cb: Callable[[PipelineProgress], None], cancel_check: Callable[[], bool]) -> Any:
            pipeline = self._build_pipeline()
            stats = PipelineStats()
            rewritten = pipeline.rewrite(
                trans_text,
                config,
                glossary,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                stats=stats,
            )
            return rewritten, stats

        self._start_background_task("rewrite", _work, "Đang viết lại kịch bản tránh bản quyền...")

    def run_polish(self) -> None:
        script_in = (self._rewritten_cache_text or self._translated_edit.toPlainText()).strip()
        if not script_in:
            QMessageBox.warning(self, "Thiếu kịch bản", "Cần có bản dịch hoặc bản viết lại trước khi trau chuốt.")
            return
        config = self._current_ai_config()

        def _work(progress_cb: Callable[[PipelineProgress], None], cancel_check: Callable[[], bool]) -> Any:
            pipeline = self._build_pipeline()
            stats = PipelineStats()
            polished, segments = pipeline.polish_and_segment(
                script_in,
                config,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                stats=stats,
            )
            return polished, segments, stats

        self._start_background_task("polish", _work, "Đang trau chuốt văn nói & gắn nhịp...")

    def run_full_pipeline(self) -> None:
        cn_text = self._cn_edit.toPlainText().strip()
        if not cn_text:
            QMessageBox.warning(self, "Thiếu truyện gốc", "Vui lòng dán hoặc nhập file truyện Trung trước.")
            return
        config = self._current_ai_config()
        glossary = self._read_glossary_from_table()

        def _work(progress_cb: Callable[[PipelineProgress], None], cancel_check: Callable[[], bool]) -> Any:
            pipeline = self._build_pipeline()
            return pipeline.run_full_pipeline(
                cn_text,
                config,
                glossary,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )

        self._start_background_task("full", _work, "Đang chạy trọn gói Dịch → Viết lại → Trau chuốt...")

    def _on_worker_progress(self, prog: PipelineProgress) -> None:
        pct = int((prog.current / max(1, prog.total)) * 100)
        self._progress_bar.setValue(max(5, min(95, pct)))
        self._progress_label.setText(prog.message)

    def _on_worker_finished(self, task_name: str, payload: Any) -> None:
        self._active_worker = None
        if task_name == "list_models":
            models: list[str] = payload
            if models:
                prev = self._model_combo.currentText().strip()
                self._syncing_ui = True
                try:
                    self._model_combo.clear()
                    for m in models:
                        self._model_combo.addItem(m)
                    if prev in models and not prev.startswith("gemini-2."):
                        self._model_combo.setCurrentText(prev)
                    else:
                        self._model_combo.setCurrentIndex(0)
                finally:
                    self._syncing_ui = False
                self._sync_config_to_project()
                msg = f"Hoàn thành: Đã tải {len(models)} model Gemini (đang chọn: {self._model_combo.currentText()})"
            else:
                msg = "Không tìm thấy model generateContent nào trên API key này."
            self._set_running(False, msg)
            self.status_message.emit(msg)
            return

        if task_name == "check_api":
            results: list[ApiCheckResult] = payload
            all_ok, summary_text = format_check_results(results)
            ok_cnt = sum(1 for r in results if r.ok)
            status_line = (
                f"Hoàn thành: {ok_cnt}/{len(results)} Gemini Key kết nối tốt"
                if all_ok
                else f"Kiểm tra API Key: {ok_cnt}/{len(results)} hợp lệ"
            )
            self._set_running(False, status_line)
            self.status_message.emit(status_line)
            if getattr(self, "_show_api_check_dialog", True):
                if all_ok:
                    QMessageBox.information(self, "Kiểm tra kết nối Gemini API Key", summary_text)
                else:
                    QMessageBox.warning(self, "Kết quả kiểm tra Gemini API Key", summary_text)
            return

        self._syncing_ui = True
        try:
            stats = PipelineStats()
            if task_name == "translate":
                translated, suggestions, stats = payload
                self._translated_edit.setPlainText(translated)
                self._show_glossary_suggestions(suggestions)
                if self._container.current_project is not None:
                    self._container.current_project.source.translated_text = translated

            elif task_name == "rewrite":
                rewritten, stats = payload
                self._rewritten_cache_text = rewritten
                idx = self._script_view_combo.findData("rewritten")
                if idx >= 0:
                    self._script_view_combo.setCurrentIndex(idx)
                self._final_edit.setPlainText(rewritten)
                if self._container.current_project is not None:
                    self._container.current_project.source.rewritten_text = rewritten

            elif task_name == "polish":
                polished, segments, stats = payload
                self._polished_cache_text = polished
                self._segments = list(segments)
                idx = self._script_view_combo.findData("polished")
                if idx >= 0:
                    self._script_view_combo.setCurrentIndex(idx)
                self._final_edit.setPlainText(polished)
                if self._container.current_project is not None:
                    self._container.current_project.source.polished_text = polished
                    self._container.current_project.segments = list(segments)

            elif task_name == "full":
                res: FullPipelineResult = payload
                stats = res.stats
                self._translated_edit.setPlainText(res.translated_text)
                self._rewritten_cache_text = res.rewritten_text
                self._polished_cache_text = res.polished_text
                self._segments = list(res.segments)
                self._show_glossary_suggestions(res.suggested_glossary)
                idx = self._script_view_combo.findData("polished")
                if idx >= 0:
                    self._script_view_combo.setCurrentIndex(idx)
                self._final_edit.setPlainText(res.polished_text)
                if self._container.current_project is not None:
                    src = self._container.current_project.source
                    src.translated_text = res.translated_text
                    src.rewritten_text = res.rewritten_text
                    src.polished_text = res.polished_text
                    self._container.current_project.segments = list(res.segments)

            self._populate_segments_table()
            self._update_counters()
            self.refresh_diff_view()
        finally:
            self._syncing_ui = False

        summary = (
            f"Hoàn thành ({stats.api_calls} API calls, {stats.cache_hits} cache hits, "
            f"{stats.input_tokens + stats.output_tokens:,} tokens)"
        )
        self._set_running(False, summary)
        self.project_modified.emit()
        self.status_message.emit(summary)

    def _show_glossary_suggestions(self, suggestions: list[GlossaryEntry]) -> None:
        self._pending_suggestions = list(suggestions)
        if suggestions:
            preview = ", ".join(f"{e.source}→{e.target}" for e in suggestions[:5])
            extra = f" (+{len(suggestions) - 5})" if len(suggestions) > 5 else ""
            self._suggestion_label.setText(
                f"Gemini đề xuất {len(suggestions)} mục Glossary mới: {preview}{extra}"
            )
            self._suggestion_frame.setVisible(True)
        else:
            self._suggestion_frame.setVisible(False)

    def _on_worker_failed(self, error_message: str) -> None:
        self._active_worker = None
        self._set_running(False, "Lỗi xử lý AI")
        QMessageBox.critical(self, "Lỗi Gemini AI Pipeline", error_message)

    def _on_worker_cancelled(self) -> None:
        self._active_worker = None
        self._set_running(False, "Đã hủy tác vụ AI")
        self.status_message.emit("Đã hủy tác vụ Gemini AI.")


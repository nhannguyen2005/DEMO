"""Vietnamese SRT/ASS subtitle synchronization, styling, and cue editor panel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.subtitles.aligner import SubtitleAligner
from src.subtitles.formatter import VIETNAMESE_FONT_FALLBACKS, export_project_subtitles
from src.subtitles.models import SubtitleExportResult


class _SubWorkerSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _SubRunnable(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._fn = fn
        self.signals = _SubWorkerSignals()

    def run(self) -> None:
        try:
            res = self._fn()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(res)


class SubtitlePanel(QWidget):
    """Synchronizes TTS audio timings into UTF-8 Vietnamese SRT/ASS subtitles with style controls."""

    project_modified = Signal()
    status_message = Signal(str)

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._container = container
        self._syncing_ui = False
        self._running = False
        self._active_worker: _SubRunnable | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        root.addWidget(self._build_style_panel())
        root.addWidget(self._build_cues_table_panel(), 1)
        self.load_from_project()

    def _build_style_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        # Row 1: Enable toggle, source, font, size, Y position, max chars
        r1 = QHBoxLayout()
        r1.setSpacing(8)

        self._enabled_chk = QCheckBox("Bật phụ đề")
        self._enabled_chk.setChecked(True)
        self._enabled_chk.toggled.connect(self._on_style_changed)
        r1.addWidget(self._enabled_chk)

        r1.addWidget(QLabel("Nguồn căn:"))
        self._source_combo = QComboBox()
        self._source_combo.addItem("Tự động TTS Timings (0 GB VRAM)", "auto_timing")
        self._source_combo.addItem("faster-whisper AI (GPU)", "faster_whisper")
        self._source_combo.addItem("Thủ công (giữ bảng hiện tại)", "manual")
        self._source_combo.currentIndexChanged.connect(self._on_style_changed)
        r1.addWidget(self._source_combo)

        r1.addWidget(QLabel("Font Việt:"))
        self._font_combo = QComboBox()
        self._font_combo.setEditable(True)
        for font in VIETNAMESE_FONT_FALLBACKS:
            self._font_combo.addItem(font)
        self._font_combo.setMinimumWidth(145)
        self._font_combo.currentTextChanged.connect(self._on_style_changed)
        r1.addWidget(self._font_combo)

        r1.addWidget(QLabel("Cỡ chữ (%H):"))
        self._size_spin = QDoubleSpinBox()
        self._size_spin.setRange(2.0, 12.0)
        self._size_spin.setSingleStep(0.2)
        self._size_spin.setValue(4.8)
        self._size_spin.setSuffix("%")
        self._size_spin.valueChanged.connect(self._on_style_changed)
        r1.addWidget(self._size_spin)

        r1.addWidget(QLabel("Vị trí Y:"))
        self._pos_y_spin = QDoubleSpinBox()
        self._pos_y_spin.setRange(10.0, 98.0)
        self._pos_y_spin.setSingleStep(1.0)
        self._pos_y_spin.setValue(86.0)
        self._pos_y_spin.setSuffix("%")
        self._pos_y_spin.valueChanged.connect(self._on_style_changed)
        r1.addWidget(self._pos_y_spin)

        r1.addWidget(QLabel("Ký tự/dòng:"))
        self._max_chars_spin = QSpinBox()
        self._max_chars_spin.setRange(14, 80)
        self._max_chars_spin.setValue(42)
        self._max_chars_spin.valueChanged.connect(self._on_style_changed)
        r1.addWidget(self._max_chars_spin)
        r1.addStretch()
        outer.addLayout(r1)

        # Row 2: Colors, box opacity, karaoke highlight, action buttons
        r2 = QHBoxLayout()
        r2.setSpacing(8)

        r2.addWidget(QLabel("Màu chữ:"))
        self._primary_color_edit = QLineEdit("#FFFFFF")
        self._primary_color_edit.setFixedWidth(78)
        self._primary_color_edit.editingFinished.connect(self._on_style_changed)
        r2.addWidget(self._primary_color_edit)

        r2.addWidget(QLabel("Viền:"))
        self._outline_color_edit = QLineEdit("#000000")
        self._outline_color_edit.setFixedWidth(78)
        self._outline_color_edit.editingFinished.connect(self._on_style_changed)
        r2.addWidget(self._outline_color_edit)

        self._outline_width_spin = QSpinBox()
        self._outline_width_spin.setRange(0, 10)
        self._outline_width_spin.setValue(3)
        self._outline_width_spin.setSuffix("px")
        self._outline_width_spin.valueChanged.connect(self._on_style_changed)
        r2.addWidget(self._outline_width_spin)

        r2.addWidget(QLabel("Nền hộp:"))
        self._box_opacity_spin = QSpinBox()
        self._box_opacity_spin.setRange(0, 100)
        self._box_opacity_spin.setValue(45)
        self._box_opacity_spin.setSuffix("%")
        self._box_opacity_spin.valueChanged.connect(self._on_style_changed)
        r2.addWidget(self._box_opacity_spin)

        self._karaoke_chk = QCheckBox("Highlight từ (Karaoke)")
        self._karaoke_chk.toggled.connect(self._on_style_changed)
        r2.addWidget(self._karaoke_chk)

        self._highlight_color_edit = QLineEdit("#FACC15")
        self._highlight_color_edit.setFixedWidth(78)
        self._highlight_color_edit.editingFinished.connect(self._on_style_changed)
        r2.addWidget(self._highlight_color_edit)

        r2.addStretch()

        self._generate_btn = QPushButton("Tạo & Đồng bộ Phụ đề (SRT/ASS)")
        self._generate_btn.setProperty("primary", True)
        self._generate_btn.clicked.connect(self.generate_and_export_subtitles)
        r2.addWidget(self._generate_btn)

        self._export_only_btn = QPushButton("Xuất lại SRT/ASS")
        self._export_only_btn.clicked.connect(self.export_current_cues)
        r2.addWidget(self._export_only_btn)
        outer.addLayout(r2)

        return card

    def _build_cues_table_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("workspaceCard")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        title = QLabel("Bảng dòng phụ đề đồng bộ (có thể bấm sửa chữ hoặc mốc thời gian)")
        title.setObjectName("sectionTitle")
        self._summary_label = QLabel("0 dòng phụ đề")
        self._summary_label.setProperty("pill", "info")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._summary_label)
        layout.addLayout(hdr)

        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(
            ["#", "Bắt đầu (ms)", "Kết thúc (ms)", "Nội dung phụ đề (UTF-8 Tiếng Việt)"]
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._table.itemChanged.connect(self._on_cue_item_changed)
        layout.addWidget(self._table, 1)
        return panel

    def load_from_project(self) -> None:
        self._syncing_ui = True
        try:
            project = self._container.current_project
            if project is None:
                self._table.setRowCount(0)
                self._summary_label.setText("Chưa mở dự án")
                return

            cfg = project.subtitle_config
            self._enabled_chk.setChecked(cfg.enabled)
            src_idx = self._source_combo.findData(cfg.source)
            if src_idx >= 0:
                self._source_combo.setCurrentIndex(src_idx)
            self._font_combo.setCurrentText(cfg.font_family)
            self._size_spin.setValue(round(cfg.font_size_ratio * 100.0, 2))
            self._pos_y_spin.setValue(round(cfg.position_y_ratio * 100.0, 1))
            self._max_chars_spin.setValue(cfg.max_chars_per_line)
            self._primary_color_edit.setText(cfg.primary_color)
            self._outline_color_edit.setText(cfg.outline_color)
            self._outline_width_spin.setValue(cfg.outline_width)
            self._box_opacity_spin.setValue(int(round(cfg.bg_box_opacity * 100.0)))
            self._karaoke_chk.setChecked(cfg.highlight_active_word)
            self._highlight_color_edit.setText(cfg.highlight_color)
            self._populate_cues_table()
        finally:
            self._syncing_ui = False

    def _on_style_changed(self) -> None:
        if self._syncing_ui or self._container.current_project is None:
            return
        cfg = self._container.current_project.subtitle_config
        cfg.enabled = self._enabled_chk.isChecked()
        cfg.source = self._source_combo.currentData() or "auto_timing"
        font_text = self._font_combo.currentText().strip()
        if font_text:
            cfg.font_family = font_text
        cfg.font_size_ratio = round(self._size_spin.value() / 100.0, 4)
        cfg.position_y_ratio = round(self._pos_y_spin.value() / 100.0, 4)
        cfg.max_chars_per_line = self._max_chars_spin.value()
        cfg.outline_width = self._outline_width_spin.value()
        cfg.bg_box_opacity = round(self._box_opacity_spin.value() / 100.0, 2)
        cfg.highlight_active_word = self._karaoke_chk.isChecked()

        for edit, attr in (
            (self._primary_color_edit, "primary_color"),
            (self._outline_color_edit, "outline_color"),
            (self._highlight_color_edit, "highlight_color"),
        ):
            try:
                setattr(cfg, attr, edit.text().strip())
            except Exception:
                edit.setText(getattr(cfg, attr))

        self.project_modified.emit()

    def _populate_cues_table(self) -> None:
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(0)
            project = self._container.current_project
            if project is None:
                return
            cues = project.subtitle_config.cues
            for row, cue in enumerate(cues):
                self._table.insertRow(row)
                idx_item = QTableWidgetItem(str(cue.index))
                idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(row, 0, idx_item)
                self._table.setItem(row, 1, QTableWidgetItem(str(cue.start_ms)))
                self._table.setItem(row, 2, QTableWidgetItem(str(cue.end_ms)))
                self._table.setItem(row, 3, QTableWidgetItem(cue.text))
            self._summary_label.setText(f"{len(cues)} dòng phụ đề")
        finally:
            self._table.blockSignals(False)

    def _on_cue_item_changed(self, item: QTableWidgetItem) -> None:
        project = self._container.current_project
        if project is None:
            return
        row = item.row()
        col = item.column()
        cues = project.subtitle_config.cues
        if not (0 <= row < len(cues)):
            return
        cue = cues[row]
        try:
            if col == 1:
                cue.start_ms = max(0, int(item.text().strip()))
            elif col == 2:
                cue.end_ms = max(cue.start_ms, int(item.text().strip()))
            elif col == 3:
                cleaned = item.text().strip()
                if cleaned:
                    cue.text = cleaned
        except Exception:
            self._populate_cues_table()
            return
        self.project_modified.emit()

    def generate_and_export_subtitles(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is None or project_dir is None:
            QMessageBox.warning(self, "Chưa mở dự án", "Vui lòng tạo hoặc mở dự án trước.")
            return
        if self._running:
            return

        self._running = True
        self._generate_btn.setEnabled(False)
        self._summary_label.setText("Đang căn chỉnh phụ đề...")

        aligner = SubtitleAligner(
            worker_manager=self._container.worker_manager,
            gpu_lock=self._container.gpu_lock,
        )

        def _work() -> SubtitleExportResult:
            cues, source_used = aligner.generate_cues(project, project_dir)
            return export_project_subtitles(
                project,
                project_dir,
                cues,
                source_used=source_used,
            )

        runnable = _SubRunnable(_work)
        runnable.signals.finished.connect(self._on_export_done)
        runnable.signals.failed.connect(self._on_export_failed)
        self._active_worker = runnable
        QThreadPool.globalInstance().start(runnable)

    def export_current_cues(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is None or project_dir is None:
            return
        if not project.subtitle_config.cues:
            QMessageBox.information(
                self, "Chưa có phụ đề", "Hãy bấm 'Tạo & Đồng bộ Phụ đề (SRT/ASS)' trước."
            )
            return
        res = export_project_subtitles(
            project,
            project_dir,
            project.subtitle_config.cues,
            source_used="manual_export",
        )
        self._on_export_done(res)

    def _on_export_done(self, res: SubtitleExportResult) -> None:
        self._active_worker = None
        self._running = False
        self._generate_btn.setEnabled(True)
        self._populate_cues_table()
        font_note = f" (fallback → {res.font_resolved})" if res.font_fallback_used else ""
        msg = (
            f"Đã xuất {res.cue_count} dòng phụ đề ({res.source_used} · font {res.font_resolved}"
            f"{font_note}): {res.srt_path.name} & {res.ass_path.name}"
        )
        self._summary_label.setText(f"{res.cue_count} dòng · {res.source_used}")
        self.project_modified.emit()
        self.status_message.emit(msg)

    def _on_export_failed(self, error_msg: str) -> None:
        self._active_worker = None
        self._running = False
        self._generate_btn.setEnabled(True)
        self._summary_label.setText("Lỗi tạo phụ đề")
        QMessageBox.critical(self, "Lỗi phụ đề", error_msg)


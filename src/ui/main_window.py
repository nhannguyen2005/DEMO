"""Main desktop window hosting the 5 MMO Audio Story Studio workspaces."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.core.models import AspectRatio
from src.ui.widgets.batch_workspace import BatchWorkspace
from src.ui.widgets.editor_workspace import EditorWorkspace
from src.ui.widgets.export_workspace import ExportWorkspace
from src.ui.widgets.script_workspace import ScriptWorkspace
from src.ui.widgets.settings_dialog import SettingsDialog
from src.ui.widgets.voice_workspace import VoiceWorkspace

WORKSPACE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "1. Kịch bản AI",
        "Không gian Dịch thuật, Viết lại tránh bản quyền & Trau chuốt (Gemini AI)",
        "Nhập chương truyện tiếng Trung (.txt/.docx/.epub), dịch theo Glossary bộ truyện, "
        "viết lại tránh bản quyền 3 cấp độ kèm Diff 3 cột, và chia đoạn gắn nhịp đọc [pause].",
        "Sẵn sàng triển khai ở Pass 1",
    ),
    (
        "2. Giọng đọc & Nhịp",
        "Studio Tổng hợp TTS Đa Nguồn & Clone Giọng Cục Bộ",
        "Chỉnh nhịp nghỉ từng đoạn, tổng hợp giọng đọc qua EdgeTTS, toàn bộ Cloud AI TTS API "
        "(Gemini/Google, ElevenLabs, OpenAI, Vbee, FPT.AI, Viettel AI, Fish Audio, MiniMax) "
        "hoặc chọn trực tiếp file giọng clone trên máy (Zero-Shot .wav/.mp3 & RVC .pth/.index).",
        "Sẵn sàng triển khai ở Pass 2 – Pass 3",
    ),
    (
        "3. Edit Video",
        "Trình Biên Tập Video Kéo Thả, Logo/Watermark & Preview Trực Quan",
        "Kéo thả video/ảnh nền, logo PNG, watermark, chữ tiêu đề, nhạc nền BGM (auto-ducking) "
        "và phụ đề SRT/ASS trực tiếp trên Canvas 16:9 / 9:16 + Timeline 5 track, hỗ trợ Undo/Redo "
        "và bản Quick Preview 15s chuẩn FFmpeg NVENC trước khi xuất.",
        "Sẵn sàng triển khai ở Pass 4 – Pass 6",
    ),
    (
        "4. Xuất Video",
        "Bộ Máy Render FFmpeg NVENC (YouTube 16:9 & TikTok/Shorts 9:16)",
        "Xuất bản video hoàn chỉnh tăng tốc phần cứng h264_nvenc trên RTX 4050 (tự dự phòng libx264), "
        "đính phụ đề .ass chuẩn dấu tiếng Việt, thanh tiến độ thời gian thực và hủy tiến trình sạch.",
        "Sẵn sàng triển khai ở Pass 5 – Pass 6",
    ),
    (
        "5. Batch Queue",
        "Hàng Đợi Xử Lý Hàng Loạt Nhiều Chương (MMO Automation)",
        "Nạp cả thư mục 10–100 chương truyện Trung, áp dụng Project Template dùng chung, "
        "lưu checkpoint từng chặng vào SQLite (lỗi ở đâu chạy lại đúng chặng đó không tốn lại API) "
        "và khóa tuần tự GPU 6 GB VRAM.",
        "Sẵn sàng triển khai ở Pass 7",
    ),
)


class MainWindow(QMainWindow):
    """Primary PySide6 application window with 5-workspace navigation rail."""

    _gpu_owner_changed = Signal(object)

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._container = container
        self.setWindowTitle("Audio Story Studio — MMO Truyện Audio Trung → Việt")
        self.setMinimumSize(1180, 740)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_nav_rail())

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        right_layout.addWidget(self._build_top_bar())

        self._stack = QStackedWidget()
        self._workspace_cards: list[QWidget] = []
        self.script_workspace = ScriptWorkspace(container, parent=self)
        self.script_workspace.status_message.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )
        self._workspace_cards.append(self.script_workspace)
        self._stack.addWidget(self.script_workspace)

        self.voice_workspace = VoiceWorkspace(container, parent=self)
        self.voice_workspace.status_message.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )
        self._workspace_cards.append(self.voice_workspace)
        self._stack.addWidget(self.voice_workspace)

        self.editor_workspace = EditorWorkspace(container, parent=self)
        self.editor_workspace.status_message.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )
        self._workspace_cards.append(self.editor_workspace)
        self._stack.addWidget(self.editor_workspace)

        self.export_workspace = ExportWorkspace(container, parent=self)
        self.export_workspace.status_message.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )
        self._workspace_cards.append(self.export_workspace)
        self._stack.addWidget(self.export_workspace)

        self.batch_workspace = BatchWorkspace(container, parent=self)
        self.batch_workspace.status_message.connect(
            lambda msg: self.statusBar().showMessage(msg, 4000)
        )
        self.batch_workspace.open_project_requested.connect(self.open_project_path)
        self._workspace_cards.append(self.batch_workspace)
        self._stack.addWidget(self.batch_workspace)
        right_layout.addWidget(self._stack, 1)

        outer.addWidget(right_panel, 1)

        self._build_status_bar()
        self._gpu_owner_changed.connect(self._on_gpu_owner_changed)
        self._container.gpu_lock.add_listener(self._emit_gpu_owner_changed)
        self.switch_workspace(0)
        self.refresh_project_header()
        self.refresh_status_bar()

    def _build_nav_rail(self) -> QWidget:
        rail = QWidget()
        rail.setObjectName("navRail")
        rail.setFixedWidth(208)

        layout = QVBoxLayout(rail)
        layout.setContentsMargins(12, 14, 12, 14)
        layout.setSpacing(6)

        title = QLabel("Audio Story Studio")
        title.setObjectName("brandTitle")
        subtitle = QLabel("MMO Trung → Việt · PySide6")
        subtitle.setObjectName("brandSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: list[QPushButton] = []

        for index, (label, _, _, _) in enumerate(WORKSPACE_SPECS):
            btn = QPushButton(label)
            btn.setProperty("nav", True)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, idx=index: self.switch_workspace(idx))
            self._nav_group.addButton(btn, index)
            self._nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch()

        self._settings_btn = QPushButton("Cài đặt & API Keys")
        self._settings_btn.clicked.connect(self.open_settings_dialog)
        layout.addWidget(self._settings_btn)
        return rail

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topBar")
        bar.setFixedHeight(60)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 8, 18, 8)
        layout.setSpacing(10)

        info_col = QVBoxLayout()
        info_col.setSpacing(1)
        self._project_title_label = QLabel("Chưa mở dự án")
        self._project_title_label.setObjectName("projectTitleLabel")
        self._project_path_label = QLabel("Tạo dự án mới hoặc mở thư mục chứa project.json")
        self._project_path_label.setObjectName("projectPathLabel")
        info_col.addWidget(self._project_title_label)
        info_col.addWidget(self._project_path_label)
        layout.addLayout(info_col, 1)

        aspect_label = QLabel("Khung hình:")
        aspect_label.setObjectName("workspaceSubheading")
        self._aspect_combo = QComboBox()
        self._aspect_combo.addItem("16:9 (YouTube 1080p)", "16:9")
        self._aspect_combo.addItem("9:16 (TikTok / Shorts)", "9:16")
        self._aspect_combo.currentIndexChanged.connect(self._on_aspect_changed)
        layout.addWidget(aspect_label)
        layout.addWidget(self._aspect_combo)

        self._new_project_btn = QPushButton("+ Dự án mới")
        self._new_project_btn.setProperty("primary", True)
        self._new_project_btn.clicked.connect(self.prompt_create_project)
        layout.addWidget(self._new_project_btn)

        self._open_project_btn = QPushButton("Mở dự án")
        self._open_project_btn.clicked.connect(self.prompt_open_project)
        layout.addWidget(self._open_project_btn)

        self._save_project_btn = QPushButton("Lưu")
        self._save_project_btn.clicked.connect(self.save_current_project)
        layout.addWidget(self._save_project_btn)

        return bar

    def _build_status_bar(self) -> None:
        status = self.statusBar()
        self._ffmpeg_status_pill = QLabel()
        self._gpu_status_pill = QLabel()
        self._gemini_status_pill = QLabel()

        status.addPermanentWidget(self._gemini_status_pill)
        status.addPermanentWidget(self._ffmpeg_status_pill)
        status.addPermanentWidget(self._gpu_status_pill)

    @property
    def current_workspace_index(self) -> int:
        return self._stack.currentIndex()

    def switch_workspace(self, index: int) -> None:
        if 0 <= index < self._stack.count():
            self.editor_workspace.stop_live_playback()
            self._stack.setCurrentIndex(index)
            self._nav_buttons[index].setChecked(True)
            if index == 1:
                self.voice_workspace.load_from_project()
            elif index == 2:
                self.editor_workspace.load_from_project()
            elif index == 3:
                self.export_workspace.load_from_project()
            elif index == 4:
                self.batch_workspace.refresh_jobs()

    def refresh_project_header(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is None or project_dir is None:
            self._project_title_label.setText("Chưa mở dự án")
            self._project_path_label.setText("Tạo dự án mới hoặc mở thư mục chứa project.json")
            self._save_project_btn.setEnabled(False)
            self._aspect_combo.setEnabled(False)
            return

        res = project.resolution
        self._project_title_label.setText(
            f"{project.name}  ({project.aspect_ratio} · {res.width}x{res.height}@{res.fps}fps)"
        )
        self._project_path_label.setText(str(project_dir))
        self._save_project_btn.setEnabled(True)
        self._aspect_combo.setEnabled(True)

        self._aspect_combo.blockSignals(True)
        idx = self._aspect_combo.findData(project.aspect_ratio)
        if idx >= 0:
            self._aspect_combo.setCurrentIndex(idx)
        self._aspect_combo.blockSignals(False)

    def refresh_status_bar(self) -> None:
        hw = self._container.hardware
        gemini_count = len(self._container.secret_store.get_gemini_keys())

        if gemini_count > 0:
            self._gemini_status_pill.setText(f"Gemini Keys: {gemini_count}")
            self._gemini_status_pill.setProperty("pill", "ok")
        else:
            self._gemini_status_pill.setText("Gemini Keys: Chưa nhập")
            self._gemini_status_pill.setProperty("pill", "warn")

        if hw.ffmpeg_ok:
            self._ffmpeg_status_pill.setText("FFmpeg: Sẵn sàng")
            self._ffmpeg_status_pill.setProperty("pill", "ok")
            self._ffmpeg_status_pill.setToolTip(hw.ffmpeg_path or "")
        else:
            self._ffmpeg_status_pill.setText("FFmpeg: Chưa tìm thấy")
            self._ffmpeg_status_pill.setProperty("pill", "warn")
            self._ffmpeg_status_pill.setToolTip("Mở Cài đặt để chọn đường dẫn ffmpeg.exe")

        if hw.gpu_name:
            vram_gb = f"{hw.gpu_vram_mib / 1024:.1f} GB" if hw.gpu_vram_mib else "N/A"
            nvenc = "NVENC" if hw.nvenc_supported else "CPU"
            owner = self._container.gpu_lock.active_owner
            state = f"Đang chạy {owner}" if owner else "Rảnh"
            self._gpu_status_pill.setText(f"GPU: {hw.gpu_name} ({vram_gb}) · {nvenc} · {state}")
            self._gpu_status_pill.setProperty("pill", "warn" if owner else "ok")
        else:
            owner = self._container.gpu_lock.active_owner
            state = f"Đang chạy {owner}" if owner else "Chế độ CPU (libx264)"
            self._gpu_status_pill.setText(f"GPU: {state}")
            self._gpu_status_pill.setProperty("pill", "warn" if owner else "info")

        for widget in (self._gemini_status_pill, self._ffmpeg_status_pill, self._gpu_status_pill):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _on_aspect_changed(self, _index: int) -> None:
        project = self._container.current_project
        if project is None:
            return
        aspect: AspectRatio = self._aspect_combo.currentData()
        project.set_aspect_ratio(aspect)
        self.refresh_project_header()
        if self._stack.currentIndex() == 2:
            self.editor_workspace.load_from_project()
        elif self._stack.currentIndex() == 3:
            self.export_workspace.load_from_project()

    def create_project(self, name: str, aspect_ratio: AspectRatio = "16:9") -> Path:
        _, project_dir = self._container.create_project(name=name, aspect_ratio=aspect_ratio)
        self.script_workspace.load_from_project()
        self.voice_workspace.load_from_project()
        self.editor_workspace.load_from_project()
        self.export_workspace.load_from_project()
        self.refresh_project_header()
        self.statusBar().showMessage(f"Đã tạo dự án tại: {project_dir}", 4000)
        return project_dir

    def prompt_create_project(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Tạo dự án truyện mới",
            "Tên dự án / tập truyện (VD: Tiên Nghịch - Chương 01):",
        )
        if not ok or not name.strip():
            return
        aspect: AspectRatio = self._aspect_combo.currentData() or "16:9"
        self.create_project(name.strip(), aspect_ratio=aspect)

    def open_project_path(self, path_str: str) -> None:
        try:
            self._container.open_project(Path(path_str))
        except Exception as exc:
            QMessageBox.critical(self, "Không mở được dự án", str(exc))
            return
        self.script_workspace.load_from_project()
        self.voice_workspace.load_from_project()
        self.editor_workspace.load_from_project()
        self.export_workspace.load_from_project()
        self.refresh_project_header()
        self.switch_workspace(2)
        self.statusBar().showMessage(f"Đã mở dự án: {path_str}", 4000)

    def prompt_open_project(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục dự án chứa project.json",
            str(self._container.projects_root_path()),
        )
        if not selected:
            return
        self.open_project_path(selected)

    def save_current_project(self) -> None:
        try:
            saved_path = self._container.save_current_project()
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi lưu dự án", str(exc))
            return
        self.refresh_project_header()
        self.statusBar().showMessage(f"Đã lưu: {saved_path}", 3000)

    def _emit_gpu_owner_changed(self, owner: str | None) -> None:
        self._gpu_owner_changed.emit(owner)

    def _on_gpu_owner_changed(self, _owner: object) -> None:
        self.refresh_status_bar()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.editor_workspace.stop_live_playback()
        self.batch_workspace.stop_if_running()
        self._container.gpu_lock.remove_listener(self._emit_gpu_owner_changed)
        self._container.shutdown()
        super().closeEvent(event)

    def open_settings_dialog(self) -> int:
        dialog = SettingsDialog(self._container, parent=self)
        result = dialog.exec()
        if result == SettingsDialog.DialogCode.Accepted:
            self.refresh_status_bar()
            self.statusBar().showMessage("Đã lưu cài đặt & API keys an toàn.", 3000)
        return result

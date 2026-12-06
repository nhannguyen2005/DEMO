"""Settings dialog for encrypted API keys, FFmpeg paths, hardware info, and cache."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.core.config import resolve_ffmpeg_paths
from src.core.secrets import SecretKey

TTS_SECRET_FIELDS: tuple[tuple[SecretKey, str, bool], ...] = (
    (SecretKey.ELEVENLABS_API_KEY, "ElevenLabs API Key", True),
    (SecretKey.OPENAI_API_KEY, "OpenAI TTS API Key", True),
    (SecretKey.OPENAI_BASE_URL, "OpenAI Base URL (tùy chọn)", False),
    (SecretKey.GOOGLE_CLOUD_TTS_KEY, "Google Cloud TTS API Key", True),
    (SecretKey.VBEE_APP_ID, "Vbee App ID", False),
    (SecretKey.VBEE_TOKEN, "Vbee Bearer Token", True),
    (SecretKey.FPT_AI_API_KEY, "FPT.AI API Key", True),
    (SecretKey.VIETTEL_AI_TOKEN, "Viettel AI Token", True),
    (SecretKey.FISH_AUDIO_API_KEY, "Fish Audio API Key", True),
    (SecretKey.MINIMAX_API_KEY, "MiniMax API Key", True),
    (SecretKey.MINIMAX_GROUP_ID, "MiniMax Group ID", False),
)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


class SettingsDialog(QDialog):
    """Modal dialog managing OS-encrypted API keys and local tool paths."""

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._container = container
        self._tts_inputs: dict[SecretKey, QLineEdit] = {}

        self.setWindowTitle("Cài đặt hệ thống & API Keys")
        self.setMinimumSize(720, 560)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)

        tabs = QTabWidget()
        tabs.addTab(self._build_gemini_tab(), "Gemini AI Keys")
        tabs.addTab(self._build_tts_tab(), "AI TTS API Keys")
        tabs.addTab(self._build_system_tab(), "Hệ thống & FFmpeg")
        root_layout.addWidget(tabs, 1)

        footer = QHBoxLayout()
        security_note = QLabel(
            "Bảo mật: Mọi API Key lưu mã hóa trong Windows Credential Manager (keyring), "
            "không bao giờ ghi vào project.json."
        )
        security_note.setObjectName("projectPathLabel")
        security_note.setWordWrap(True)
        footer.addWidget(security_note, 1)

        cancel_btn = QPushButton("Hủy")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Lưu cài đặt")
        save_btn.setProperty("primary", True)
        save_btn.clicked.connect(self._on_save)
        footer.addWidget(cancel_btn)
        footer.addWidget(save_btn)
        root_layout.addLayout(footer)

    def _build_gemini_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title = QLabel("Danh sách Gemini API Key (Key Pool xoay vòng tự động)")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        hint = QLabel(
            "Nhập mỗi dòng 1 Gemini API Key (từ Google AI Studio). Khi chạy nhiều chương hoặc "
            "gặp giới hạn 429, tool sẽ tự động luân phiên sang key tiếp theo."
        )
        hint.setWordWrap(True)
        hint.setObjectName("workspaceSubheading")
        layout.addWidget(hint)

        self._gemini_keys_edit = QPlainTextEdit()
        self._gemini_keys_edit.setPlaceholderText("AIzaSy...\nAIzaSy... (tùy chọn thêm key phụ)")
        existing_keys = self._container.secret_store.get_gemini_keys()
        if existing_keys:
            self._gemini_keys_edit.setPlainText("\n".join(existing_keys))
        layout.addWidget(self._gemini_keys_edit, 1)

        count_row = QHBoxLayout()
        self._gemini_count_label = QLabel(f"Đang cấu hình: {len(existing_keys)} key")
        self._gemini_count_label.setProperty("pill", "ok" if existing_keys else "warn")
        count_row.addWidget(self._gemini_count_label)
        count_row.addStretch()
        layout.addLayout(count_row)

        self._gemini_keys_edit.textChanged.connect(self._update_gemini_count)
        return widget

    def _update_gemini_count(self) -> None:
        lines = [
            line.strip()
            for line in self._gemini_keys_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._gemini_count_label.setText(f"Đang cấu hình: {len(lines)} key")

    def _build_tts_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(14, 14, 14, 14)
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        for secret_key, label_text, is_secret in TTS_SECRET_FIELDS:
            row = QHBoxLayout()
            row.setSpacing(6)
            line_edit = QLineEdit()
            line_edit.setText(self._container.secret_store.get(secret_key))
            if is_secret:
                line_edit.setEchoMode(QLineEdit.EchoMode.Password)
                line_edit.setPlaceholderText("Nhập API key / token...")
            else:
                line_edit.setPlaceholderText("Để trống nếu dùng mặc định")
            row.addWidget(line_edit, 1)

            if is_secret:
                toggle_btn = QPushButton("Hiện")
                toggle_btn.setCheckable(True)
                toggle_btn.setFixedWidth(64)
                toggle_btn.toggled.connect(
                    lambda checked, le=line_edit, btn=toggle_btn: self._toggle_visibility(
                        le, btn, checked
                    )
                )
                row.addWidget(toggle_btn)

            self._tts_inputs[secret_key] = line_edit
            form.addRow(label_text + ":", row)

        scroll.setWidget(content)
        return scroll

    @staticmethod
    def _toggle_visibility(line_edit: QLineEdit, button: QPushButton, visible: bool) -> None:
        line_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        )
        button.setText("Ẩn" if visible else "Hiện")

    def _build_system_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        # FFmpeg path picker
        ff_row = QHBoxLayout()
        self._ffmpeg_edit = QLineEdit(
            self._container.config.ffmpeg_path or (self._container.hardware.ffmpeg_path or "")
        )
        self._ffmpeg_edit.setPlaceholderText(r"VD: D:\dowload\ffmpeg\bin\ffmpeg.exe")
        ff_browse = QPushButton("Chọn...")
        ff_browse.clicked.connect(lambda: self._browse_file(self._ffmpeg_edit, "Chọn ffmpeg.exe"))
        ff_auto = QPushButton("Tự tìm")
        ff_auto.clicked.connect(self._auto_detect_ffmpeg)
        ff_row.addWidget(self._ffmpeg_edit, 1)
        ff_row.addWidget(ff_browse)
        ff_row.addWidget(ff_auto)
        form.addRow("Đường dẫn FFmpeg:", ff_row)

        # FFprobe path picker
        fp_row = QHBoxLayout()
        self._ffprobe_edit = QLineEdit(
            self._container.config.ffprobe_path or (self._container.hardware.ffprobe_path or "")
        )
        self._ffprobe_edit.setPlaceholderText(r"Tự động lấy cùng thư mục ffmpeg.exe")
        fp_browse = QPushButton("Chọn...")
        fp_browse.clicked.connect(
            lambda: self._browse_file(self._ffprobe_edit, "Chọn ffprobe.exe")
        )
        fp_row.addWidget(self._ffprobe_edit, 1)
        fp_row.addWidget(fp_browse)
        form.addRow("Đường dẫn FFprobe:", fp_row)

        # Projects root folder
        proj_row = QHBoxLayout()
        self._projects_root_edit = QLineEdit(self._container.config.projects_root)
        proj_browse = QPushButton("Chọn thư mục...")
        proj_browse.clicked.connect(self._browse_projects_root)
        proj_row.addWidget(self._projects_root_edit, 1)
        proj_row.addWidget(proj_browse)
        form.addRow("Thư mục Dự án:", proj_row)

        layout.addLayout(form)

        # Hardware & Cache summary card
        hw_card = QFrame()
        hw_card.setObjectName("infoCard")
        hw_layout = QVBoxLayout(hw_card)
        hw_layout.setContentsMargins(12, 12, 12, 12)
        hw_layout.setSpacing(6)

        hw_title = QLabel("Phần cứng & Bộ nhớ đệm (Cache)")
        hw_title.setObjectName("sectionTitle")
        hw_layout.addWidget(hw_title)

        hw = self._container.hardware
        gpu_text = (
            f"{hw.gpu_name} ({hw.gpu_vram_mib} MiB VRAM) — NVENC: "
            f"{'Sẵn sàng' if hw.nvenc_supported else 'Chưa sẵn sàng'} | Khóa GPU: max_gpu_workers = 1"
            if hw.gpu_name
            else "Không phát hiện GPU NVIDIA (chạy chế độ CPU libx264)"
        )
        hw_layout.addWidget(QLabel(f"GPU: {gpu_text}"))

        cache_row = QHBoxLayout()
        stats = self._container.cache_manager.stats()
        self._cache_stats_label = QLabel(
            f"Cache AI/TTS: {stats.file_count} file ({_format_bytes(stats.total_bytes)})"
        )
        clear_cache_btn = QPushButton("Xóa Cache")
        clear_cache_btn.setProperty("danger", True)
        clear_cache_btn.clicked.connect(self._on_clear_cache)
        cache_row.addWidget(self._cache_stats_label, 1)
        cache_row.addWidget(clear_cache_btn)
        hw_layout.addLayout(cache_row)

        layout.addWidget(hw_card)
        layout.addStretch()
        return widget

    def _browse_file(self, target: QLineEdit, title: str) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self, title, target.text() or str(Path.cwd()), "Executable (*.exe);;All Files (*.*)"
        )
        if selected:
            target.setText(selected)

    def _browse_projects_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục lưu dự án",
            str(self._container.projects_root_path()),
        )
        if selected:
            self._projects_root_edit.setText(selected)

    def _auto_detect_ffmpeg(self) -> None:
        ff, fp = resolve_ffmpeg_paths("", "")
        if ff:
            self._ffmpeg_edit.setText(ff)
        if fp:
            self._ffprobe_edit.setText(fp)
        if not ff:
            QMessageBox.warning(
                self,
                "Không tìm thấy FFmpeg",
                "Không tìm thấy ffmpeg.exe trong PATH hoặc thư mục mặc định. "
                "Vui lòng bấm 'Chọn...' để trỏ trực tiếp tới ffmpeg.exe.",
            )

    def _on_clear_cache(self) -> None:
        removed = self._container.cache_manager.clear()
        stats = self._container.cache_manager.stats()
        self._cache_stats_label.setText(
            f"Cache AI/TTS: {stats.file_count} file ({_format_bytes(stats.total_bytes)}) — "
            f"Đã xóa {removed} file"
        )

    def _on_save(self) -> None:
        gemini_lines = [
            line.strip()
            for line in self._gemini_keys_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._container.secret_store.set_gemini_keys(gemini_lines)

        for secret_key, line_edit in self._tts_inputs.items():
            self._container.secret_store.set(secret_key, line_edit.text())

        self._container.config.ffmpeg_path = self._ffmpeg_edit.text().strip()
        self._container.config.ffprobe_path = self._ffprobe_edit.text().strip()
        projects_root = self._projects_root_edit.text().strip()
        if projects_root:
            self._container.config.projects_root = projects_root

        self._container.save_config()
        self._container.refresh_hardware()
        self.accept()


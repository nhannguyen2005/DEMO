"""Settings dialog for encrypted API keys, FFmpeg paths, hardware info, and cache."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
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
from src.core.api_probe import (
    ApiCheckResult,
    check_all_configured_tts,
    check_gemini_key_pool,
    check_tts_api_credentials,
    format_check_results,
)
from src.core.cache import cleanup_temp_previews, format_bytes
from src.core.config import resolve_ffmpeg_paths
from src.core.secrets import SecretKey
from src.tts.worker_client import build_worker_setup_command

TTS_SECRET_FIELDS: tuple[tuple[SecretKey, str, bool, str | None], ...] = (
    (SecretKey.ELEVENLABS_API_KEY, "ElevenLabs API Key", True, "elevenlabs"),
    (SecretKey.OPENAI_API_KEY, "OpenAI TTS API Key", True, "openai_tts"),
    (SecretKey.OPENAI_BASE_URL, "OpenAI Base URL (tùy chọn)", False, None),
    (SecretKey.GOOGLE_CLOUD_TTS_KEY, "Google Cloud TTS API Key", True, "google_cloud_tts"),
    (SecretKey.VBEE_APP_ID, "Vbee App ID", False, None),
    (SecretKey.VBEE_TOKEN, "Vbee Bearer Token", True, "vbee"),
    (SecretKey.FPT_AI_API_KEY, "FPT.AI API Key", True, "fpt_ai"),
    (SecretKey.VIETTEL_AI_TOKEN, "Viettel AI Token", True, "viettel_ai"),
    (SecretKey.FISH_AUDIO_API_KEY, "Fish Audio API Key", True, "fish_audio"),
    (SecretKey.MINIMAX_API_KEY, "MiniMax API Key", True, "minimax"),
    (SecretKey.MINIMAX_GROUP_ID, "MiniMax Group ID", False, None),
)


class _ProbeSignals(QObject):
    finished = Signal(str, object)  # (target_tab, list[ApiCheckResult])


class _ProbeRunnable(QRunnable):
    """Runs API key connection checks off the Qt GUI thread."""

    def __init__(self, target: str, fn: Callable[[], list[ApiCheckResult]]) -> None:
        super().__init__()
        self._target = target
        self._fn = fn
        self.signals = _ProbeSignals()

    def run(self) -> None:
        try:
            results = self._fn()
        except Exception as exc:
            results = [ApiCheckResult(self._target, False, "network_error", 0, str(exc))]
        self.signals.finished.emit(self._target, results)


class SettingsDialog(QDialog):
    """Modal dialog managing OS-encrypted API keys and local tool paths."""

    def __init__(
        self,
        container: AppContainer,
        *,
        gemini_checker: Callable[[list[str]], list[ApiCheckResult]] | None = None,
        tts_checker: Callable[[str, dict[SecretKey, str]], ApiCheckResult] | None = None,
        tts_all_checker: Callable[[dict[SecretKey, str]], list[ApiCheckResult]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._container = container
        self._gemini_checker = gemini_checker or check_gemini_key_pool
        self._tts_checker = tts_checker or check_tts_api_credentials
        self._tts_all_checker = tts_all_checker or check_all_configured_tts
        self._tts_inputs: dict[SecretKey, QLineEdit] = {}
        self._tts_test_buttons: list[QPushButton] = []
        self._probing = False
        self._active_probes: list[_ProbeRunnable] = []

        self.setWindowTitle("Cài đặt hệ thống & API Keys")
        self.setMinimumSize(760, 600)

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

        self._test_gemini_btn = QPushButton("Kiểm tra kết nối API Key")
        self._test_gemini_btn.setProperty("primary", True)
        self._test_gemini_btn.setToolTip("Kiểm tra từng Gemini API Key đang nhập (miễn phí 0 token)")
        self._test_gemini_btn.clicked.connect(self.test_gemini_keys)
        count_row.addWidget(self._test_gemini_btn)
        layout.addLayout(count_row)

        self._gemini_check_result = QPlainTextEdit()
        self._gemini_check_result.setReadOnly(True)
        self._gemini_check_result.setMaximumHeight(96)
        self._gemini_check_result.setPlaceholderText(
            "Bấm 'Kiểm tra kết nối API Key' để xác thực từng key ngay (không tốn token)..."
        )
        layout.addWidget(self._gemini_check_result)

        self._gemini_keys_edit.textChanged.connect(self._update_gemini_count)
        return widget

    def _update_gemini_count(self) -> None:
        lines = [
            line.strip()
            for line in self._gemini_keys_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._gemini_count_label.setText(f"Đang cấu hình: {len(lines)} key")

    def _collect_tts_form_values(self) -> dict[SecretKey, str]:
        return {k: le.text().strip() for k, le in self._tts_inputs.items()}

    def test_gemini_keys(self) -> None:
        """Asynchronously test every Gemini API key currently entered in the text area."""
        keys = [
            line.strip()
            for line in self._gemini_keys_edit.toPlainText().splitlines()
            if line.strip()
        ]
        self._gemini_check_result.setPlainText("Đang kiểm tra kết nối Gemini API...")
        self._start_probe("gemini", lambda: self._gemini_checker(keys))

    def test_single_tts_service(self, service_id: str) -> None:
        """Asynchronously test credentials currently typed for one Cloud TTS provider."""
        values = self._collect_tts_form_values()
        self._tts_check_result.setPlainText(f"Đang kiểm tra kết nối {service_id}...")
        self._start_probe("tts", lambda: [self._tts_checker(service_id, values)])

    def test_all_tts_keys(self) -> None:
        """Asynchronously test every Cloud TTS service that has credentials entered."""
        values = self._collect_tts_form_values()
        self._tts_check_result.setPlainText("Đang kiểm tra kết nối tất cả TTS API Key đã nhập...")
        self._start_probe("tts", lambda: self._tts_all_checker(values))

    def _start_probe(self, target: str, fn: Callable[[], list[ApiCheckResult]]) -> None:
        self._probing = True
        self._set_probe_buttons_enabled(False)
        worker = _ProbeRunnable(target, fn)
        worker.signals.finished.connect(self._on_probe_finished)
        self._active_probes.append(worker)
        QThreadPool.globalInstance().start(worker)

    def _on_probe_finished(self, target: str, results: list[ApiCheckResult]) -> None:
        self._probing = False
        self._set_probe_buttons_enabled(True)
        _, summary = format_check_results(results)
        if target == "gemini":
            self._gemini_check_result.setPlainText(summary)
        else:
            self._tts_check_result.setPlainText(summary)

    def _set_probe_buttons_enabled(self, enabled: bool) -> None:
        self._test_gemini_btn.setEnabled(enabled)
        self._test_all_tts_btn.setEnabled(enabled)
        for btn in self._tts_test_buttons:
            btn.setEnabled(enabled)

    def _build_tts_tab(self) -> QWidget:
        outer_widget = QWidget()
        outer_layout = QVBoxLayout(outer_widget)
        outer_layout.setContentsMargins(10, 10, 10, 10)
        outer_layout.setSpacing(8)

        top_bar = QHBoxLayout()
        note = QLabel("Kiểm tra kết nối trực tiếp bằng các API Key đang nhập (không cần lưu trước).")
        note.setObjectName("workspaceSubheading")
        self._test_all_tts_btn = QPushButton("Kiểm tra tất cả TTS đã nhập")
        self._test_all_tts_btn.setProperty("primary", True)
        self._test_all_tts_btn.clicked.connect(self.test_all_tts_keys)
        top_bar.addWidget(note, 1)
        top_bar.addWidget(self._test_all_tts_btn)
        outer_layout.addLayout(top_bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(6, 6, 6, 6)
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        for secret_key, label_text, is_secret, service_id in TTS_SECRET_FIELDS:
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
                toggle_btn.setFixedWidth(56)
                toggle_btn.toggled.connect(
                    lambda checked, le=line_edit, btn=toggle_btn: self._toggle_visibility(
                        le, btn, checked
                    )
                )
                row.addWidget(toggle_btn)

            if service_id is not None:
                test_btn = QPushButton("Kiểm tra")
                test_btn.setFixedWidth(84)
                test_btn.setToolTip(f"Kiểm tra kết nối {label_text}")
                test_btn.clicked.connect(
                    lambda _c=False, sid=service_id: self.test_single_tts_service(sid)
                )
                self._tts_test_buttons.append(test_btn)
                row.addWidget(test_btn)

            self._tts_inputs[secret_key] = line_edit
            form.addRow(label_text + ":", row)

        scroll.setWidget(content)
        outer_layout.addWidget(scroll, 1)

        self._tts_check_result = QPlainTextEdit()
        self._tts_check_result.setReadOnly(True)
        self._tts_check_result.setMaximumHeight(90)
        self._tts_check_result.setPlaceholderText(
            "Kết quả kiểm tra kết nối các dịch vụ AI TTS sẽ hiển thị tại đây..."
        )
        outer_layout.addWidget(self._tts_check_result)
        return outer_widget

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
        self._cache_stats_label = QLabel()
        self._cache_stats_label.setWordWrap(True)
        self._refresh_cache_stats_label()

        clean_tmp_btn = QPushButton("Dọn Preview tạm")
        clean_tmp_btn.setToolTip("Xóa các file preview_clip*.mp4 & *.tmp (giữ nguyên video xuất cuối)")
        clean_tmp_btn.clicked.connect(self._on_cleanup_temp_previews)

        prune_old_btn = QPushButton("Dọn > 14 ngày")
        prune_old_btn.setToolTip("Xóa bớt file cache AI/TTS cũ hơn 14 ngày")
        prune_old_btn.clicked.connect(self._on_prune_old_cache)

        clear_cache_btn = QPushButton("Xóa hết Cache")
        clear_cache_btn.setProperty("danger", True)
        clear_cache_btn.clicked.connect(self._on_clear_cache)

        cache_row.addWidget(self._cache_stats_label, 1)
        cache_row.addWidget(clean_tmp_btn)
        cache_row.addWidget(prune_old_btn)
        cache_row.addWidget(clear_cache_btn)
        hw_layout.addLayout(cache_row)

        layout.addWidget(hw_card)

        # Isolated Local Voice Clone Workers status card
        workers_card = QFrame()
        workers_card.setObjectName("infoCard")
        w_layout = QVBoxLayout(workers_card)
        w_layout.setContentsMargins(12, 12, 12, 12)
        w_layout.setSpacing(6)

        w_title = QLabel("Local Voice Clone Workers (Môi trường uv Python 3.11 cô lập)")
        w_title.setObjectName("sectionTitle")
        w_layout.addWidget(w_title)

        self._worker_status_labels: dict[str, QLabel] = {}
        for worker_name, friendly in (
            ("rvc", "RVC Worker (.pth + .index)"),
            ("tts_clone", "Zero-Shot Worker (.wav / .mp3)"),
            ("whisper", "Whisper Aligner (faster-whisper)"),
        ):
            row = QHBoxLayout()
            status = self._container.worker_manager.inspect_status(worker_name, run_ping=False)
            lbl = QLabel(f"{friendly}: {status.details}")
            lbl.setWordWrap(True)
            self._worker_status_labels[worker_name] = lbl
            ping_btn = QPushButton("Ping")
            ping_btn.clicked.connect(
                lambda _c=False, wn=worker_name, fn=friendly: self._ping_worker(wn, fn)
            )
            guide_btn = QPushButton("Lệnh cài")
            guide_btn.clicked.connect(
                lambda _c=False, wn=worker_name: self._show_worker_install_guide(wn)
            )
            row.addWidget(lbl, 1)
            row.addWidget(ping_btn)
            row.addWidget(guide_btn)
            w_layout.addLayout(row)

        unload_btn = QPushButton("Dừng tất cả Worker & Giải phóng VRAM")
        unload_btn.clicked.connect(self._unload_all_workers)
        w_layout.addWidget(unload_btn)

        layout.addWidget(workers_card)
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

    def _ping_worker(self, worker_name: str, friendly: str) -> None:
        status = self._container.worker_manager.inspect_status(worker_name, run_ping=True)
        lbl = self._worker_status_labels.get(worker_name)
        if lbl is not None:
            lbl.setText(f"{friendly}: {status.details}")

    def _show_worker_install_guide(self, worker_name: str) -> None:
        setup_cmd = " ".join(build_worker_setup_command(self._container.base_dir, worker_name))
        readme = self._container.base_dir / "workers" / worker_name / "README.md"
        QMessageBox.information(
            self,
            f"Cài đặt worker {worker_name}",
            f"Để cài môi trường Python 3.11 cô lập (không ảnh hưởng PySide6), mở PowerShell tại "
            f"{self._container.base_dir} và chạy:\n\n{setup_cmd}\n\n"
            f"Chi tiết cài PyTorch CUDA cho RTX 4050 xem tại:\n{readme}",
        )

    def _unload_all_workers(self) -> None:
        self._container.worker_manager.shutdown_all()
        for worker_name, friendly in (
            ("rvc", "RVC Worker (.pth + .index)"),
            ("tts_clone", "Zero-Shot Worker (.wav / .mp3)"),
            ("whisper", "Whisper Aligner (faster-whisper)"),
        ):
            status = self._container.worker_manager.inspect_status(worker_name, run_ping=False)
            lbl = self._worker_status_labels.get(worker_name)
            if lbl is not None:
                lbl.setText(f"{friendly}: {status.details}")

    def _refresh_cache_stats_label(self, note: str = "") -> None:
        total = self._container.cache_manager.stats()
        ai_st = self._container.cache_manager.stats("ai")
        tts_st = self._container.cache_manager.stats("tts")
        base = (
            f"Cache tổng: {total.file_count} file ({format_bytes(total.total_bytes)}) "
            f"[AI: {format_bytes(ai_st.total_bytes)} · TTS: {format_bytes(tts_st.total_bytes)}]"
        )
        self._cache_stats_label.setText(f"{base} — {note}" if note else base)

    def _on_cleanup_temp_previews(self) -> None:
        removed, freed = cleanup_temp_previews(self._container.projects_root_path())
        self._refresh_cache_stats_label(
            f"Đã dọn {removed} tệp tạm ({format_bytes(freed)})"
        )

    def _on_prune_old_cache(self) -> None:
        removed, freed = self._container.cache_manager.prune_older_than(14.0)
        self._refresh_cache_stats_label(
            f"Đã dọn {removed} file cũ ({format_bytes(freed)})"
        )

    def _on_clear_cache(self) -> None:
        removed = self._container.cache_manager.clear()
        self._refresh_cache_stats_label(f"Đã xóa {removed} file")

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


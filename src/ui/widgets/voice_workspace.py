"""Tab 2 workspace: multi-provider TTS, local clone/import config, per-segment pacing & playback."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.core.api_probe import (
    check_gemini_key_pool,
    check_tts_api_credentials,
    format_check_results,
)
from src.core.cache import CacheManager
from src.core.models import Segment, TTSProviderId
from src.core.secrets import SecretKey
from src.tts.base import TTSCancelledError, TTSProvider
from src.tts.engine import (
    ChapterSynthesisResult,
    SegmentSynthesisOutput,
    TTSEngine,
    TTSProgress,
)
from src.tts.registry import TTSRegistry
from src.ui.widgets.subtitle_panel import SubtitlePanel


class _TTSWorkerSignals(QObject):
    progress = Signal(object)
    finished = Signal(str, object)
    failed = Signal(str)
    cancelled = Signal()


class _TTSRunnable(QRunnable):
    """Runs TTS network/local synthesis and stitching off the Qt main thread."""

    def __init__(
        self,
        task_name: str,
        fn: Callable[[Callable[[TTSProgress], None], Callable[[], bool]], Any],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.task_name = task_name
        self._fn = fn
        self._cancel_event = cancel_event
        self.signals = _TTSWorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn(
                lambda prog: self.signals.progress.emit(prog),
                self._cancel_event.is_set,
            )
        except TTSCancelledError:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(self.task_name, result)


class VoiceWorkspace(QWidget):
    """Tab 2 studio for selecting TTS/clone voices, tweaking segment pacing, and mastering audio."""

    project_modified = Signal()
    status_message = Signal(str)

    def __init__(
        self,
        container: AppContainer,
        *,
        provider_factory: Callable[[TTSProviderId], TTSProvider] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._container = container
        self._registry = TTSRegistry(
            container.secret_store,
            worker_manager=container.worker_manager,
            gpu_lock=container.gpu_lock,
            cache_dir=container.cache_root_path(),
            ffmpeg_path=container.hardware.ffmpeg_path,
        )
        self._provider_factory = provider_factory
        self._syncing_ui = False
        self._running = False
        self._cancel_event = threading.Event()
        self._active_worker: _TTSRunnable | None = None
        self._last_narration_wav: Path | None = None

        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(0.95)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        self._sub_tabs = QTabWidget()
        voice_tab = QWidget()
        voice_layout = QVBoxLayout(voice_tab)
        voice_layout.setContentsMargins(8, 8, 8, 8)
        voice_layout.setSpacing(10)
        voice_layout.addWidget(self._build_provider_panel())
        voice_layout.addWidget(self._build_segments_panel(), 1)
        voice_layout.addWidget(self._build_action_bar())

        self.subtitle_panel = SubtitlePanel(container, parent=self)
        self.subtitle_panel.project_modified.connect(self.project_modified.emit)
        self.subtitle_panel.status_message.connect(self.status_message.emit)

        self._sub_tabs.addTab(voice_tab, "Giọng đọc TTS & Nhịp")
        self._sub_tabs.addTab(self.subtitle_panel, "Phụ đề tự động (SRT / ASS)")
        root.addWidget(self._sub_tabs, 1)

        self.load_from_project()

    def _build_provider_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)

        # Row 1: Provider & Voice selection + credential check
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("Nguồn giọng:"))
        self._provider_combo = QComboBox()
        for desc in self._registry.list_descriptors():
            self._provider_combo.addItem(f"[{desc.group}] {desc.display_name}", desc.id)
        self._provider_combo.setMinimumWidth(290)
        self._provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        row1.addWidget(self._provider_combo)

        row1.addWidget(QLabel("Giọng đọc / Voice ID:"))
        self._voice_combo = QComboBox()
        self._voice_combo.setEditable(True)
        self._voice_combo.setMinimumWidth(240)
        self._voice_combo.currentTextChanged.connect(self._on_tts_config_changed)
        row1.addWidget(self._voice_combo, 1)

        self._refresh_voices_btn = QPushButton("Tải giọng")
        self._refresh_voices_btn.clicked.connect(self.refresh_voices_for_current_provider)
        row1.addWidget(self._refresh_voices_btn)

        self._check_key_btn = QPushButton("Kiểm tra kết nối")
        self._check_key_btn.clicked.connect(self.check_current_provider_credentials)
        row1.addWidget(self._check_key_btn)
        outer.addLayout(row1)

        # Row 2: Global speed, pitch, target loudness
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        row2.addWidget(QLabel("Tốc độ chung:"))
        self._rate_spin = QSpinBox()
        self._rate_spin.setRange(-50, 100)
        self._rate_spin.setSuffix("%")
        self._rate_spin.valueChanged.connect(self._on_tts_config_changed)
        row2.addWidget(self._rate_spin)

        row2.addWidget(QLabel("Cao độ:"))
        self._pitch_spin = QDoubleSpinBox()
        self._pitch_spin.setRange(-12.0, 12.0)
        self._pitch_spin.setSingleStep(0.5)
        self._pitch_spin.setSuffix(" st")
        self._pitch_spin.valueChanged.connect(self._on_tts_config_changed)
        row2.addWidget(self._pitch_spin)

        row2.addWidget(QLabel("Âm lượng chuẩn:"))
        self._lufs_spin = QDoubleSpinBox()
        self._lufs_spin.setRange(-24.0, -8.0)
        self._lufs_spin.setValue(-14.0)
        self._lufs_spin.setSingleStep(0.5)
        self._lufs_spin.setSuffix(" LUFS")
        self._lufs_spin.valueChanged.connect(self._on_tts_config_changed)
        row2.addWidget(self._lufs_spin)

        apply_all_btn = QPushButton("Áp dụng tốc độ cho mọi đoạn")
        apply_all_btn.clicked.connect(self.apply_global_rate_to_all_segments)
        row2.addWidget(apply_all_btn)
        row2.addStretch()
        outer.addLayout(row2)

        # Row 3: Contextual local file pickers & RVC / Zero-Shot tuning controls
        self._local_files_bar = QWidget()
        local_outer = QVBoxLayout(self._local_files_bar)
        local_outer.setContentsMargins(0, 2, 0, 0)
        local_outer.setSpacing(6)

        local_l = QHBoxLayout()
        local_l.setSpacing(8)

        self._local_primary_label = QLabel("File giọng:")
        self._local_primary_edit = QLineEdit()
        self._local_primary_edit.textChanged.connect(self._on_tts_config_changed)
        self._local_primary_browse = QPushButton("Chọn file...")
        self._local_primary_browse.clicked.connect(self._browse_primary_local_file)

        self._local_secondary_label = QLabel("File .index:")
        self._local_secondary_edit = QLineEdit()
        self._local_secondary_edit.textChanged.connect(self._on_tts_config_changed)
        self._local_secondary_browse = QPushButton("Chọn .index...")
        self._local_secondary_browse.clicked.connect(self._browse_secondary_index_file)

        local_l.addWidget(self._local_primary_label)
        local_l.addWidget(self._local_primary_edit, 1)
        local_l.addWidget(self._local_primary_browse)
        local_l.addWidget(self._local_secondary_label)
        local_l.addWidget(self._local_secondary_edit, 1)
        local_l.addWidget(self._local_secondary_browse)
        local_outer.addLayout(local_l)

        # RVC tuning sub-row (Pitch Shift, Index Rate, Protect, Unload VRAM)
        self._rvc_tuning_bar = QWidget()
        rvc_l = QHBoxLayout(self._rvc_tuning_bar)
        rvc_l.setContentsMargins(0, 0, 0, 0)
        rvc_l.setSpacing(10)

        rvc_l.addWidget(QLabel("RVC Pitch (bán cung):"))
        self._rvc_pitch_spin = QSpinBox()
        self._rvc_pitch_spin.setRange(-12, 12)
        self._rvc_pitch_spin.valueChanged.connect(self._on_tts_config_changed)
        rvc_l.addWidget(self._rvc_pitch_spin)

        rvc_l.addWidget(QLabel("Index Rate:"))
        self._rvc_index_rate_spin = QDoubleSpinBox()
        self._rvc_index_rate_spin.setRange(0.0, 1.0)
        self._rvc_index_rate_spin.setSingleStep(0.05)
        self._rvc_index_rate_spin.setValue(0.5)
        self._rvc_index_rate_spin.valueChanged.connect(self._on_tts_config_changed)
        rvc_l.addWidget(self._rvc_index_rate_spin)

        rvc_l.addWidget(QLabel("Protect:"))
        self._rvc_protect_spin = QDoubleSpinBox()
        self._rvc_protect_spin.setRange(0.0, 0.5)
        self._rvc_protect_spin.setSingleStep(0.05)
        self._rvc_protect_spin.setValue(0.33)
        self._rvc_protect_spin.valueChanged.connect(self._on_tts_config_changed)
        rvc_l.addWidget(self._rvc_protect_spin)

        unload_vram_btn = QPushButton("Giải phóng VRAM")
        unload_vram_btn.clicked.connect(self.unload_local_workers)
        rvc_l.addStretch()
        rvc_l.addWidget(unload_vram_btn)
        self._rvc_tuning_bar.setVisible(False)
        local_outer.addWidget(self._rvc_tuning_bar)

        self._local_files_bar.setVisible(False)
        outer.addWidget(self._local_files_bar)

        return card

    def _build_segments_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("workspaceCard")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        title = QLabel("Danh sách đoạn thoại & Điều chỉnh nhịp từng đoạn (Cache SHA-256)")
        title.setObjectName("sectionTitle")
        self._summary_label = QLabel("0 đoạn")
        self._summary_label.setProperty("pill", "info")
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(self._summary_label)
        layout.addLayout(hdr)

        self._table = QTableWidget(0, 8)
        self._table.setHorizontalHeaderLabels(
            [
                "#",
                "Nội dung thoại",
                "Nghỉ trước (ms)",
                "Nghỉ sau (ms)",
                "Tốc độ (%)",
                "Thời lượng",
                "Cache",
                "Nghe thử",
            ]
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5, 6, 7):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemChanged.connect(self._on_segment_item_changed)
        layout.addWidget(self._table, 1)
        return panel

    def _build_action_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("workspaceCard")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        self._synth_all_btn = QPushButton("Tổng hợp toàn chương & Ghép nhịp (-14 LUFS)")
        self._synth_all_btn.setProperty("primary", True)
        self._synth_all_btn.clicked.connect(self.synthesize_all_segments)
        layout.addWidget(self._synth_all_btn)

        self._play_full_btn = QPushButton("▶ Phát bản hoàn chỉnh")
        self._play_full_btn.setEnabled(False)
        self._play_full_btn.clicked.connect(self.play_full_narration)
        layout.addWidget(self._play_full_btn)

        self._stop_play_btn = QPushButton("⏹ Dừng")
        self._stop_play_btn.clicked.connect(self.stop_playback)
        layout.addWidget(self._stop_play_btn)

        self._cancel_btn = QPushButton("Hủy")
        self._cancel_btn.setProperty("danger", True)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.cancel_running_task)
        layout.addWidget(self._cancel_btn)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedWidth(150)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("Sẵn sàng")
        self._status_label.setObjectName("workspaceSubheading")
        layout.addWidget(self._status_label, 1)
        return bar

    # ------------------------------------------------------------------
    # Engine & Provider helpers
    # ------------------------------------------------------------------

    def _active_cache_manager(self) -> CacheManager:
        if self._container.current_project_dir is not None:
            return CacheManager(self._container.current_project_dir / "cache")
        return self._container.cache_manager

    def _build_engine(self) -> TTSEngine:
        return TTSEngine(
            cache=self._active_cache_manager(),
            ffmpeg_path=self._container.hardware.ffmpeg_path,
        )

    def _current_provider_id(self) -> TTSProviderId:
        return self._provider_combo.currentData() or "edge_tts"

    def _create_provider(self, provider_id: TTSProviderId | None = None) -> TTSProvider:
        pid = provider_id or self._current_provider_id()
        if self._provider_factory is not None:
            return self._provider_factory(pid)
        return self._registry.create(pid)

    def _selected_voice_id(self) -> str:
        idx = self._voice_combo.currentIndex()
        current_text = self._voice_combo.currentText().strip()
        if idx >= 0 and self._voice_combo.itemText(idx) == current_text:
            data = self._voice_combo.itemData(idx)
            if isinstance(data, str) and data:
                return data
        return current_text

    # ------------------------------------------------------------------
    # Project sync & UI refresh
    # ------------------------------------------------------------------

    def load_from_project(self) -> None:
        self._syncing_ui = True
        try:
            project = self._container.current_project
            project_dir = self._container.current_project_dir
            if project is not None:
                cfg = project.tts_config
                p_idx = self._provider_combo.findData(cfg.provider)
                if p_idx >= 0:
                    self._provider_combo.setCurrentIndex(p_idx)
                self._rate_spin.setValue(cfg.rate_percent)
                self._pitch_spin.setValue(cfg.pitch_semitones)
                self._lufs_spin.setValue(cfg.target_lufs)
                self._populate_voices_for_provider(cfg.provider)
                target_voice = (
                    cfg.zeroshot_backend
                    if cfg.provider == "local_zeroshot"
                    else cfg.base_voice_id
                    if cfg.provider in {"edge_tts", "local_rvc"}
                    else (cfg.api_voice_id or cfg.base_voice_id)
                )
                self._select_voice_in_combo(target_voice)
                self._rvc_pitch_spin.setValue(cfg.rvc_pitch_shift)
                self._rvc_index_rate_spin.setValue(cfg.rvc_index_rate)
                self._rvc_protect_spin.setValue(cfg.rvc_protect)
                self._update_local_file_bar(cfg.provider)

                if project_dir is not None:
                    narration = project_dir / "work" / "narration.wav"
                    self._last_narration_wav = narration if narration.is_file() else None
                else:
                    self._last_narration_wav = None
            else:
                self._populate_voices_for_provider(self._current_provider_id())
                self._update_local_file_bar(self._current_provider_id())
                self._last_narration_wav = None

            self._play_full_btn.setEnabled(
                self._last_narration_wav is not None and self._last_narration_wav.is_file()
            )
            self._populate_segments_table()
            self.subtitle_panel.load_from_project()
        finally:
            self._syncing_ui = False

    def _populate_voices_for_provider(self, provider_id: TTSProviderId) -> None:
        provider = self._create_provider(provider_id)
        voices = provider.list_voices()
        self._voice_combo.blockSignals(True)
        self._voice_combo.clear()
        for voice in voices:
            label = f"{voice.name} ({voice.id})" if voice.id else voice.name
            self._voice_combo.addItem(label, voice.id)
        self._voice_combo.blockSignals(False)

    def _select_voice_in_combo(self, voice_id: str) -> None:
        if not voice_id:
            return
        idx = self._voice_combo.findData(voice_id)
        if idx >= 0:
            self._voice_combo.setCurrentIndex(idx)
        else:
            self._voice_combo.setCurrentText(voice_id)

    def _update_local_file_bar(self, provider_id: TTSProviderId) -> None:
        project = self._container.current_project
        if provider_id == "local_import":
            self._local_files_bar.setVisible(True)
            self._rvc_tuning_bar.setVisible(False)
            self._local_primary_label.setText("File Audio có sẵn:")
            self._local_primary_edit.setPlaceholderText("Chọn file .wav / .mp3 / .flac trên máy...")
            self._local_primary_edit.setText(
                project.tts_config.imported_audio_path if project else ""
            )
            self._local_secondary_label.setVisible(False)
            self._local_secondary_edit.setVisible(False)
            self._local_secondary_browse.setVisible(False)
        elif provider_id == "local_zeroshot":
            self._local_files_bar.setVisible(True)
            self._rvc_tuning_bar.setVisible(False)
            self._local_primary_label.setText("File giọng mẫu (5–30s):")
            self._local_primary_edit.setPlaceholderText("Chọn file .wav / .mp3 giọng mẫu trên máy...")
            self._local_primary_edit.setText(
                project.tts_config.reference_audio_path if project else ""
            )
            self._local_secondary_label.setVisible(False)
            self._local_secondary_edit.setVisible(False)
            self._local_secondary_browse.setVisible(False)
        elif provider_id == "local_rvc":
            self._local_files_bar.setVisible(True)
            self._rvc_tuning_bar.setVisible(True)
            self._local_primary_label.setText("Model RVC (.pth):")
            self._local_primary_edit.setPlaceholderText("Chọn file model .pth trên máy...")
            self._local_primary_edit.setText(project.tts_config.rvc_model_path if project else "")
            self._local_secondary_label.setVisible(True)
            self._local_secondary_edit.setVisible(True)
            self._local_secondary_browse.setVisible(True)
            self._local_secondary_edit.setPlaceholderText("Tùy chọn file .index...")
            self._local_secondary_edit.setText(project.tts_config.rvc_index_path if project else "")
        else:
            self._local_files_bar.setVisible(False)
            self._rvc_tuning_bar.setVisible(False)

    def _on_provider_changed(self) -> None:
        if self._syncing_ui:
            return
        pid = self._current_provider_id()
        self._syncing_ui = True
        try:
            self._populate_voices_for_provider(pid)
            self._update_local_file_bar(pid)
        finally:
            self._syncing_ui = False
        self._on_tts_config_changed()
        self._populate_segments_table()

    def _on_tts_config_changed(self) -> None:
        if self._syncing_ui or self._container.current_project is None:
            return
        cfg = self._container.current_project.tts_config
        pid = self._current_provider_id()
        cfg.provider = pid
        voice = self._selected_voice_id()
        if pid in {"edge_tts", "local_rvc"}:
            cfg.base_voice_id = voice
        else:
            cfg.api_voice_id = voice
        cfg.rate_percent = self._rate_spin.value()
        cfg.pitch_semitones = self._pitch_spin.value()
        cfg.target_lufs = self._lufs_spin.value()

        if pid == "local_import":
            cfg.imported_audio_path = self._local_primary_edit.text().strip()
            cfg.clone_mode = "none"
        elif pid == "local_zeroshot":
            cfg.reference_audio_path = self._local_primary_edit.text().strip()
            if voice in {"f5_tts_vn", "vieneu_tts", "xtts_v2"}:
                cfg.zeroshot_backend = voice  # type: ignore[assignment]
            cfg.clone_mode = "zeroshot"
        elif pid == "local_rvc":
            cfg.rvc_model_path = self._local_primary_edit.text().strip()
            cfg.rvc_index_path = self._local_secondary_edit.text().strip()
            cfg.rvc_pitch_shift = self._rvc_pitch_spin.value()
            cfg.rvc_index_rate = round(self._rvc_index_rate_spin.value(), 2)
            cfg.rvc_protect = round(self._rvc_protect_spin.value(), 2)
            cfg.clone_mode = "rvc"
        else:
            cfg.clone_mode = "none"

        self.project_modified.emit()
        self._refresh_cache_badges()

    def _browse_primary_local_file(self) -> None:
        pid = self._current_provider_id()
        file_filter = (
            "RVC Model (*.pth);;All Files (*.*)"
            if pid == "local_rvc"
            else "Audio Files (*.wav *.mp3 *.flac *.ogg);;All Files (*.*)"
        )
        selected, _ = QFileDialog.getOpenFileName(
            self, "Chọn file giọng trên máy", str(self._container.base_dir), file_filter
        )
        if selected:
            self._local_primary_edit.setText(selected)

    def _browse_secondary_index_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file RVC .index (tùy chọn)",
            str(self._container.base_dir),
            "RVC Index (*.index);;All Files (*.*)",
        )
        if selected:
            self._local_secondary_edit.setText(selected)

    def refresh_voices_for_current_provider(self) -> None:
        pid = self._current_provider_id()
        self._populate_voices_for_provider(pid)
        self.status_message.emit(f"Đã tải danh sách giọng cho {pid}.")

    def unload_local_workers(self) -> None:
        self._container.worker_manager.shutdown_all()
        self.status_message.emit("Đã dừng worker clone cục bộ và giải phóng VRAM GPU.")

    def check_current_provider_credentials(self, *, show_dialog: bool = True) -> None:
        """Asynchronously test live connectivity for the selected TTS provider."""
        if self._running:
            return
        pid = self._current_provider_id()
        provider = self._create_provider(pid)
        self._show_cred_dialog = show_dialog

        def _work(
            _progress_cb: Callable[[TTSProgress], None],
            _cancel_check: Callable[[], bool],
        ) -> tuple[bool, str]:
            if pid == "gemini_tts":
                res = check_gemini_key_pool(self._container.secret_store.get_gemini_keys())
                return format_check_results(res)
            if pid in {
                "elevenlabs",
                "openai_tts",
                "google_cloud_tts",
                "vbee",
                "fpt_ai",
                "viettel_ai",
                "fish_audio",
                "minimax",
            }:
                vals = {sk: self._container.secret_store.get(sk) for sk in SecretKey}
                probe = check_tts_api_credentials(pid, vals)
                return format_check_results([probe])
            return provider.check_credentials()

        self._start_worker("check_creds", _work, f"Đang kiểm tra kết nối {provider.display_name}...")

    def apply_global_rate_to_all_segments(self) -> None:
        project = self._container.current_project
        if project is None:
            return
        rate = self._rate_spin.value()
        pitch = self._pitch_spin.value()
        for seg in project.segments:
            seg.rate_percent = rate
            seg.pitch_semitones = pitch
        self._populate_segments_table()
        self.project_modified.emit()
        self.status_message.emit(f"Đã áp dụng tốc độ {rate:+d}% cho {len(project.segments)} đoạn.")

    def _populate_segments_table(self) -> None:
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(0)
            project = self._container.current_project
            if project is None:
                self._summary_label.setText("Chưa mở dự án")
                return

            engine = self._build_engine()
            cached_count = 0
            total_ms = 0
            ordered = sorted(project.segments, key=lambda s: s.order)
            for row, seg in enumerate(ordered):
                self._table.insertRow(row)
                cached = engine.get_cached_segment(seg, project.tts_config)
                if cached is not None:
                    cached_count += 1
                    seg.duration_ms = cached.duration_ms
                total_ms += seg.duration_ms + seg.pause_before_ms + seg.pause_after_ms

                idx_item = QTableWidgetItem(str(row + 1))
                idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                dur_item = QTableWidgetItem(
                    f"{seg.duration_ms / 1000:.2f}s" if seg.duration_ms > 0 else "—"
                )
                dur_item.setFlags(dur_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                cache_item = QTableWidgetItem("Cache OK" if cached is not None else "Chưa tạo")
                cache_item.setFlags(cache_item.flags() & ~Qt.ItemFlag.ItemIsEditable)

                self._table.setItem(row, 0, idx_item)
                self._table.setItem(row, 1, QTableWidgetItem(seg.text))
                self._table.setItem(row, 2, QTableWidgetItem(str(seg.pause_before_ms)))
                self._table.setItem(row, 3, QTableWidgetItem(str(seg.pause_after_ms)))
                self._table.setItem(row, 4, QTableWidgetItem(str(seg.rate_percent)))
                self._table.setItem(row, 5, dur_item)
                self._table.setItem(row, 6, cache_item)

                preview_btn = QPushButton("▶ Nghe")
                preview_btn.clicked.connect(
                    lambda _checked=False, s_id=seg.id: self.synthesize_and_play_segment(s_id)
                )
                self._table.setCellWidget(row, 7, preview_btn)

            mins, secs = divmod(total_ms // 1000, 60)
            self._summary_label.setText(
                f"{len(ordered)} đoạn · Cache: {cached_count}/{len(ordered)} · "
                f"Thời lượng: {mins:02d}:{secs:02d}"
            )
        finally:
            self._table.blockSignals(False)

    def _refresh_cache_badges(self) -> None:
        project = self._container.current_project
        if project is None:
            return
        engine = self._build_engine()
        ordered = sorted(project.segments, key=lambda s: s.order)
        self._table.blockSignals(True)
        try:
            cached_count = 0
            for row, seg in enumerate(ordered):
                if row >= self._table.rowCount():
                    break
                cached = engine.get_cached_segment(seg, project.tts_config)
                if cached is not None:
                    cached_count += 1
                item = self._table.item(row, 6)
                if item is not None:
                    item.setText("Cache OK" if cached is not None else "Chưa tạo")
            self._summary_label.setText(
                f"{len(ordered)} đoạn · Cache: {cached_count}/{len(ordered)}"
            )
        finally:
            self._table.blockSignals(False)

    def _on_segment_item_changed(self, item: QTableWidgetItem) -> None:
        project = self._container.current_project
        if project is None:
            return
        ordered = sorted(project.segments, key=lambda s: s.order)
        row = item.row()
        col = item.column()
        if not (0 <= row < len(ordered)):
            return
        seg = ordered[row]
        if col == 1:
            seg.text = item.text().strip()
        elif col in {2, 3, 4}:
            try:
                val = int(item.text().strip())
            except ValueError:
                self._populate_segments_table()
                return
            if col == 2:
                seg.pause_before_ms = max(0, min(10000, val))
            elif col == 3:
                seg.pause_after_ms = max(0, min(10000, val))
            elif col == 4:
                seg.rate_percent = max(-50, min(100, val))

        self.project_modified.emit()
        self._refresh_cache_badges()

    # ------------------------------------------------------------------
    # Async Synthesis & Playback
    # ------------------------------------------------------------------

    def _set_running(self, running: bool, status_text: str = "") -> None:
        self._running = running
        self._synth_all_btn.setEnabled(not running)
        self._provider_combo.setEnabled(not running)
        self._cancel_btn.setEnabled(running)
        if status_text:
            self._status_label.setText(status_text)
        if not running:
            self._progress_bar.setValue(100 if status_text.startswith("Hoàn thành") else 0)

    def _start_worker(
        self,
        task_name: str,
        fn: Callable[[Callable[[TTSProgress], None], Callable[[], bool]], Any],
        initial_text: str,
    ) -> None:
        if self._running:
            return
        self._cancel_event = threading.Event()
        self._set_running(True, initial_text)
        self._progress_bar.setValue(5)

        runnable = _TTSRunnable(task_name, fn, self._cancel_event)
        runnable.signals.progress.connect(self._on_worker_progress)
        runnable.signals.finished.connect(self._on_worker_finished)
        runnable.signals.failed.connect(self._on_worker_failed)
        runnable.signals.cancelled.connect(self._on_worker_cancelled)
        self._active_worker = runnable
        QThreadPool.globalInstance().start(runnable)

    def cancel_running_task(self) -> None:
        if self._running:
            self._cancel_event.set()
            self._status_label.setText("Đang hủy tổng hợp TTS...")

    def synthesize_and_play_segment(self, segment_id: str) -> None:
        project = self._container.current_project
        if project is None:
            return
        target: Segment | None = next((s for s in project.segments if s.id == segment_id), None)
        if target is None:
            return
        tts_cfg = project.tts_config.model_copy(deep=True)
        style = project.ai_config.storytelling_style
        provider = self._create_provider(tts_cfg.provider)
        engine = self._build_engine()

        def _work(
            _progress_cb: Callable[[TTSProgress], None],
            _cancel_check: Callable[[], bool],
        ) -> SegmentSynthesisOutput:
            return engine.synthesize_segment(
                target,
                tts_cfg,
                provider,
                style_instruction=style,
            )

        self._start_worker("single", _work, f"Đang tổng hợp nghe thử đoạn #{target.order + 1}...")

    def synthesize_all_segments(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        if project is None or project_dir is None:
            QMessageBox.warning(
                self,
                "Chưa mở dự án",
                "Vui lòng tạo hoặc mở 1 dự án trước khi tổng hợp giọng đọc.",
            )
            return

        provider = self._create_provider(project.tts_config.provider)
        engine = self._build_engine()

        def _work(
            progress_cb: Callable[[TTSProgress], None],
            cancel_check: Callable[[], bool],
        ) -> ChapterSynthesisResult:
            return engine.synthesize_project(
                project,
                project_dir,
                provider,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )

        self._start_worker("chapter", _work, "Đang tổng hợp toàn bộ chương và ghép nhịp...")

    def _on_worker_progress(self, prog: TTSProgress) -> None:
        pct = int((prog.current / max(1, prog.total)) * 95)
        self._progress_bar.setValue(max(5, pct))
        self._status_label.setText(prog.message)

    def _on_worker_finished(self, task_name: str, payload: Any) -> None:
        self._active_worker = None
        if task_name == "check_creds":
            ok, msg = payload
            short = "Kết nối TTS hợp lệ" if ok else "Kiểm tra kết nối TTS chưa đạt"
            self._set_running(False, short)
            self.status_message.emit(msg.splitlines()[0] if msg else short)
            if getattr(self, "_show_cred_dialog", True):
                if ok:
                    QMessageBox.information(self, "Kiểm tra kết nối API TTS", msg)
                else:
                    QMessageBox.warning(self, "Chưa sẵn sàng API TTS", msg)
            return
        if task_name == "single":
            out: SegmentSynthesisOutput = payload
            self._populate_segments_table()
            tag = "Cache hit" if out.cache_hit else "Mới tạo"
            msg = f"Hoàn thành nghe thử ({tag} · {out.duration_ms / 1000:.2f}s)"
            self._set_running(False, msg)
            self._play_file(out.wav_path)
            self.status_message.emit(msg)
        elif task_name == "chapter":
            res: ChapterSynthesisResult = payload
            self._last_narration_wav = res.stitch.output_wav_path
            self._play_full_btn.setEnabled(True)
            self._populate_segments_table()
            mins, secs = divmod(res.stitch.total_duration_ms // 1000, 60)
            norm_tag = "FFmpeg -14 LUFS" if res.stitch.normalized_with_ffmpeg else "RMS norm"
            msg = (
                f"Hoàn thành: {mins:02d}:{secs:02d} ({norm_tag} · "
                f"Cache hits: {res.cache_hits}, Mới tạo: {res.synthesized_count})"
            )
            self._set_running(False, msg)
            self.project_modified.emit()
            self.status_message.emit(msg)

    def _on_worker_failed(self, error_msg: str) -> None:
        self._active_worker = None
        self._set_running(False, "Lỗi tổng hợp TTS")
        QMessageBox.critical(self, "Lỗi TTS", error_msg)

    def _on_worker_cancelled(self) -> None:
        self._active_worker = None
        self._set_running(False, "Đã hủy tổng hợp giọng đọc")
        self.status_message.emit("Đã hủy tổng hợp TTS.")

    def _play_file(self, wav_path: Path) -> None:
        if not wav_path.is_file():
            return
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(str(wav_path.resolve())))
        self._player.play()

    def play_full_narration(self) -> None:
        if self._last_narration_wav and self._last_narration_wav.is_file():
            self._play_file(self._last_narration_wav)
            self.status_message.emit(f"Đang phát: {self._last_narration_wav.name}")

    def stop_playback(self) -> None:
        self._player.stop()


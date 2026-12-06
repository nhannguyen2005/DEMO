"""Tab 4 workspace: Full NVENC/x264 video export studio with readiness check, progress & clean cancel."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.core.models import AspectRatio, VideoCodec
from src.core.project_store import slugify_project_name
from src.video.encoder import (
    RenderCancelledError,
    RenderProgress,
    RenderResult,
    estimate_export_metrics,
)
from src.video.filtergraph import RenderSpec


class _ExportSignals(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class _ExportRunnable(QRunnable):
    def __init__(
        self,
        fn: Callable[[Callable[[RenderProgress], None], Callable[[], bool]], RenderResult],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._fn = fn
        self._cancel_event = cancel_event
        self.signals = _ExportSignals()

    def run(self) -> None:
        try:
            res = self._fn(
                lambda prog: self.signals.progress.emit(prog),
                self._cancel_event.is_set,
            )
        except RenderCancelledError:
            self.signals.cancelled.emit()
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        else:
            self.signals.finished.emit(res)


class ExportWorkspace(QWidget):
    """Tab 4 studio for configuring and running final 16:9 / 9:16 FFmpeg NVENC/x264 exports."""

    project_modified = Signal()
    status_message = Signal(str)

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._container = container
        self._syncing_ui = False
        self._running = False
        self._cancel_event = threading.Event()
        self._active_worker: _ExportRunnable | None = None
        self._last_output: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        root.addWidget(self._build_readiness_card())
        root.addWidget(self._build_settings_card())
        root.addWidget(self._build_progress_card())
        root.addStretch()

        self.load_from_project()

    def _build_readiness_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        title = QLabel("Kiểm tra sẵn sàng trước khi xuất Video")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        row = QHBoxLayout()
        row.setSpacing(10)
        self._chk_narr_pill = QLabel("Giọng đọc: —")
        self._chk_sub_pill = QLabel("Phụ đề ASS: —")
        self._chk_bg_pill = QLabel("Nền Video: —")
        self._chk_ff_pill = QLabel("FFmpeg/NVENC: —")
        for lbl in (
            self._chk_narr_pill,
            self._chk_sub_pill,
            self._chk_bg_pill,
            self._chk_ff_pill,
        ):
            lbl.setProperty("pill", "info")
            row.addWidget(lbl)
        row.addStretch()
        layout.addLayout(row)
        return card

    def _build_settings_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        form = QFormLayout(card)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(10)

        self._aspect_combo = QComboBox()
        self._aspect_combo.addItem("16:9 Ngang — YouTube (1920x1080)", "16:9")
        self._aspect_combo.addItem("9:16 Dọc — TikTok / Shorts / Reels (1080x1920)", "9:16")
        self._aspect_combo.currentIndexChanged.connect(self._on_export_settings_changed)

        self._fps_combo = QComboBox()
        for fps in (24, 30, 60):
            self._fps_combo.addItem(f"{fps} fps", fps)
        self._fps_combo.setCurrentIndex(1)
        self._fps_combo.currentIndexChanged.connect(self._on_export_settings_changed)

        self._codec_combo = QComboBox()
        self._codec_combo.addItem("NVIDIA NVENC H.264 (RTX 4050 — Siêu nhanh)", "h264_nvenc")
        self._codec_combo.addItem("NVIDIA NVENC HEVC / H.265 (Nhẹ dung lượng)", "hevc_nvenc")
        self._codec_combo.addItem("CPU libx264 (Dự phòng tương thích mọi máy)", "libx264")
        self._codec_combo.currentIndexChanged.connect(self._on_export_settings_changed)

        self._preset_combo = QComboBox()
        for p in ("p1", "p2", "p3", "p4", "p5", "p6", "veryfast", "medium"):
            self._preset_combo.addItem(p, p)
        self._preset_combo.setCurrentText("p4")
        self._preset_combo.currentIndexChanged.connect(self._on_export_settings_changed)

        self._cq_spin = QSpinBox()
        self._cq_spin.setRange(14, 34)
        self._cq_spin.setValue(21)
        self._cq_spin.valueChanged.connect(self._on_export_settings_changed)

        self._bitrate_combo = QComboBox()
        for br in ("128k", "192k", "256k", "320k"):
            self._bitrate_combo.addItem(br, br)
        self._bitrate_combo.setCurrentText("192k")
        self._bitrate_combo.currentIndexChanged.connect(self._on_export_settings_changed)

        self._burn_sub_chk = QCheckBox("Ghi đè phụ đề tiếng Việt (.ass) trực tiếp lên video")
        self._burn_sub_chk.setChecked(True)
        self._burn_sub_chk.toggled.connect(self._on_export_settings_changed)

        self._copy_srt_chk = QCheckBox("Xuất kèm file phụ đề rời (.srt) cạnh video")
        self._copy_srt_chk.setChecked(True)
        self._copy_srt_chk.toggled.connect(self._on_export_settings_changed)

        out_row = QHBoxLayout()
        self._output_edit = QLineEdit()
        self._output_edit.setPlaceholderText("Đường dẫn file .mp4 đầu ra...")
        browse_btn = QPushButton("Chọn nơi lưu...")
        browse_btn.clicked.connect(self._browse_output)
        out_row.addWidget(self._output_edit, 1)
        out_row.addWidget(browse_btn)

        form.addRow("Khung hình:", self._aspect_combo)
        form.addRow("Tốc độ khung hình:", self._fps_combo)
        form.addRow("Bộ mã hóa (Encoder):", self._codec_combo)
        form.addRow("Preset tốc độ:", self._preset_combo)
        form.addRow("Chất lượng (CQ/CRF):", self._cq_spin)
        form.addRow("Âm thanh AAC:", self._bitrate_combo)
        form.addRow("Phụ đề:", self._burn_sub_chk)
        form.addRow("Tệp kèm:", self._copy_srt_chk)
        form.addRow("File đầu ra:", out_row)

        self._estimate_label = QLabel("Ước lượng: —")
        self._estimate_label.setProperty("pill", "info")
        form.addRow("Ước lượng xuất:", self._estimate_label)
        return card

    def _build_progress_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("Sẵn sàng xuất video")
        self._status_label.setObjectName("workspaceSubheading")
        layout.addWidget(self._status_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._export_btn = QPushButton("Xuất Video Hoàn Chỉnh")
        self._export_btn.setProperty("primary", True)
        self._export_btn.clicked.connect(self.start_export)
        btn_row.addWidget(self._export_btn)

        self._cancel_btn = QPushButton("Hủy xuất")
        self._cancel_btn.setProperty("danger", True)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.cancel_export)
        btn_row.addWidget(self._cancel_btn)

        self._open_exports_btn = QPushButton("Mở thư mục Exports")
        self._open_exports_btn.clicked.connect(self.open_exports_folder)
        btn_row.addWidget(self._open_exports_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        return card

    def load_from_project(self) -> None:
        self._syncing_ui = True
        try:
            project = self._container.current_project
            project_dir = self._container.current_project_dir
            if project is not None:
                a_idx = self._aspect_combo.findData(project.aspect_ratio)
                if a_idx >= 0:
                    self._aspect_combo.setCurrentIndex(a_idx)
                f_idx = self._fps_combo.findData(project.resolution.fps)
                if f_idx >= 0:
                    self._fps_combo.setCurrentIndex(f_idx)
                c_idx = self._codec_combo.findData(project.export_preset.codec)
                if c_idx >= 0:
                    self._codec_combo.setCurrentIndex(c_idx)
                self._preset_combo.setCurrentText(project.export_preset.preset)
                self._cq_spin.setValue(project.export_preset.cq_or_crf)
                self._bitrate_combo.setCurrentText(project.export_preset.audio_bitrate)
                self._burn_sub_chk.setChecked(project.subtitle_config.enabled)
                self._copy_srt_chk.setChecked(project.export_preset.export_srt)

                if project_dir is not None:
                    slug = slugify_project_name(project.name)
                    tag = "9x16" if project.aspect_ratio == "9:16" else "16x9"
                    default_out = project_dir / "exports" / f"{slug}_{tag}.{project.export_preset.output_format}"
                    self._output_edit.setText(str(default_out))
            else:
                self._output_edit.setText("")

            self._refresh_readiness_pills()
            self._refresh_estimate()
        finally:
            self._syncing_ui = False

    def _refresh_estimate(self) -> None:
        project = self._container.current_project
        if project is None:
            self._estimate_label.setText("Ước lượng: Chưa mở dự án")
            return
        dur_ms = project.timeline.duration_ms or 60_000
        est = estimate_export_metrics(
            duration_ms=dur_ms,
            width=project.resolution.width,
            height=project.resolution.height,
            fps=project.resolution.fps,
            codec=project.export_preset.codec,
            cq_or_crf=project.export_preset.cq_or_crf,
            audio_bitrate=project.export_preset.audio_bitrate,
            has_nvenc=self._container.hardware.nvenc_supported,
        )
        self._estimate_label.setText(est.summary_text)

    def _refresh_readiness_pills(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        hw = self._container.hardware

        narr_ok = bool(project_dir and (project_dir / "work" / "narration.wav").is_file())
        sub_ok = bool(project_dir and (project_dir / "work" / "subtitles.ass").is_file())
        bg_ok = bool(project and project.timeline.video_clips)

        self._set_pill(self._chk_narr_pill, "Giọng đọc: Sẵn sàng" if narr_ok else "Giọng đọc: Chưa tạo", "ok" if narr_ok else "warn")
        self._set_pill(self._chk_sub_pill, "Phụ đề ASS: Sẵn sàng" if sub_ok else "Phụ đề ASS: Chưa tạo", "ok" if sub_ok else "info")
        self._set_pill(self._chk_bg_pill, "Nền Video: Có clip" if bg_ok else "Nền Video: Nền tối mặc định", "ok" if bg_ok else "info")
        ff_txt = "FFmpeg: NVENC sẵn sàng" if hw.nvenc_supported else ("FFmpeg: CPU x264" if hw.ffmpeg_ok else "FFmpeg: Thiếu")
        self._set_pill(self._chk_ff_pill, ff_txt, "ok" if hw.ffmpeg_ok else "warn")

    @staticmethod
    def _set_pill(label: QLabel, text: str, kind: str) -> None:
        label.setText(text)
        label.setProperty("pill", kind)
        label.style().unpolish(label)
        label.style().polish(label)

    def _on_export_settings_changed(self) -> None:
        if self._syncing_ui or self._container.current_project is None:
            return
        project = self._container.current_project
        aspect: AspectRatio = self._aspect_combo.currentData() or "16:9"
        fps = int(self._fps_combo.currentData() or 30)
        if project.aspect_ratio != aspect:
            project.set_aspect_ratio(aspect)
        project.resolution.fps = fps

        codec: VideoCodec = self._codec_combo.currentData() or "h264_nvenc"
        project.export_preset.codec = codec
        project.export_preset.preset = self._preset_combo.currentText()
        project.export_preset.cq_or_crf = self._cq_spin.value()
        project.export_preset.audio_bitrate = self._bitrate_combo.currentText()
        project.subtitle_config.enabled = self._burn_sub_chk.isChecked()
        project.export_preset.export_srt = self._copy_srt_chk.isChecked()

        if self._container.current_project_dir is not None:
            slug = slugify_project_name(project.name)
            tag = "9x16" if aspect == "9:16" else "16x9"
            self._output_edit.setText(
                str(self._container.current_project_dir / "exports" / f"{slug}_{tag}.mp4")
            )
        self._refresh_estimate()
        self.project_modified.emit()

    def _browse_output(self) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Chọn nơi lưu file video xuất",
            self._output_edit.text() or str(self._container.base_dir / "output.mp4"),
            "MP4 Video (*.mp4);;Matroska Video (*.mkv)",
        )
        if selected:
            self._output_edit.setText(selected)

    def start_export(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        ffmpeg_path = self._container.hardware.ffmpeg_path
        if project is None or project_dir is None:
            QMessageBox.warning(self, "Chưa mở dự án", "Vui lòng tạo hoặc mở dự án trước.")
            return
        if not ffmpeg_path:
            QMessageBox.warning(self, "Thiếu FFmpeg", "Vui lòng cấu hình FFmpeg trong Cài đặt.")
            return
        if self._running:
            return

        out_path = Path(self._output_edit.text().strip() or str(project_dir / "exports" / "output.mp4"))
        project_copy = project.model_copy(deep=True)
        duration_sec = (
            max(1.0, project_copy.timeline.duration_ms / 1000.0)
            if project_copy.timeline.duration_ms > 0
            else 5.0
        )
        spec = RenderSpec.from_project(
            project_copy,
            project_dir,
            out_path,
            duration_sec=duration_sec,
            quick_preview=False,
        )
        spec.include_subtitles = self._burn_sub_chk.isChecked()

        encoder = self._container.create_video_encoder()
        self._running = True
        self._cancel_event = threading.Event()
        self._export_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._progress_bar.setValue(2)
        self._status_label.setText(f"Đang khởi chạy FFmpeg ({spec.codec})...")

        def _work(
            progress_cb: Callable[[RenderProgress], None],
            cancel_check: Callable[[], bool],
        ) -> RenderResult:
            res = encoder.render(spec, progress_cb=progress_cb, cancel_check=cancel_check)
            if project_copy.export_preset.export_srt:
                srt_src = project_dir / "work" / "subtitles.srt"
                if srt_src.is_file():
                    shutil.copy2(srt_src, res.output_path.with_suffix(".srt"))
            return res

        runnable = _ExportRunnable(_work, self._cancel_event)
        runnable.signals.progress.connect(self._on_progress)
        runnable.signals.finished.connect(self._on_finished)
        runnable.signals.failed.connect(self._on_failed)
        runnable.signals.cancelled.connect(self._on_cancelled)
        self._active_worker = runnable
        QThreadPool.globalInstance().start(runnable)

    def cancel_export(self) -> None:
        if self._running:
            self._cancel_event.set()
            self._status_label.setText("Đang dừng tiến trình FFmpeg an toàn...")

    def _on_progress(self, prog: RenderProgress) -> None:
        self._progress_bar.setValue(int(prog.percent))
        self._status_label.setText(f"{prog.message} · FPS: {prog.fps:.1f}")

    def _on_finished(self, res: RenderResult) -> None:
        self._active_worker = None
        self._running = False
        self._last_output = res.output_path
        self._export_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress_bar.setValue(100)
        fb = " (dự phòng CPU)" if res.fell_back_to_cpu else ""
        msg = (
            f"Xuất video thành công ({res.codec_used}{fb} · {res.elapsed_sec:.2f}s): "
            f"{res.output_path}"
        )
        self._status_label.setText(msg)
        self.status_message.emit(msg)

    def _on_failed(self, err: str) -> None:
        self._active_worker = None
        self._running = False
        self._export_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._status_label.setText("Xuất video thất bại")
        QMessageBox.critical(self, "Lỗi xuất Video", err)

    def _on_cancelled(self) -> None:
        self._active_worker = None
        self._running = False
        self._export_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress_bar.setValue(0)
        self._status_label.setText("Đã hủy xuất video (đã dọn file tạm).")
        self.status_message.emit("Đã hủy xuất video an toàn.")

    def open_exports_folder(self) -> None:
        target = (
            self._last_output.parent
            if self._last_output is not None
            else (
                self._container.current_project_dir / "exports"
                if self._container.current_project_dir is not None
                else self._container.projects_root_path()
            )
        )
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))


"""Embedded Quick Preview modal playing FFmpeg-rendered preview_clip.mp4 before final export."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def _fmt_ms(ms: int) -> str:
    secs_total = max(0, int(ms // 1000))
    mins, secs = divmod(secs_total, 60)
    return f"{mins:02d}:{secs:02d}"


class PreviewDialog(QDialog):
    """Plays an exact FFmpeg Quick Preview video clip with transport & scrub controls."""

    def __init__(
        self,
        video_path: Path,
        *,
        summary_text: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._video_path = video_path
        self._seeking = False

        self.setWindowTitle(f"Xem trước WYSIWYG — {video_path.name}")
        self.resize(900, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        if summary_text:
            badge = QLabel(summary_text)
            badge.setProperty("pill", "ok")
            layout.addWidget(badge)

        self._video_widget = QVideoWidget(self)
        self._video_widget.setMinimumHeight(420)
        layout.addWidget(self._video_widget, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 1000)
        self._slider.sliderPressed.connect(self._on_slider_pressed)
        self._slider.sliderReleased.connect(self._on_slider_released)
        layout.addWidget(self._slider)

        controls = QHBoxLayout()
        controls.setSpacing(8)

        self._play_btn = QPushButton("⏸ Tạm dừng")
        self._play_btn.setProperty("primary", True)
        self._play_btn.clicked.connect(self._toggle_play)
        controls.addWidget(self._play_btn)

        self._time_label = QLabel("00:00 / 00:00")
        self._time_label.setObjectName("sectionTitle")
        controls.addWidget(self._time_label)
        controls.addStretch()

        open_dir_btn = QPushButton("Mở thư mục file")
        open_dir_btn.clicked.connect(self._open_folder)
        controls.addWidget(open_dir_btn)

        close_btn = QPushButton("Đóng")
        close_btn.clicked.connect(self.accept)
        controls.addWidget(close_btn)
        layout.addLayout(controls)

        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(0.95)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.setVideoOutput(self._video_widget)
        self._player.positionChanged.connect(self._on_position_changed)
        self._player.durationChanged.connect(self._on_duration_changed)

        if video_path.is_file():
            self._player.setSource(QUrl.fromLocalFile(str(video_path.resolve())))
            self._player.play()

    def _toggle_play(self) -> None:
        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
            self._play_btn.setText("▶ Phát tiếp")
        else:
            self._player.play()
            self._play_btn.setText("⏸ Tạm dừng")

    def _on_duration_changed(self, duration_ms: int) -> None:
        self._slider.setRange(0, max(1, duration_ms))
        self._time_label.setText(f"{_fmt_ms(self._player.position())} / {_fmt_ms(duration_ms)}")

    def _on_position_changed(self, pos_ms: int) -> None:
        if not self._seeking:
            self._slider.setValue(pos_ms)
        self._time_label.setText(f"{_fmt_ms(pos_ms)} / {_fmt_ms(self._player.duration())}")

    def _on_slider_pressed(self) -> None:
        self._seeking = True

    def _on_slider_released(self) -> None:
        self._seeking = False
        self._player.setPosition(self._slider.value())

    def _open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._video_path.parent.resolve())))

    def closeEvent(self, event: QCloseEvent) -> None:
        self._player.stop()
        super().closeEvent(event)


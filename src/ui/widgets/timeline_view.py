"""Multi-track drag-and-drop Timeline (V1 Video, OV Overlay, A1 Voice Waveform, A2 BGM, S1 Sub)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QLineF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QStyleOptionGraphicsItem,
    QWidget,
)

from src.core.models import Project

logger = logging.getLogger("audio_story_studio.ui.timeline_view")

TRACK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("video", "V1 · Video / Ảnh nền", "#2563EB"),
    ("overlay", "OV · Logo / Watermark", "#9333EA"),
    ("voice", "A1 · Giọng đọc TTS", "#059669"),
    ("bgm", "A2 · Nhạc nền BGM", "#0D9488"),
    ("subtitle", "S1 · Phụ đề SRT/ASS", "#D97706"),
)

HEADER_WIDTH = 152.0
RULER_HEIGHT = 28.0
TRACK_HEIGHT = 44.0
TRACK_GAP = 4.0
_EDGE_GRAB_PX = 8.0


def compute_waveform_peaks(wav_path: Path, *, num_buckets: int = 400) -> list[float]:
    """Downsample a WAV file into normalized [0..1] amplitude peaks for fast timeline rendering."""
    if not wav_path.is_file():
        return []
    try:
        data, _sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    except Exception as exc:
        logger.warning("Could not read waveform from %s: %s", wav_path.name, exc)
        return []
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    if len(arr) == 0:
        return []
    buckets = min(max(16, num_buckets), len(arr))
    edges = np.linspace(0, len(arr), buckets + 1, dtype=np.int64)
    peaks: list[float] = []
    for i in range(buckets):
        segment = arr[edges[i] : edges[i + 1]]
        peak = float(np.max(np.abs(segment))) if len(segment) else 0.0
        peaks.append(min(1.0, peak))
    max_p = max(peaks) if peaks else 1.0
    if max_p > 1e-4:
        peaks = [round(p / max_p, 3) for p in peaks]
    return peaks


class TimelineClipItem(QGraphicsObject):
    """Interactive timeline clip block supporting selection, horizontal drag, and edge trimming."""

    clip_selected = Signal(str, str)  # (track_kind, item_id)
    clip_range_committed = Signal(str, str, int, int, int, int)  # (track, id, old_s, old_e, new_s, new_e)

    def __init__(
        self,
        *,
        track_kind: str,
        item_id: str,
        label: str,
        start_ms: int,
        end_ms: int,
        y_top: float,
        height: float,
        color_hex: str,
        px_per_sec: float,
        editable: bool = True,
    ) -> None:
        super().__init__()
        self.track_kind = track_kind
        self.item_id = item_id
        self._label = label
        self._start_ms = max(0, start_ms)
        self._end_ms = max(self._start_ms + 200, end_ms)
        self._y_top = y_top
        self._height = height
        self._color = QColor(color_hex)
        self._px_per_sec = px_per_sec
        self._editable = editable

        self._drag_mode: str | None = None
        self._drag_start_x = 0.0
        self._orig_start_ms = self._start_ms
        self._orig_end_ms = self._end_ms

        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setPos(HEADER_WIDTH + self._ms_to_px(self._start_ms), y_top)
        self.setZValue(10.0)

    def _ms_to_px(self, ms: int) -> float:
        return (ms / 1000.0) * self._px_per_sec

    def _px_to_ms(self, px: float) -> int:
        return int(round((px / max(1.0, self._px_per_sec)) * 1000.0))

    def _clip_width(self) -> float:
        return max(12.0, self._ms_to_px(self._end_ms - self._start_ms))

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, self._clip_width(), self._height)

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: QWidget | None = None,
    ) -> None:
        rect = self.boundingRect().adjusted(0.5, 2.0, -0.5, -2.0)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fill = QColor(self._color)
        fill.setAlpha(185 if self.isSelected() else 130)
        border = QColor("#FFFFFF") if self.isSelected() else self._color.lighter(135)
        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border, 2.0 if self.isSelected() else 1.0))
        painter.drawRoundedRect(rect, 5.0, 5.0)

        painter.setPen(QColor("#F8FAFC"))
        font = QFont("Segoe UI")
        font.setPointSize(8)
        font.setBold(self.isSelected())
        painter.setFont(font)
        text_rect = rect.adjusted(6.0, 0.0, -6.0, 0.0)
        elided = painter.fontMetrics().elidedText(
            self._label, Qt.TextElideMode.ElideRight, int(max(10.0, text_rect.width()))
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSelected(True)
            self.clip_selected.emit(self.track_kind, self.item_id)
            if self._editable:
                local_x = event.pos().x()
                w = self._clip_width()
                if local_x <= _EDGE_GRAB_PX:
                    self._drag_mode = "trim_left"
                elif local_x >= w - _EDGE_GRAB_PX:
                    self._drag_mode = "trim_right"
                else:
                    self._drag_mode = "move"
                self._drag_start_x = event.scenePos().x()
                self._orig_start_ms = self._start_ms
                self._orig_end_ms = self._end_ms
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode is None:
            super().mouseMoveEvent(event)
            return

        delta_ms = self._px_to_ms(event.scenePos().x() - self._drag_start_x)
        dur = self._orig_end_ms - self._orig_start_ms

        self.prepareGeometryChange()
        if self._drag_mode == "move":
            self._start_ms = max(0, self._orig_start_ms + delta_ms)
            self._end_ms = self._start_ms + dur
        elif self._drag_mode == "trim_left":
            self._start_ms = max(0, min(self._orig_end_ms - 250, self._orig_start_ms + delta_ms))
        elif self._drag_mode == "trim_right":
            self._end_ms = max(self._orig_start_ms + 250, self._orig_end_ms + delta_ms)

        self.setPos(HEADER_WIDTH + self._ms_to_px(self._start_ms), self._y_top)
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            if (self._start_ms, self._end_ms) != (self._orig_start_ms, self._orig_end_ms):
                self.clip_range_committed.emit(
                    self.track_kind,
                    self.item_id,
                    self._orig_start_ms,
                    self._orig_end_ms,
                    self._start_ms,
                    self._end_ms,
                )
            event.accept()
            return
        super().mouseReleaseEvent(event)


class TimelineView(QGraphicsView):
    """5-track timeline with waveform preview, playhead scrubbing, zooming, and drag-and-drop."""

    playhead_changed = Signal(int)  # ms
    item_selected = Signal(str, str)  # (track_kind, item_id)
    clip_range_committed = Signal(str, str, int, int, int, int)
    file_dropped_on_track = Signal(str, str, int)  # (track_kind, local_path, drop_ms)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setBackgroundBrush(QBrush(QColor("#0F1218")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAcceptDrops(True)

        self._project: Project | None = None
        self._project_dir: Path | None = None
        self._px_per_sec = 24.0
        self._playhead_ms = 0
        self._scrubbing = False
        self._playhead_line: QGraphicsLineItem | None = None
        self._waveform_peaks: list[float] = []
        self._waveform_path_cached: Path | None = None

    @property
    def px_per_sec(self) -> float:
        return self._px_per_sec

    def set_zoom(self, px_per_sec: float) -> None:
        self._px_per_sec = max(5.0, min(160.0, float(px_per_sec)))
        self.rebuild()

    def zoom_in(self) -> None:
        self.set_zoom(self._px_per_sec * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._px_per_sec / 1.25)

    def set_playhead_ms(self, ms: int) -> None:
        self._playhead_ms = max(0, int(ms))
        if self._playhead_line is not None:
            x = HEADER_WIDTH + (self._playhead_ms / 1000.0) * self._px_per_sec
            total_h = RULER_HEIGHT + len(TRACK_SPECS) * (TRACK_HEIGHT + TRACK_GAP)
            self._playhead_line.setLine(QLineF(x, 0.0, x, total_h))

    def load_project(self, project: Project | None, project_dir: Path | None) -> None:
        self._project = project
        self._project_dir = project_dir
        self._refresh_waveform_cache()
        self.rebuild()

    def _refresh_waveform_cache(self) -> None:
        if self._project_dir is None:
            self._waveform_peaks = []
            self._waveform_path_cached = None
            return
        narration = self._project_dir / "work" / "narration.wav"
        if narration.is_file():
            if self._waveform_path_cached != narration or not self._waveform_peaks:
                self._waveform_peaks = compute_waveform_peaks(narration, num_buckets=450)
                self._waveform_path_cached = narration
        else:
            self._waveform_peaks = []
            self._waveform_path_cached = None

    def _total_duration_ms(self) -> int:
        if self._project is None:
            return 30_000
        dur = max(15_000, self._project.timeline.duration_ms)
        for clip in self._project.timeline.video_clips:
            dur = max(dur, clip.end_ms)
        for ov in self._project.timeline.overlays:
            dur = max(dur, ov.end_ms)
        for cue in self._project.subtitle_config.cues:
            dur = max(dur, cue.end_ms)
        return dur

    def _track_y(self, track_index: int) -> float:
        return RULER_HEIGHT + track_index * (TRACK_HEIGHT + TRACK_GAP)

    def _track_kind_at_y(self, scene_y: float) -> str:
        rel = scene_y - RULER_HEIGHT
        if rel < 0:
            return "video"
        idx = int(rel // (TRACK_HEIGHT + TRACK_GAP))
        idx = max(0, min(len(TRACK_SPECS) - 1, idx))
        return TRACK_SPECS[idx][0]

    def rebuild(self) -> None:
        self._scene.clear()
        self._playhead_line = None

        total_ms = self._total_duration_ms()
        content_w = max(900.0, (total_ms / 1000.0) * self._px_per_sec + 120.0)
        scene_w = HEADER_WIDTH + content_w
        scene_h = RULER_HEIGHT + len(TRACK_SPECS) * (TRACK_HEIGHT + TRACK_GAP) + 8.0
        self._scene.setSceneRect(0.0, 0.0, scene_w, scene_h)

        # Ruler bar background & time ticks
        self._scene.addRect(
            0.0, 0.0, scene_w, RULER_HEIGHT, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#161B26"))
        )
        step_sec = 1 if self._px_per_sec >= 60 else (5 if self._px_per_sec >= 15 else 10)
        max_sec = int(total_ms // 1000) + step_sec
        tick_pen = QPen(QColor("#334155"), 1.0)
        label_font = QFont("Segoe UI")
        label_font.setPointSize(8)
        for sec in range(0, max_sec + 1, step_sec):
            x = HEADER_WIDTH + sec * self._px_per_sec
            self._scene.addLine(x, RULER_HEIGHT - 8.0, x, RULER_HEIGHT, tick_pen)
            mins, secs = divmod(sec, 60)
            txt = self._scene.addText(f"{mins:02d}:{secs:02d}", label_font)
            txt.setDefaultTextColor(QColor("#94A3B8"))
            txt.setPos(x + 2.0, 3.0)

        # Track lane backgrounds + left header labels
        header_font = QFont("Segoe UI")
        header_font.setPointSize(8)
        header_font.setBold(True)
        for idx, (_kind, label, accent) in enumerate(TRACK_SPECS):
            y = self._track_y(idx)
            lane_bg = QColor("#121620") if idx % 2 == 0 else QColor("#151A26")
            self._scene.addRect(
                HEADER_WIDTH,
                y,
                content_w,
                TRACK_HEIGHT,
                QPen(QColor("#1F2636"), 1.0),
                QBrush(lane_bg),
            )
            self._scene.addRect(
                0.0,
                y,
                HEADER_WIDTH,
                TRACK_HEIGHT,
                QPen(QColor("#222A3A"), 1.0),
                QBrush(QColor("#171C28")),
            )
            self._scene.addRect(
                0.0, y, 4.0, TRACK_HEIGHT, QPen(Qt.PenStyle.NoPen), QBrush(QColor(accent))
            )
            hdr = self._scene.addText(label, header_font)
            hdr.setDefaultTextColor(QColor("#CBD5E1"))
            hdr.setPos(10.0, y + 11.0)

        if self._project is not None:
            self._populate_project_tracks(total_ms)

        # Playhead vertical cursor
        px = HEADER_WIDTH + (self._playhead_ms / 1000.0) * self._px_per_sec
        self._playhead_line = self._scene.addLine(
            px, 0.0, px, scene_h, QPen(QColor("#EF4444"), 2.0)
        )
        self._playhead_line.setZValue(100.0)

    def _populate_project_tracks(self, total_ms: int) -> None:
        assert self._project is not None
        proj = self._project

        # Track 0: V1 Video / Background clips
        y_v = self._track_y(0)
        for clip in proj.timeline.video_clips:
            end_ms = clip.end_ms if clip.end_ms > clip.start_ms else total_ms
            name = Path(clip.source_path).name
            if clip.loop_to_fill:
                name += " (Loop)"
            item = TimelineClipItem(
                track_kind="video",
                item_id=clip.id,
                label=name,
                start_ms=clip.start_ms,
                end_ms=end_ms,
                y_top=y_v,
                height=TRACK_HEIGHT,
                color_hex="#2563EB",
                px_per_sec=self._px_per_sec,
            )
            item.clip_selected.connect(self.item_selected.emit)
            item.clip_range_committed.connect(self.clip_range_committed.emit)
            self._scene.addItem(item)

        # Track 1: OV Overlays (Logo / Watermark / Text)
        y_ov = self._track_y(1)
        for ov in proj.timeline.overlays:
            start_ms = 0 if ov.pin_full_duration else ov.start_ms
            end_ms = total_ms if (ov.pin_full_duration or ov.end_ms <= start_ms) else ov.end_ms
            lbl = (
                Path(ov.source_path).name
                if ov.kind == "image" and ov.source_path
                else (ov.text or "Text Overlay")
            )
            item = TimelineClipItem(
                track_kind="overlay",
                item_id=ov.id,
                label=lbl,
                start_ms=start_ms,
                end_ms=end_ms,
                y_top=y_ov,
                height=TRACK_HEIGHT,
                color_hex="#9333EA",
                px_per_sec=self._px_per_sec,
            )
            item.clip_selected.connect(self.item_selected.emit)
            item.clip_range_committed.connect(self.clip_range_committed.emit)
            self._scene.addItem(item)

        # Track 2: A1 TTS Narration Waveform + Segment markers
        y_a1 = self._track_y(2)
        narr_dur = proj.timeline.duration_ms
        if narr_dur > 0:
            narr_w = max(12.0, (narr_dur / 1000.0) * self._px_per_sec)
            self._scene.addRect(
                HEADER_WIDTH,
                y_a1 + 3.0,
                narr_w,
                TRACK_HEIGHT - 6.0,
                QPen(QColor("#10B981"), 1.0),
                QBrush(QColor(16, 185, 129, 45)),
            )
            if self._waveform_peaks:
                path = QPainterPath()
                mid_y = y_a1 + TRACK_HEIGHT / 2.0
                max_amp = (TRACK_HEIGHT - 12.0) / 2.0
                step_x = narr_w / max(1, len(self._waveform_peaks))
                for idx_p, peak in enumerate(self._waveform_peaks):
                    x = HEADER_WIDTH + idx_p * step_x
                    amp = max(1.0, peak * max_amp)
                    path.moveTo(x, mid_y - amp)
                    path.lineTo(x, mid_y + amp)
                wf_item = QGraphicsPathItem(path)
                wf_item.setPen(QPen(QColor("#34D399"), 1.2))
                wf_item.setZValue(5.0)
                self._scene.addItem(wf_item)

        # Track 3: A2 BGM clips
        y_a2 = self._track_y(3)
        for bgm in proj.timeline.bgm_clips:
            end_ms = bgm.end_ms if bgm.end_ms > bgm.start_ms else total_ms
            name = Path(bgm.source_path).name
            if bgm.auto_ducking:
                name += " [Auto-Duck]"
            item = TimelineClipItem(
                track_kind="bgm",
                item_id=bgm.id,
                label=name,
                start_ms=bgm.start_ms,
                end_ms=end_ms,
                y_top=y_a2,
                height=TRACK_HEIGHT,
                color_hex="#0D9488",
                px_per_sec=self._px_per_sec,
            )
            item.clip_selected.connect(self.item_selected.emit)
            item.clip_range_committed.connect(self.clip_range_committed.emit)
            self._scene.addItem(item)

        # Track 4: S1 Subtitle cues
        y_s = self._track_y(4)
        for cue in proj.subtitle_config.cues:
            item = TimelineClipItem(
                track_kind="subtitle",
                item_id=str(cue.index),
                label=cue.text,
                start_ms=cue.start_ms,
                end_ms=cue.end_ms,
                y_top=y_s,
                height=TRACK_HEIGHT,
                color_hex="#D97706",
                px_per_sec=self._px_per_sec,
                editable=False,
            )
            item.clip_selected.connect(self.item_selected.emit)
            self._scene.addItem(item)

    # ------------------------------------------------------------------
    # Mouse scrubbing, Ctrl+Wheel zoom, and Drag-and-Drop
    # ------------------------------------------------------------------

    def _scene_x_to_ms(self, scene_x: float) -> int:
        rel_x = max(0.0, scene_x - HEADER_WIDTH)
        return int(round((rel_x / max(1.0, self._px_per_sec)) * 1000.0))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        scene_pt = self.mapToScene(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and (
            scene_pt.y() <= RULER_HEIGHT or self.itemAt(event.position().toPoint()) is None
        ):
            self._scrubbing = True
            ms = self._scene_x_to_ms(scene_pt.x())
            self.set_playhead_ms(ms)
            self.playhead_changed.emit(ms)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._scrubbing:
            scene_pt = self.mapToScene(event.position().toPoint())
            ms = self._scene_x_to_ms(scene_pt.x())
            self.set_playhead_ms(ms)
            self.playhead_changed.emit(ms)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._scrubbing:
            self._scrubbing = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.angleDelta().y() > 0:
                self.zoom_in()
            else:
                self.zoom_out()
            event.accept()
            return
        super().wheelEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls() or mime.hasFormat("application/x-ast-media-path"):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        mime = event.mimeData()
        if mime.hasUrls() or mime.hasFormat("application/x-ast-media-path"):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        paths: list[str] = []
        if mime.hasFormat("application/x-ast-media-path"):
            raw = bytes(mime.data("application/x-ast-media-path")).decode("utf-8", errors="ignore")
            if raw.strip():
                paths.append(raw.strip())
        elif mime.hasUrls():
            for url in mime.urls():
                local = url.toLocalFile()
                if local:
                    paths.append(local)

        if not paths:
            super().dropEvent(event)
            return

        scene_pt = self.mapToScene(event.position().toPoint())
        track_kind = self._track_kind_at_y(scene_pt.y())
        drop_ms = self._scene_x_to_ms(scene_pt.x())
        for local_path in paths:
            self.file_dropped_on_track.emit(track_kind, local_path, drop_ms)
        event.acceptProposedAction()


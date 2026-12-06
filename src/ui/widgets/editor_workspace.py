"""Tab 3 workspace: Drag-and-drop Canvas, Inspector, Media Bin, 5-Track Timeline, QUndoStack & Quick Preview."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QMimeData, QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDrag, QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.app.container import AppContainer
from src.core.models import BgmClip, OverlayItem, VideoClip
from src.ui.widgets.canvas_view import (
    AUDIO_EXTENSIONS,
    VIDEO_EXTENSIONS,
    CanvasView,
)
from src.ui.widgets.preview_dialog import PreviewDialog
from src.ui.widgets.timeline_view import TimelineView
from src.video.coords import NormalizedRect
from src.video.encoder import RenderCancelledError, RenderProgress, RenderResult
from src.video.preview import render_quick_preview
from src.video.prober import IMAGE_EXTENSIONS


def _fmt_time(ms: int) -> str:
    secs_total = max(0, int(ms // 1000))
    mins, secs = divmod(secs_total, 60)
    return f"{mins:02d}:{secs:02d}"


# ------------------------------------------------------------------
# Undo / Redo Commands (QUndoStack)
# ------------------------------------------------------------------


class _MoveResizeOverlayCommand(QUndoCommand):
    def __init__(
        self,
        workspace: EditorWorkspace,
        overlay_id: str,
        old_rect: NormalizedRect,
        new_rect: NormalizedRect,
    ) -> None:
        super().__init__(f"Di chuyển / đổi cỡ lớp phủ {overlay_id}")
        self._ws = workspace
        self._id = overlay_id
        self._old = old_rect
        self._new = new_rect

    def _apply(self, rect: NormalizedRect) -> None:
        ov = self._ws._find_overlay(self._id)
        if ov is None:
            return
        ov.x = rect.x
        ov.y = rect.y
        ov.w = rect.w
        ov.h = rect.h
        self._ws._refresh_after_mutation(select_kind="overlay", select_id=self._id)

    def redo(self) -> None:
        self._apply(self._new)

    def undo(self) -> None:
        self._apply(self._old)


class _MoveSubtitleYCommand(QUndoCommand):
    def __init__(self, workspace: EditorWorkspace, old_y: float, new_y: float) -> None:
        super().__init__("Đổi vị trí dọc phụ đề")
        self._ws = workspace
        self._old_y = old_y
        self._new_y = new_y

    def _apply(self, ratio: float) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        project.subtitle_config.position_y_ratio = ratio
        self._ws._refresh_after_mutation()

    def redo(self) -> None:
        self._apply(self._new_y)

    def undo(self) -> None:
        self._apply(self._old_y)


class _AddOverlayCommand(QUndoCommand):
    def __init__(self, workspace: EditorWorkspace, overlay: OverlayItem) -> None:
        super().__init__("Thêm lớp phủ")
        self._ws = workspace
        self._overlay = overlay

    def redo(self) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        if self._ws._find_overlay(self._overlay.id) is None:
            project.timeline.overlays.append(self._overlay)
        self._ws._refresh_after_mutation(select_kind="overlay", select_id=self._overlay.id)

    def undo(self) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        project.timeline.overlays = [
            o for o in project.timeline.overlays if o.id != self._overlay.id
        ]
        self._ws._refresh_after_mutation()


class _RemoveOverlayCommand(QUndoCommand):
    def __init__(self, workspace: EditorWorkspace, overlay: OverlayItem) -> None:
        super().__init__("Xóa lớp phủ")
        self._ws = workspace
        self._overlay = overlay

    def redo(self) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        project.timeline.overlays = [
            o for o in project.timeline.overlays if o.id != self._overlay.id
        ]
        self._ws._refresh_after_mutation()

    def undo(self) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        if self._ws._find_overlay(self._overlay.id) is None:
            project.timeline.overlays.append(self._overlay)
        self._ws._refresh_after_mutation(select_kind="overlay", select_id=self._overlay.id)


class _ClipRangeCommand(QUndoCommand):
    def __init__(
        self,
        workspace: EditorWorkspace,
        track_kind: str,
        item_id: str,
        old_start: int,
        old_end: int,
        new_start: int,
        new_end: int,
    ) -> None:
        super().__init__(f"Chỉnh thời lượng {track_kind}")
        self._ws = workspace
        self._kind = track_kind
        self._id = item_id
        self._old = (old_start, old_end)
        self._new = (new_start, new_end)

    def _apply(self, start_ms: int, end_ms: int) -> None:
        project = self._ws._container.current_project
        if project is None:
            return
        if self._kind == "video":
            clip = next((c for c in project.timeline.video_clips if c.id == self._id), None)
            if clip:
                clip.start_ms = start_ms
                clip.end_ms = end_ms
                clip.loop_to_fill = False
        elif self._kind == "overlay":
            ov = self._ws._find_overlay(self._id)
            if ov:
                ov.pin_full_duration = False
                ov.start_ms = start_ms
                ov.end_ms = end_ms
        elif self._kind == "bgm":
            bgm = next((b for b in project.timeline.bgm_clips if b.id == self._id), None)
            if bgm:
                bgm.start_ms = start_ms
                bgm.end_ms = end_ms
        self._ws._refresh_after_mutation(select_kind=self._kind, select_id=self._id)

    def redo(self) -> None:
        self._apply(*self._new)

    def undo(self) -> None:
        self._apply(*self._old)


# ------------------------------------------------------------------
# Draggable Media Bin & Async Quick Preview Worker
# ------------------------------------------------------------------


class MediaBinListWidget(QListWidget):
    """Project media asset list supporting drag-out onto Canvas or Timeline tracks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDragEnabled(True)

    def startDrag(self, _supported_actions: Qt.DropAction) -> None:
        item = self.currentItem()
        if item is None:
            return
        asset_path = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not asset_path:
            return
        mime = QMimeData()
        mime.setData("application/x-ast-media-path", asset_path.encode("utf-8"))
        mime.setUrls([QUrl.fromLocalFile(asset_path)])
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class _PreviewSignals(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)
    cancelled = Signal()


class _QuickPreviewRunnable(QRunnable):
    def __init__(
        self,
        fn: Callable[[Callable[[RenderProgress], None], Callable[[], bool]], RenderResult],
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._fn = fn
        self._cancel_event = cancel_event
        self.signals = _PreviewSignals()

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


class EditorWorkspace(QWidget):
    """Complete Tab 3 Drag-and-Drop Video & Watermark Editor with Live & FFmpeg Quick Preview."""

    project_modified = Signal()
    status_message = Signal(str)

    def __init__(self, container: AppContainer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._container = container
        self.undo_stack = QUndoStack(self)
        self._syncing_inspector = False
        self._selected_kind: str | None = None
        self._selected_id: str | None = None
        self._playhead_ms = 0
        self._is_playing = False
        self._preview_running = False
        self._preview_cancel = threading.Event()
        self._preview_worker: _QuickPreviewRunnable | None = None

        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(0.95)
        self._audio_player = QMediaPlayer(self)
        self._audio_player.setAudioOutput(self._audio_output)

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(40)  # 25fps live canvas sync
        self._play_timer.timeout.connect(self._on_playback_tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        root.addWidget(self._build_toolbar())

        main_vsplit = QSplitter(Qt.Orientation.Vertical)

        # Upper region: Canvas + Transport on left, Inspector on right
        upper_hsplit = QSplitter(Qt.Orientation.Horizontal)
        upper_hsplit.addWidget(self._build_canvas_panel())
        upper_hsplit.addWidget(self._build_inspector_panel())
        upper_hsplit.setSizes([720, 320])
        main_vsplit.addWidget(upper_hsplit)

        # Lower region: Media Bin on left, Multi-Track Timeline on right
        lower_hsplit = QSplitter(Qt.Orientation.Horizontal)
        lower_hsplit.addWidget(self._build_media_bin_panel())
        lower_hsplit.addWidget(self._build_timeline_panel())
        lower_hsplit.setSizes([230, 810])
        main_vsplit.addWidget(lower_hsplit)

        main_vsplit.setSizes([410, 270])
        root.addWidget(main_vsplit, 1)

        # Keyboard shortcuts for Undo / Redo / Play-Pause
        QShortcut(QKeySequence.StandardKey.Undo, self).activated.connect(self.undo_stack.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self).activated.connect(self.undo_stack.redo)

        self.load_from_project()

    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("workspaceCard")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        self._undo_btn = QPushButton("↶ Undo")
        self._undo_btn.clicked.connect(self.undo_stack.undo)
        self._redo_btn = QPushButton("↷ Redo")
        self._redo_btn.clicked.connect(self.undo_stack.redo)
        layout.addWidget(self._undo_btn)
        layout.addWidget(self._redo_btn)

        add_bg_btn = QPushButton("+ Video/Ảnh nền")
        add_bg_btn.clicked.connect(self.prompt_add_background)
        add_logo_btn = QPushButton("+ Logo/Watermark")
        add_logo_btn.clicked.connect(self.prompt_add_logo_overlay)
        add_text_btn = QPushButton("+ Chữ tiêu đề")
        add_text_btn.clicked.connect(self.add_text_overlay)
        add_bgm_btn = QPushButton("+ Nhạc nền BGM")
        add_bgm_btn.clicked.connect(self.prompt_add_bgm)

        layout.addWidget(add_bg_btn)
        layout.addWidget(add_logo_btn)
        layout.addWidget(add_text_btn)
        layout.addWidget(add_bgm_btn)

        self._safe_zone_chk = QCheckBox("Safe Zone")
        self._safe_zone_chk.setChecked(True)
        self._safe_zone_chk.toggled.connect(lambda on: self.canvas_view.set_show_safe_zone(on))
        layout.addWidget(self._safe_zone_chk)

        layout.addStretch()

        self._preview_progress = QProgressBar()
        self._preview_progress.setRange(0, 100)
        self._preview_progress.setValue(0)
        self._preview_progress.setFixedWidth(110)
        self._preview_progress.setVisible(False)
        layout.addWidget(self._preview_progress)

        self._quick_preview_btn = QPushButton("▶ Xem Quick Preview (15s FFmpeg)")
        self._quick_preview_btn.setProperty("primary", True)
        self._quick_preview_btn.clicked.connect(self.run_quick_preview)
        layout.addWidget(self._quick_preview_btn)

        return bar

    def _build_canvas_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("workspaceCard")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.canvas_view = CanvasView(self)
        self.canvas_view.overlay_selected.connect(self._on_canvas_overlay_selected)
        self.canvas_view.overlay_geometry_committed.connect(self._on_overlay_geometry_committed)
        self.canvas_view.subtitle_y_committed.connect(self._on_subtitle_y_committed)
        self.canvas_view.file_dropped.connect(self._on_canvas_file_dropped)
        layout.addWidget(self.canvas_view, 1)

        transport = QHBoxLayout()
        transport.setSpacing(8)
        rewind_btn = QPushButton("⏮ 00:00")
        rewind_btn.clicked.connect(lambda: self.seek_playhead(0))
        self._play_btn = QPushButton("▶ Play Preview")
        self._play_btn.clicked.connect(self.toggle_live_playback)
        self._time_label = QLabel("00:00 / 00:00")
        self._time_label.setObjectName("sectionTitle")
        hint = QLabel("Kéo thả ảnh/video vào Canvas · Giữ Shift để giữ tỉ lệ khi resize")
        hint.setObjectName("projectPathLabel")
        transport.addWidget(rewind_btn)
        transport.addWidget(self._play_btn)
        transport.addWidget(self._time_label)
        transport.addStretch()
        transport.addWidget(hint)
        layout.addLayout(transport)
        return panel

    def _build_inspector_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(6)

        title = QLabel("Thuộc tính đối tượng (Inspector)")
        title.setObjectName("sectionTitle")
        outer.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._inspector_stack = QStackedWidget()
        self._inspector_stack.addWidget(self._build_empty_inspector())
        self._inspector_stack.addWidget(self._build_overlay_inspector())
        self._inspector_stack.addWidget(self._build_video_inspector())
        self._inspector_stack.addWidget(self._build_bgm_inspector())

        scroll.setWidget(self._inspector_stack)
        outer.addWidget(scroll, 1)
        return card

    def _build_empty_inspector(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        lbl = QLabel(
            "Chọn một Logo/Watermark, Chữ tiêu đề, Video nền hoặc BGM trên Canvas / Timeline "
            "để chỉnh vị trí, độ mờ, xoay, khung giờ và Auto-Ducking."
        )
        lbl.setWordWrap(True)
        lbl.setObjectName("workspaceSubheading")
        layout.addWidget(lbl)
        layout.addStretch()
        return w

    def _build_overlay_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(8)

        self._ov_x_spin = QDoubleSpinBox()
        self._ov_x_spin.setRange(0.0, 100.0)
        self._ov_x_spin.setSuffix("%")
        self._ov_x_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_y_spin = QDoubleSpinBox()
        self._ov_y_spin.setRange(0.0, 100.0)
        self._ov_y_spin.setSuffix("%")
        self._ov_y_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_w_spin = QDoubleSpinBox()
        self._ov_w_spin.setRange(1.0, 100.0)
        self._ov_w_spin.setSuffix("%")
        self._ov_w_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_h_spin = QDoubleSpinBox()
        self._ov_h_spin.setRange(1.0, 100.0)
        self._ov_h_spin.setSuffix("%")
        self._ov_h_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_opacity_spin = QSpinBox()
        self._ov_opacity_spin.setRange(0, 100)
        self._ov_opacity_spin.setSuffix("%")
        self._ov_opacity_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_rot_spin = QDoubleSpinBox()
        self._ov_rot_spin.setRange(-360.0, 360.0)
        self._ov_rot_spin.setSuffix("°")
        self._ov_rot_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_z_spin = QSpinBox()
        self._ov_z_spin.setRange(1, 500)
        self._ov_z_spin.valueChanged.connect(self._on_overlay_inspector_changed)

        self._ov_pin_chk = QCheckBox("Hiện toàn bộ video")
        self._ov_pin_chk.toggled.connect(self._on_overlay_inspector_changed)

        self._ov_text_edit = QLineEdit()
        self._ov_text_edit.setPlaceholderText("Nội dung chữ (nếu là Text Banner)")
        self._ov_text_edit.editingFinished.connect(self._on_overlay_inspector_changed)

        self._ov_color_edit = QLineEdit("#FFFFFF")
        self._ov_color_edit.editingFinished.connect(self._on_overlay_inspector_changed)

        del_btn = QPushButton("Xóa lớp phủ này")
        del_btn.setProperty("danger", True)
        del_btn.clicked.connect(self.delete_selected_item)

        form.addRow("Vị trí X:", self._ov_x_spin)
        form.addRow("Vị trí Y:", self._ov_y_spin)
        form.addRow("Rộng W:", self._ov_w_spin)
        form.addRow("Cao H:", self._ov_h_spin)
        form.addRow("Độ mờ:", self._ov_opacity_spin)
        form.addRow("Xoay:", self._ov_rot_spin)
        form.addRow("Thứ tự Z:", self._ov_z_spin)
        form.addRow("Hiển thị:", self._ov_pin_chk)
        form.addRow("Nội dung chữ:", self._ov_text_edit)
        form.addRow("Màu chữ:", self._ov_color_edit)
        form.addRow(del_btn)
        return w

    def _build_video_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(8)

        self._vid_fit_combo = QComboBox()
        self._vid_fit_combo.addItem("Cover (Phủ kín khung)", "cover")
        self._vid_fit_combo.addItem("Contain Blur (Nền mờ kiểu TikTok/Shorts)", "contain_blur")
        self._vid_fit_combo.addItem("Contain Black (Viền đen giữ nguyên)", "contain_black")
        self._vid_fit_combo.currentIndexChanged.connect(self._on_video_inspector_changed)

        self._vid_loop_chk = QCheckBox("Tự lặp kín thời lượng truyện")
        self._vid_loop_chk.toggled.connect(self._on_video_inspector_changed)

        self._vid_kb_chk = QCheckBox("Hiệu ứng Ken Burns (zoom nhẹ cho ảnh)")
        self._vid_kb_chk.toggled.connect(self._on_video_inspector_changed)

        del_btn = QPushButton("Xóa clip nền này")
        del_btn.setProperty("danger", True)
        del_btn.clicked.connect(self.delete_selected_item)

        form.addRow("Khớp khung hình:", self._vid_fit_combo)
        form.addRow("Lặp nền:", self._vid_loop_chk)
        form.addRow("Ảnh tĩnh:", self._vid_kb_chk)
        form.addRow(del_btn)
        return w

    def _build_bgm_inspector(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(8)

        self._bgm_vol_spin = QSpinBox()
        self._bgm_vol_spin.setRange(0, 150)
        self._bgm_vol_spin.setSuffix("%")
        self._bgm_vol_spin.valueChanged.connect(self._on_bgm_inspector_changed)

        self._bgm_fade_in_spin = QSpinBox()
        self._bgm_fade_in_spin.setRange(0, 15000)
        self._bgm_fade_in_spin.setSingleStep(500)
        self._bgm_fade_in_spin.setSuffix(" ms")
        self._bgm_fade_in_spin.valueChanged.connect(self._on_bgm_inspector_changed)

        self._bgm_fade_out_spin = QSpinBox()
        self._bgm_fade_out_spin.setRange(0, 15000)
        self._bgm_fade_out_spin.setSingleStep(500)
        self._bgm_fade_out_spin.setSuffix(" ms")
        self._bgm_fade_out_spin.valueChanged.connect(self._on_bgm_inspector_changed)

        self._bgm_duck_chk = QCheckBox("Auto-Ducking (tự hạ nhạc khi đọc)")
        self._bgm_duck_chk.toggled.connect(self._on_bgm_inspector_changed)

        del_btn = QPushButton("Xóa nhạc nền này")
        del_btn.setProperty("danger", True)
        del_btn.clicked.connect(self.delete_selected_item)

        form.addRow("Âm lượng:", self._bgm_vol_spin)
        form.addRow("Fade In:", self._bgm_fade_in_spin)
        form.addRow("Fade Out:", self._bgm_fade_out_spin)
        form.addRow("Trộn tiếng:", self._bgm_duck_chk)
        form.addRow(del_btn)
        return w

    def _build_media_bin_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        title = QLabel("Media Bin (Kéo thả)")
        title.setObjectName("sectionTitle")
        import_btn = QPushButton("+ Nhập")
        import_btn.clicked.connect(self.prompt_import_media_bin)
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(import_btn)
        layout.addLayout(hdr)

        self._media_bin = MediaBinListWidget(self)
        self._media_bin.itemDoubleClicked.connect(self._on_media_bin_double_clicked)
        layout.addWidget(self._media_bin, 1)
        return card

    def _build_timeline_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("workspaceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        hdr = QHBoxLayout()
        title = QLabel("Timeline 5 Track (V1 · OV · A1 Voice · A2 BGM · S1 Sub)")
        title.setObjectName("sectionTitle")
        split_btn = QPushButton("✂ Tách clip tại Playhead")
        split_btn.clicked.connect(self.split_selected_video_clip)
        del_btn = QPushButton("Xóa mục chọn")
        del_btn.clicked.connect(self.delete_selected_item)
        zoom_out = QPushButton("−")
        zoom_out.setFixedWidth(30)
        zoom_out.clicked.connect(lambda: self.timeline_view.zoom_out())
        zoom_in = QPushButton("+")
        zoom_in.setFixedWidth(30)
        zoom_in.clicked.connect(lambda: self.timeline_view.zoom_in())
        hdr.addWidget(title)
        hdr.addStretch()
        hdr.addWidget(split_btn)
        hdr.addWidget(del_btn)
        hdr.addWidget(zoom_out)
        hdr.addWidget(zoom_in)
        layout.addLayout(hdr)

        self.timeline_view = TimelineView(self)
        self.timeline_view.playhead_changed.connect(self.seek_playhead)
        self.timeline_view.item_selected.connect(self._on_timeline_item_selected)
        self.timeline_view.clip_range_committed.connect(self._on_timeline_clip_range_committed)
        self.timeline_view.file_dropped_on_track.connect(self._on_timeline_file_dropped)
        layout.addWidget(self.timeline_view, 1)
        return card

    # ------------------------------------------------------------------
    # Project sync & Asset management
    # ------------------------------------------------------------------

    def load_from_project(self) -> None:
        self.stop_live_playback()
        self.undo_stack.clear()
        self._selected_kind = None
        self._selected_id = None
        project = self._container.current_project
        project_dir = self._container.current_project_dir

        self.canvas_view.load_project(project, project_dir)
        self.timeline_view.load_project(project, project_dir)
        self._refresh_media_bin()
        self._refresh_inspector()
        self._update_time_label()

    def _refresh_after_mutation(
        self,
        *,
        select_kind: str | None = None,
        select_id: str | None = None,
    ) -> None:
        if select_kind is not None:
            self._selected_kind = select_kind
            self._selected_id = select_id
        self.canvas_view.rebuild_scene()
        self.canvas_view.set_playhead_ms(self._playhead_ms)
        if self._selected_kind == "overlay":
            self.canvas_view.select_overlay(self._selected_id)
        self.timeline_view.rebuild()
        self.timeline_view.set_playhead_ms(self._playhead_ms)
        self._refresh_inspector()
        self.project_modified.emit()

    def _find_overlay(self, overlay_id: str | None) -> OverlayItem | None:
        project = self._container.current_project
        if project is None or not overlay_id:
            return None
        return next((o for o in project.timeline.overlays if o.id == overlay_id), None)

    def _import_into_project_assets(self, source_path: Path) -> str:
        """Copy external file into project_dir/assets/ when project exists, returning relative path."""
        project_dir = self._container.current_project_dir
        if project_dir is None or not source_path.is_file():
            return str(source_path)
        assets_dir = project_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        try:
            rel = source_path.resolve().relative_to(project_dir.resolve())
            return rel.as_posix()
        except ValueError:
            pass
        dest = assets_dir / source_path.name
        if not dest.exists():
            shutil.copy2(source_path, dest)
        return f"assets/{dest.name}"

    def _refresh_media_bin(self) -> None:
        self._media_bin.clear()
        project_dir = self._container.current_project_dir
        if project_dir is None:
            return
        assets_dir = project_dir / "assets"
        if not assets_dir.is_dir():
            return
        for path in sorted(assets_dir.iterdir()):
            if path.is_file():
                item = QListWidgetItem(path.name)
                item.setData(Qt.ItemDataRole.UserRole, str(path.resolve()))
                self._media_bin.addItem(item)

    def prompt_import_media_bin(self) -> None:
        if self._container.current_project_dir is None:
            QMessageBox.warning(self, "Chưa mở dự án", "Hãy tạo hoặc mở dự án trước.")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Nhập Video nền / Ảnh / Logo / Nhạc nền vào dự án",
            str(self._container.base_dir),
            "Media (*.mp4 *.mkv *.mov *.webm *.png *.jpg *.jpeg *.webp *.mp3 *.wav *.flac *.ogg)",
        )
        for raw in files:
            self._import_into_project_assets(Path(raw))
        self._refresh_media_bin()

    def _on_media_bin_double_clicked(self, item: QListWidgetItem) -> None:
        raw = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if raw:
            self._on_canvas_file_dropped(raw, 0.82, 0.05)

    def prompt_add_background(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Video hoặc Ảnh nền",
            str(self._container.base_dir),
            "Video & Images (*.mp4 *.mkv *.mov *.webm *.png *.jpg *.jpeg *.webp)",
        )
        if selected:
            self.add_background_file(Path(selected))

    def prompt_add_logo_overlay(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn Logo / Watermark PNG",
            str(self._container.base_dir),
            "Images (*.png *.webp *.jpg *.jpeg)",
        )
        if selected:
            self.add_image_overlay(Path(selected), x=0.82, y=0.04)

    def prompt_add_bgm(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Nhạc nền BGM",
            str(self._container.base_dir),
            "Audio (*.mp3 *.wav *.flac *.ogg *.m4a)",
        )
        if selected:
            self.add_bgm_file(Path(selected))

    def add_background_file(self, path: Path) -> VideoClip | None:
        project = self._container.current_project
        if project is None:
            return None
        rel = self._import_into_project_assets(path)
        fit_mode = "contain_blur" if project.aspect_ratio == "9:16" else "cover"
        clip = VideoClip(
            source_path=rel,
            start_ms=0,
            end_ms=project.timeline.duration_ms,
            loop_to_fill=True,
            fit_mode=fit_mode,
        )
        project.timeline.video_clips.append(clip)
        self._refresh_media_bin()
        self._refresh_after_mutation(select_kind="video", select_id=clip.id)
        self.status_message.emit(f"Đã thêm nền: {path.name}")
        return clip

    def add_image_overlay(
        self, path: Path, *, x: float = 0.82, y: float = 0.04, w: float = 0.14, h: float = 0.14
    ) -> OverlayItem | None:
        project = self._container.current_project
        if project is None:
            return None
        rel = self._import_into_project_assets(path)
        ov = OverlayItem(
            kind="image",
            source_path=rel,
            x=max(0.0, min(0.95, x)),
            y=max(0.0, min(0.95, y)),
            w=w,
            h=h,
            opacity=0.85,
            pin_full_duration=True,
            z_index=10 + len(project.timeline.overlays),
        )
        self.undo_stack.push(_AddOverlayCommand(self, ov))
        self._refresh_media_bin()
        self.status_message.emit(f"Đã thêm Logo/Watermark: {path.name}")
        return ov

    def add_text_overlay(self, text: str = "Tập 01 — Audio Story") -> OverlayItem | None:
        project = self._container.current_project
        if project is None:
            return None
        ov = OverlayItem(
            kind="text",
            text=text,
            x=0.05,
            y=0.05,
            w=0.45,
            h=0.08,
            opacity=1.0,
            text_color="#FACC15",
            pin_full_duration=True,
            z_index=20 + len(project.timeline.overlays),
        )
        self.undo_stack.push(_AddOverlayCommand(self, ov))
        self.status_message.emit("Đã thêm Chữ tiêu đề (kéo trực tiếp trên Canvas).")
        return ov

    def add_bgm_file(self, path: Path) -> BgmClip | None:
        project = self._container.current_project
        if project is None:
            return None
        rel = self._import_into_project_assets(path)
        bgm = BgmClip(
            source_path=rel,
            start_ms=0,
            end_ms=project.timeline.duration_ms,
            loop_to_fill=True,
            volume=0.18,
            auto_ducking=True,
        )
        project.timeline.bgm_clips.append(bgm)
        self._refresh_media_bin()
        self._refresh_after_mutation(select_kind="bgm", select_id=bgm.id)
        self.status_message.emit(f"Đã thêm Nhạc nền BGM (Auto-Ducking): {path.name}")
        return bgm

    # ------------------------------------------------------------------
    # Drag-and-Drop routing & Selection / Inspector handlers
    # ------------------------------------------------------------------

    def _on_canvas_file_dropped(self, local_path: str, norm_x: float, norm_y: float) -> None:
        p = Path(local_path)
        ext = p.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            self.add_background_file(p)
        elif ext in IMAGE_EXTENSIONS:
            self.add_image_overlay(p, x=norm_x, y=norm_y)
        elif ext in AUDIO_EXTENSIONS:
            self.add_bgm_file(p)

    def _on_timeline_file_dropped(self, track_kind: str, local_path: str, _drop_ms: int) -> None:
        p = Path(local_path)
        ext = p.suffix.lower()
        if track_kind == "video" or ext in VIDEO_EXTENSIONS:
            self.add_background_file(p)
        elif track_kind == "bgm" or ext in AUDIO_EXTENSIONS:
            self.add_bgm_file(p)
        elif ext in IMAGE_EXTENSIONS:
            self.add_image_overlay(p)

    def _on_canvas_overlay_selected(self, overlay_id: str) -> None:
        self._selected_kind = "overlay"
        self._selected_id = overlay_id
        self._refresh_inspector()

    def _on_timeline_item_selected(self, track_kind: str, item_id: str) -> None:
        self._selected_kind = track_kind
        self._selected_id = item_id
        if track_kind == "overlay":
            self.canvas_view.select_overlay(item_id)
        elif track_kind == "subtitle" and self._container.current_project is not None:
            cue = next(
                (c for c in self._container.current_project.subtitle_config.cues if str(c.index) == item_id),
                None,
            )
            if cue is not None:
                self.seek_playhead(cue.start_ms)
        self._refresh_inspector()

    def _on_overlay_geometry_committed(
        self, overlay_id: str, old_norm: NormalizedRect, new_norm: NormalizedRect
    ) -> None:
        self.undo_stack.push(_MoveResizeOverlayCommand(self, overlay_id, old_norm, new_norm))

    def _on_subtitle_y_committed(self, old_y: float, new_y: float) -> None:
        self.undo_stack.push(_MoveSubtitleYCommand(self, old_y, new_y))

    def _on_timeline_clip_range_committed(
        self,
        track_kind: str,
        item_id: str,
        old_s: int,
        old_e: int,
        new_s: int,
        new_e: int,
    ) -> None:
        self.undo_stack.push(
            _ClipRangeCommand(self, track_kind, item_id, old_s, old_e, new_s, new_e)
        )

    def _refresh_inspector(self) -> None:
        self._syncing_inspector = True
        try:
            project = self._container.current_project
            if project is None or not self._selected_kind or not self._selected_id:
                self._inspector_stack.setCurrentIndex(0)
                return

            if self._selected_kind == "overlay":
                ov = self._find_overlay(self._selected_id)
                if ov is None:
                    self._inspector_stack.setCurrentIndex(0)
                    return
                self._ov_x_spin.setValue(round(ov.x * 100.0, 2))
                self._ov_y_spin.setValue(round(ov.y * 100.0, 2))
                self._ov_w_spin.setValue(round(ov.w * 100.0, 2))
                self._ov_h_spin.setValue(round(ov.h * 100.0, 2))
                self._ov_opacity_spin.setValue(int(round(ov.opacity * 100.0)))
                self._ov_rot_spin.setValue(ov.rotation_deg)
                self._ov_z_spin.setValue(ov.z_index)
                self._ov_pin_chk.setChecked(ov.pin_full_duration)
                self._ov_text_edit.setText(ov.text)
                self._ov_text_edit.setEnabled(ov.kind == "text")
                self._ov_color_edit.setText(ov.text_color)
                self._ov_color_edit.setEnabled(ov.kind == "text")
                self._inspector_stack.setCurrentIndex(1)
            elif self._selected_kind == "video":
                clip = next(
                    (c for c in project.timeline.video_clips if c.id == self._selected_id), None
                )
                if clip is None:
                    self._inspector_stack.setCurrentIndex(0)
                    return
                idx = self._vid_fit_combo.findData(clip.fit_mode)
                if idx >= 0:
                    self._vid_fit_combo.setCurrentIndex(idx)
                self._vid_loop_chk.setChecked(clip.loop_to_fill)
                self._vid_kb_chk.setChecked(clip.ken_burns)
                self._inspector_stack.setCurrentIndex(2)
            elif self._selected_kind == "bgm":
                bgm = next(
                    (b for b in project.timeline.bgm_clips if b.id == self._selected_id), None
                )
                if bgm is None:
                    self._inspector_stack.setCurrentIndex(0)
                    return
                self._bgm_vol_spin.setValue(int(round(bgm.volume * 100.0)))
                self._bgm_fade_in_spin.setValue(bgm.fade_in_ms)
                self._bgm_fade_out_spin.setValue(bgm.fade_out_ms)
                self._bgm_duck_chk.setChecked(bgm.auto_ducking)
                self._inspector_stack.setCurrentIndex(3)
            else:
                self._inspector_stack.setCurrentIndex(0)
        finally:
            self._syncing_inspector = False

    def _on_overlay_inspector_changed(self) -> None:
        if self._syncing_inspector or self._selected_kind != "overlay":
            return
        ov = self._find_overlay(self._selected_id)
        if ov is None:
            return
        ov.x = round(self._ov_x_spin.value() / 100.0, 4)
        ov.y = round(self._ov_y_spin.value() / 100.0, 4)
        ov.w = round(max(0.01, self._ov_w_spin.value() / 100.0), 4)
        ov.h = round(max(0.01, self._ov_h_spin.value() / 100.0), 4)
        ov.opacity = round(self._ov_opacity_spin.value() / 100.0, 2)
        ov.rotation_deg = self._ov_rot_spin.value()
        ov.z_index = self._ov_z_spin.value()
        ov.pin_full_duration = self._ov_pin_chk.isChecked()
        if ov.kind == "text":
            ov.text = self._ov_text_edit.text()
            try:
                ov.text_color = self._ov_color_edit.text().strip()
            except Exception:
                self._ov_color_edit.setText(ov.text_color)
        self._refresh_after_mutation(select_kind="overlay", select_id=ov.id)

    def _on_video_inspector_changed(self) -> None:
        if self._syncing_inspector or self._selected_kind != "video":
            return
        project = self._container.current_project
        if project is None:
            return
        clip = next((c for c in project.timeline.video_clips if c.id == self._selected_id), None)
        if clip is None:
            return
        clip.fit_mode = self._vid_fit_combo.currentData() or "cover"
        clip.loop_to_fill = self._vid_loop_chk.isChecked()
        clip.ken_burns = self._vid_kb_chk.isChecked()
        self._refresh_after_mutation(select_kind="video", select_id=clip.id)

    def _on_bgm_inspector_changed(self) -> None:
        if self._syncing_inspector or self._selected_kind != "bgm":
            return
        project = self._container.current_project
        if project is None:
            return
        bgm = next((b for b in project.timeline.bgm_clips if b.id == self._selected_id), None)
        if bgm is None:
            return
        bgm.volume = round(self._bgm_vol_spin.value() / 100.0, 2)
        bgm.fade_in_ms = self._bgm_fade_in_spin.value()
        bgm.fade_out_ms = self._bgm_fade_out_spin.value()
        bgm.auto_ducking = self._bgm_duck_chk.isChecked()
        self._refresh_after_mutation(select_kind="bgm", select_id=bgm.id)

    def delete_selected_item(self) -> None:
        project = self._container.current_project
        if project is None or not self._selected_kind or not self._selected_id:
            return
        if self._selected_kind == "overlay":
            ov = self._find_overlay(self._selected_id)
            if ov is not None:
                self.undo_stack.push(_RemoveOverlayCommand(self, ov))
        elif self._selected_kind == "video":
            project.timeline.video_clips = [
                c for c in project.timeline.video_clips if c.id != self._selected_id
            ]
            self._selected_kind = None
            self._selected_id = None
            self._refresh_after_mutation()
        elif self._selected_kind == "bgm":
            project.timeline.bgm_clips = [
                b for b in project.timeline.bgm_clips if b.id != self._selected_id
            ]
            self._selected_kind = None
            self._selected_id = None
            self._refresh_after_mutation()

    def split_selected_video_clip(self) -> None:
        project = self._container.current_project
        if project is None or not project.timeline.video_clips:
            return
        target = next(
            (c for c in project.timeline.video_clips if c.id == self._selected_id),
            project.timeline.video_clips[0],
        )
        total = max(project.timeline.duration_ms, target.end_ms, 10_000)
        end_ms = target.end_ms if target.end_ms > target.start_ms else total
        if not (target.start_ms + 300 < self._playhead_ms < end_ms - 300):
            self.status_message.emit("Đặt Playhead vào giữa clip nền để tách.")
            return
        right = VideoClip(
            source_path=target.source_path,
            start_ms=self._playhead_ms,
            end_ms=end_ms,
            trim_in_ms=target.trim_in_ms + (self._playhead_ms - target.start_ms),
            loop_to_fill=False,
            fit_mode=target.fit_mode,
        )
        target.end_ms = self._playhead_ms
        target.loop_to_fill = False
        idx = project.timeline.video_clips.index(target)
        project.timeline.video_clips.insert(idx + 1, right)
        self._refresh_after_mutation(select_kind="video", select_id=right.id)

    # ------------------------------------------------------------------
    # Live Interactive Playback & Exact FFmpeg Quick Preview (15s)
    # ------------------------------------------------------------------

    def seek_playhead(self, ms: int) -> None:
        self._playhead_ms = max(0, int(ms))
        self.canvas_view.set_playhead_ms(self._playhead_ms)
        self.timeline_view.set_playhead_ms(self._playhead_ms)
        if self._is_playing:
            self._audio_player.setPosition(self._playhead_ms)
        self._update_time_label()

    def toggle_live_playback(self) -> None:
        if self._is_playing:
            self.stop_live_playback()
            return
        project_dir = self._container.current_project_dir
        if project_dir is not None:
            narr = project_dir / "work" / "narration.wav"
            if narr.is_file():
                self._audio_player.setSource(QUrl.fromLocalFile(str(narr.resolve())))
                self._audio_player.setPosition(self._playhead_ms)
                self._audio_player.play()
        self._is_playing = True
        self._play_btn.setText("⏸ Tạm dừng")
        self._play_timer.start()

    def stop_live_playback(self) -> None:
        self._is_playing = False
        self._play_timer.stop()
        self._audio_player.stop()
        self._play_btn.setText("▶ Play Preview")

    def _on_playback_tick(self) -> None:
        if self._audio_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            next_ms = int(self._audio_player.position())
        else:
            next_ms = self._playhead_ms + 40
        project = self._container.current_project
        max_ms = project.timeline.duration_ms if project and project.timeline.duration_ms > 0 else 15_000
        if next_ms >= max_ms:
            self.stop_live_playback()
            return
        self._playhead_ms = next_ms
        self.canvas_view.set_playhead_ms(next_ms)
        self.timeline_view.set_playhead_ms(next_ms)
        self._update_time_label()

    def _update_time_label(self) -> None:
        project = self._container.current_project
        total = project.timeline.duration_ms if project else 0
        self._time_label.setText(f"{_fmt_time(self._playhead_ms)} / {_fmt_time(total)}")

    def run_quick_preview(self) -> None:
        project = self._container.current_project
        project_dir = self._container.current_project_dir
        ffmpeg_path = self._container.hardware.ffmpeg_path
        if project is None or project_dir is None:
            QMessageBox.warning(self, "Chưa mở dự án", "Vui lòng tạo hoặc mở dự án trước.")
            return
        if not ffmpeg_path:
            QMessageBox.warning(self, "Thiếu FFmpeg", "Vui lòng cấu hình FFmpeg trong Cài đặt.")
            return
        if self._preview_running:
            return

        self.stop_live_playback()
        self._preview_running = True
        self._preview_cancel = threading.Event()
        self._quick_preview_btn.setEnabled(False)
        self._preview_progress.setVisible(True)
        self._preview_progress.setValue(5)

        project_copy = project.model_copy(deep=True)
        playhead = self._playhead_ms

        def _work(
            progress_cb: Callable[[RenderProgress], None],
            cancel_check: Callable[[], bool],
        ) -> RenderResult:
            return render_quick_preview(
                project_copy,
                project_dir,
                ffmpeg_path=ffmpeg_path,
                playhead_ms=playhead,
                preview_duration_sec=15.0,
                gpu_lock=self._container.gpu_lock,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )

        runnable = _QuickPreviewRunnable(_work, self._preview_cancel)
        runnable.signals.progress.connect(
            lambda prog: self._preview_progress.setValue(int(prog.percent))
        )
        runnable.signals.finished.connect(self._on_quick_preview_done)
        runnable.signals.failed.connect(self._on_quick_preview_failed)
        runnable.signals.cancelled.connect(self._on_quick_preview_cancelled)
        self._preview_worker = runnable
        QThreadPool.globalInstance().start(runnable)

    def _on_quick_preview_done(self, result: RenderResult) -> None:
        self._preview_worker = None
        self._preview_running = False
        self._quick_preview_btn.setEnabled(True)
        self._preview_progress.setVisible(False)
        summary = (
            f"Quick Preview WYSIWYG · Codec: {result.codec_used} · "
            f"Render xong trong {result.elapsed_sec:.2f}s"
        )
        self.status_message.emit(summary)
        dlg = PreviewDialog(result.output_path, summary_text=summary, parent=self)
        dlg.exec()

    def _on_quick_preview_failed(self, err: str) -> None:
        self._preview_worker = None
        self._preview_running = False
        self._quick_preview_btn.setEnabled(True)
        self._preview_progress.setVisible(False)
        QMessageBox.critical(self, "Lỗi Quick Preview", err)

    def _on_quick_preview_cancelled(self) -> None:
        self._preview_worker = None
        self._preview_running = False
        self._quick_preview_btn.setEnabled(True)
        self._preview_progress.setVisible(False)

"""Interactive WYSIWYG QGraphicsView Canvas for drag-and-drop video, logo, watermark & subtitles."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSceneHoverEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QStyleOptionGraphicsItem,
    QWidget,
)

from src.core.models import OverlayItem, Project
from src.video.coords import (
    NormalizedRect,
    compute_safe_zone_rect,
    normalized_to_pixels,
    pixels_to_normalized,
)
from src.video.preview import VideoFrameGrabber
from src.video.prober import IMAGE_EXTENSIONS

logger = logging.getLogger("audio_story_studio.ui.canvas_view")

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi"})
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac", ".ogg", ".m4a"})

_HANDLE_SIZE = 18.0
_SNAP_THRESHOLD = 16.0


def _rgb_array_to_pixmap(rgb: np.ndarray) -> QPixmap:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return QPixmap()
    h, w, _ = rgb.shape
    contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
    img = QImage(contiguous.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


class OverlayGraphicsItem(QGraphicsObject):
    """Draggable & 8-handle resizable logo/watermark/text item synced to normalized [0..1] coords."""

    geometry_committed = Signal(str, object, object)  # (overlay_id, old_norm, new_norm)
    selected_changed = Signal(str)

    def __init__(
        self,
        overlay: OverlayItem,
        canvas_w: int,
        canvas_h: int,
        project_dir: Path | None,
    ) -> None:
        super().__init__()
        self.overlay_id = overlay.id
        self._overlay = overlay
        self._canvas_w = canvas_w
        self._canvas_h = canvas_h
        self._pixmap: QPixmap | None = None

        rect = normalized_to_pixels(overlay.x, overlay.y, overlay.w, overlay.h, canvas_w, canvas_h)
        self._width = float(rect.width)
        self._height = float(rect.height)
        self.setPos(float(rect.x), float(rect.y))
        self.setOpacity(overlay.opacity)
        self.setRotation(overlay.rotation_deg)
        self.setZValue(float(overlay.z_index))

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)

        if overlay.kind == "image" and overlay.source_path.strip():
            src = Path(overlay.source_path)
            if not src.is_absolute() and project_dir is not None:
                src = project_dir / src
            if src.is_file():
                pm = QPixmap(str(src))
                if not pm.isNull():
                    self._pixmap = pm

        self._drag_mode: str | None = None
        self._drag_start_scene = QPointF()
        self._start_pos = QPointF()
        self._start_w = self._width
        self._start_h = self._height
        self._start_norm = NormalizedRect(x=overlay.x, y=overlay.y, w=overlay.w, h=overlay.h)

    def boundingRect(self) -> QRectF:
        pad = _HANDLE_SIZE / 2.0 + 2.0
        return QRectF(-pad, -pad, self._width + pad * 2, self._height + pad * 2)

    def _handle_rects(self) -> dict[str, QRectF]:
        hs = _HANDLE_SIZE
        half = hs / 2.0
        mid_x = self._width / 2.0
        mid_y = self._height / 2.0
        return {
            "tl": QRectF(-half, -half, hs, hs),
            "t": QRectF(mid_x - half, -half, hs, hs),
            "tr": QRectF(self._width - half, -half, hs, hs),
            "l": QRectF(-half, mid_y - half, hs, hs),
            "r": QRectF(self._width - half, mid_y - half, hs, hs),
            "bl": QRectF(-half, self._height - half, hs, hs),
            "b": QRectF(mid_x - half, self._height - half, hs, hs),
            "br": QRectF(self._width - half, self._height - half, hs, hs),
        }

    def _hit_handle(self, local_pos: QPointF) -> str | None:
        if not self.isSelected():
            return None
        for name, rect in self._handle_rects().items():
            if rect.contains(local_pos):
                return name
        return None

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: QWidget | None = None,
    ) -> None:
        target = QRectF(0.0, 0.0, self._width, self._height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._overlay.kind == "image":
            if self._pixmap is not None:
                scaled = self._pixmap.scaled(
                    int(max(2, self._width)),
                    int(max(2, self._height)),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                painter.drawPixmap(0, 0, scaled)
            else:
                painter.fillRect(target, QColor(59, 130, 246, 80))
                painter.setPen(QPen(QColor("#93C5FD"), 2, Qt.PenStyle.DashLine))
                painter.drawRect(target)
                painter.setPen(QColor("#F8FAFC"))
                painter.drawText(target, Qt.AlignmentFlag.AlignCenter, "Logo / Ảnh")
        else:
            font = QFont(self._overlay.font_family)
            font.setPixelSize(max(14, int(round(self._height * 0.68))))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor(self._overlay.text_color))
            painter.drawText(
                target,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._overlay.text or "Chữ tiêu đề",
            )

        if self.isSelected():
            pen = QPen(QColor("#3B82F6"), 3, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(target)

            painter.setPen(QPen(QColor("#FFFFFF"), 2))
            painter.setBrush(QBrush(QColor("#2563EB")))
            for h_rect in self._handle_rects().values():
                painter.drawRect(h_rect)

    def hoverMoveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        handle = self._hit_handle(event.pos())
        if handle in {"tl", "br"}:
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif handle in {"tr", "bl"}:
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif handle in {"t", "b"}:
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif handle in {"l", "r"}:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSelected(True)
            self.selected_changed.emit(self.overlay_id)
            self._drag_mode = self._hit_handle(event.pos()) or "move"
            self._drag_start_scene = event.scenePos()
            self._start_pos = self.pos()
            self._start_w = self._width
            self._start_h = self._height
            self._start_norm = pixels_to_normalized(
                self._start_pos.x(),
                self._start_pos.y(),
                self._start_w,
                self._start_h,
                self._canvas_w,
                self._canvas_h,
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode is None:
            super().mouseMoveEvent(event)
            return

        delta = event.scenePos() - self._drag_start_scene
        dx, dy = delta.x(), delta.y()
        keep_aspect = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if self._drag_mode == "move":
            nx = max(0.0, min(self._canvas_w - 8.0, self._start_pos.x() + dx))
            ny = max(0.0, min(self._canvas_h - 8.0, self._start_pos.y() + dy))
            # Magnetic snap to canvas horizontal/vertical center and 5% safe margins.
            cx = nx + self._width / 2.0
            cy = ny + self._height / 2.0
            margin_x = self._canvas_w * 0.05
            margin_y = self._canvas_h * 0.05
            if abs(cx - self._canvas_w / 2.0) <= _SNAP_THRESHOLD:
                nx = (self._canvas_w - self._width) / 2.0
            elif abs(nx - margin_x) <= _SNAP_THRESHOLD:
                nx = margin_x
            elif abs((nx + self._width) - (self._canvas_w - margin_x)) <= _SNAP_THRESHOLD:
                nx = self._canvas_w - margin_x - self._width
            if abs(cy - self._canvas_h / 2.0) <= _SNAP_THRESHOLD:
                ny = (self._canvas_h - self._height) / 2.0
            elif abs(ny - margin_y) <= _SNAP_THRESHOLD:
                ny = margin_y
            elif abs((ny + self._height) - (self._canvas_h - margin_y)) <= _SNAP_THRESHOLD:
                ny = self._canvas_h - margin_y - self._height
            self.setPos(nx, ny)
        else:
            new_x = self._start_pos.x()
            new_y = self._start_pos.y()
            new_w = self._start_w
            new_h = self._start_h
            aspect = self._start_w / max(1.0, self._start_h)

            if "r" in self._drag_mode:
                new_w = max(24.0, self._start_w + dx)
            if "l" in self._drag_mode:
                new_w = max(24.0, self._start_w - dx)
                new_x = self._start_pos.x() + (self._start_w - new_w)
            if "b" in self._drag_mode:
                new_h = max(24.0, self._start_h + dy)
            if "t" in self._drag_mode:
                new_h = max(24.0, self._start_h - dy)
                new_y = self._start_pos.y() + (self._start_h - new_h)

            if keep_aspect:
                new_h = max(24.0, new_w / aspect)

            new_x = max(0.0, min(self._canvas_w - 24.0, new_x))
            new_y = max(0.0, min(self._canvas_h - 24.0, new_y))
            new_w = min(float(self._canvas_w), new_w)
            new_h = min(float(self._canvas_h), new_h)

            self.prepareGeometryChange()
            self._width = new_w
            self._height = new_h
            self.setPos(new_x, new_y)

        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._drag_mode is not None:
            self._drag_mode = None
            new_norm = pixels_to_normalized(
                self.pos().x(),
                self.pos().y(),
                self._width,
                self._height,
                self._canvas_w,
                self._canvas_h,
            )
            if new_norm != self._start_norm:
                self.geometry_committed.emit(self.overlay_id, self._start_norm, new_norm)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class SubtitlePreviewItem(QGraphicsObject):
    """Draggable vertical subtitle preview bar synced to subtitle_config.position_y_ratio."""

    position_y_committed = Signal(float, float)  # (old_y_ratio, new_y_ratio)

    def __init__(self, project: Project) -> None:
        super().__init__()
        self._project = project
        self._canvas_w = project.resolution.width
        self._canvas_h = project.resolution.height
        self._text = "Phụ đề tiếng Việt mẫu — Kéo lên/xuống để chỉnh vị trí"
        self._dragging = False
        self._start_scene_y = 0.0
        self._start_ratio = project.subtitle_config.position_y_ratio
        self.setZValue(900.0)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self._sync_position()

    def set_text(self, text: str) -> None:
        self._text = text or "Phụ đề tiếng Việt mẫu"
        self.update()

    def _box_height(self) -> float:
        font_px = max(18, int(round(self._canvas_h * self._project.subtitle_config.font_size_ratio)))
        return float(font_px * 2.5)

    def _sync_position(self) -> None:
        h = self._box_height()
        y_center = self._project.subtitle_config.position_y_ratio * self._canvas_h
        self.setPos(self._canvas_w * 0.06, max(0.0, min(self._canvas_h - h, y_center - h / 2.0)))

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, self._canvas_w * 0.88, self._box_height())

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: QWidget | None = None,
    ) -> None:
        cfg = self._project.subtitle_config
        if not cfg.enabled:
            return
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if cfg.bg_box_opacity > 0.0:
            bg = QColor(0, 0, 0, int(round(cfg.bg_box_opacity * 255)))
            painter.setBrush(QBrush(bg))
            painter.setPen(QPen(QColor(255, 255, 255, 50), 1, Qt.PenStyle.DotLine))
            painter.drawRoundedRect(rect, 10.0, 10.0)

        font = QFont(cfg.font_family)
        font.setPixelSize(max(16, int(round(self._canvas_h * cfg.font_size_ratio))))
        font.setBold(True)
        painter.setFont(font)

        # Subtle outline offset + crisp primary text
        if cfg.outline_width > 0:
            painter.setPen(QColor(cfg.outline_color))
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                painter.drawText(
                    rect.translated(ox, oy),
                    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                    self._text,
                )
        painter.setPen(QColor(cfg.primary_color))
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._text,
        )

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._start_scene_y = event.scenePos().y()
            self._start_ratio = self._project.subtitle_config.position_y_ratio
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if not self._dragging:
            return
        dy = event.scenePos().y() - self._start_scene_y
        new_ratio = max(0.10, min(0.95, self._start_ratio + (dy / max(1, self._canvas_h))))
        h = self._box_height()
        y_top = max(0.0, min(self._canvas_h - h, new_ratio * self._canvas_h - h / 2.0))
        self.setPos(self.pos().x(), y_top)
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            center_y = self.pos().y() + self._box_height() / 2.0
            new_ratio = round(max(0.10, min(0.95, center_y / max(1, self._canvas_h))), 4)
            if abs(new_ratio - self._start_ratio) >= 0.001:
                self.position_y_committed.emit(self._start_ratio, new_ratio)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class CanvasView(QGraphicsView):
    """WYSIWYG drag-and-drop video composition preview surface supporting 16:9 and 9:16."""

    overlay_selected = Signal(str)
    overlay_geometry_committed = Signal(str, object, object)  # (id, old_norm, new_norm)
    subtitle_y_committed = Signal(float, float)  # (old_ratio, new_ratio)
    file_dropped = Signal(str, float, float)  # (local_path, norm_x, norm_y)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setBackgroundBrush(QBrush(QColor("#0B0D12")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAcceptDrops(True)

        self._project: Project | None = None
        self._project_dir: Path | None = None
        self._playhead_ms = 0
        self._show_safe_zone = True
        self._overlay_items: dict[str, OverlayGraphicsItem] = {}
        self._bg_pixmap_item: QGraphicsPixmapItem | None = None
        self._subtitle_item: SubtitlePreviewItem | None = None
        self._safe_zone_item: QGraphicsRectItem | None = None
        self._grabber: VideoFrameGrabber | None = None
        self._grabber_source: Path | None = None

    def set_show_safe_zone(self, visible: bool) -> None:
        self._show_safe_zone = visible
        if self._safe_zone_item is not None:
            self._safe_zone_item.setVisible(visible)

    def load_project(self, project: Project | None, project_dir: Path | None) -> None:
        self._close_grabber()
        self._project = project
        self._project_dir = project_dir
        self.rebuild_scene()

    def set_playhead_ms(self, ms: int) -> None:
        self._playhead_ms = max(0, int(ms))
        self._update_background_frame()
        self._update_overlay_visibility()
        self._update_active_subtitle_text()

    def select_overlay(self, overlay_id: str | None) -> None:
        for oid, item in self._overlay_items.items():
            item.setSelected(oid == overlay_id)

    def rebuild_scene(self) -> None:
        self._scene.clear()
        self._overlay_items.clear()
        self._bg_pixmap_item = None
        self._subtitle_item = None
        self._safe_zone_item = None

        if self._project is None:
            self._scene.setSceneRect(0, 0, 1280, 720)
            self._fit_canvas()
            return

        w = self._project.resolution.width
        h = self._project.resolution.height
        self._scene.setSceneRect(0.0, 0.0, float(w), float(h))

        # Canvas backdrop
        backdrop = self._scene.addRect(
            0.0, 0.0, float(w), float(h), QPen(QColor("#2E384B"), 3), QBrush(QColor("#111318"))
        )
        backdrop.setZValue(-10.0)

        self._bg_pixmap_item = QGraphicsPixmapItem()
        self._bg_pixmap_item.setZValue(0.0)
        self._scene.addItem(self._bg_pixmap_item)
        self._update_background_frame()

        # Overlays (Logo / Watermark / Text)
        for ov in sorted(self._project.timeline.overlays, key=lambda o: o.z_index):
            item = OverlayGraphicsItem(ov, w, h, self._project_dir)
            item.selected_changed.connect(self.overlay_selected.emit)
            item.geometry_committed.connect(self.overlay_geometry_committed.emit)
            self._scene.addItem(item)
            self._overlay_items[ov.id] = item
        self._update_overlay_visibility()

        # Subtitle preview box
        self._subtitle_item = SubtitlePreviewItem(self._project)
        self._subtitle_item.position_y_committed.connect(self.subtitle_y_committed.emit)
        self._scene.addItem(self._subtitle_item)
        self._update_active_subtitle_text()

        # Safe zone guide
        sz = compute_safe_zone_rect(self._project.aspect_ratio, w, h)
        self._safe_zone_item = self._scene.addRect(
            float(sz.x),
            float(sz.y),
            float(sz.width),
            float(sz.height),
            QPen(QColor(250, 204, 21, 130), 3, Qt.PenStyle.DashLine),
            Qt.BrushStyle.NoBrush,
        )
        self._safe_zone_item.setZValue(950.0)
        self._safe_zone_item.setVisible(self._show_safe_zone)

        self._fit_canvas()

    def _fit_canvas(self) -> None:
        if not self._scene.sceneRect().isNull():
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_canvas()

    def _resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if not p.is_absolute() and self._project_dir is not None:
            return self._project_dir / p
        return p

    def _update_background_frame(self) -> None:
        if self._project is None or self._bg_pixmap_item is None:
            return
        clips = self._project.timeline.video_clips
        if not clips:
            self._bg_pixmap_item.setPixmap(QPixmap())
            return

        # Find clip active at playhead_ms (default to first clip if looping).
        active = clips[0]
        for clip in clips:
            if clip.end_ms > clip.start_ms and clip.start_ms <= self._playhead_ms <= clip.end_ms:
                active = clip
                break

        src = self._resolve_path(active.source_path)
        if not src.is_file():
            return

        w, h = self._project.resolution.width, self._project.resolution.height
        pixmap = QPixmap()
        if src.suffix.lower() in IMAGE_EXTENSIONS:
            pixmap = QPixmap(str(src))
        else:
            try:
                if self._grabber is None or self._grabber_source != src:
                    self._close_grabber()
                    self._grabber = VideoFrameGrabber(src)
                    self._grabber_source = src
                local_ms = max(0, self._playhead_ms - active.start_ms) + active.trim_in_ms
                rgb = self._grabber.grab_rgb(
                    local_ms,
                    target_width=min(w, 960),
                    target_height=min(h, 960),
                    loop=active.loop_to_fill,
                )
                pixmap = _rgb_array_to_pixmap(rgb)
            except Exception as exc:
                logger.warning("Failed to decode preview frame from %s: %s", src.name, exc)

        if pixmap.isNull():
            return

        if active.fit_mode == "cover":
            scaled = pixmap.scaled(
                w, h, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation
            )
            crop_x = max(0, (scaled.width() - w) // 2)
            crop_y = max(0, (scaled.height() - h) // 2)
            self._bg_pixmap_item.setPixmap(scaled.copy(crop_x, crop_y, w, h))
            self._bg_pixmap_item.setPos(0.0, 0.0)
        else:
            scaled = pixmap.scaled(
                w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self._bg_pixmap_item.setPixmap(scaled)
            self._bg_pixmap_item.setPos((w - scaled.width()) / 2.0, (h - scaled.height()) / 2.0)

    def _update_overlay_visibility(self) -> None:
        if self._project is None:
            return
        for ov in self._project.timeline.overlays:
            item = self._overlay_items.get(ov.id)
            if item is None:
                continue
            if ov.pin_full_duration or (ov.start_ms == 0 and ov.end_ms == 0):
                item.setVisible(True)
            else:
                visible = ov.start_ms <= self._playhead_ms <= (ov.end_ms or 10**12)
                item.setVisible(visible)

    def _update_active_subtitle_text(self) -> None:
        if self._project is None or self._subtitle_item is None:
            return
        cues = self._project.subtitle_config.cues
        active_text = ""
        for cue in cues:
            if cue.start_ms <= self._playhead_ms <= cue.end_ms:
                active_text = cue.text
                break
        if not active_text and cues:
            active_text = cues[0].text
        self._subtitle_item.set_text(active_text)

    # ------------------------------------------------------------------
    # Drag-and-Drop from Windows Explorer or Media Bin
    # ------------------------------------------------------------------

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
        w = self._project.resolution.width if self._project else 1920
        h = self._project.resolution.height if self._project else 1080
        nx = round(max(0.0, min(0.95, scene_pt.x() / max(1, w))), 4)
        ny = round(max(0.0, min(0.95, scene_pt.y() / max(1, h))), 4)

        for local_path in paths:
            self.file_dropped.emit(local_path, nx, ny)
        event.acceptProposedAction()

    def _close_grabber(self) -> None:
        if self._grabber is not None:
            self._grabber.close()
            self._grabber = None
            self._grabber_source = None

    def closeEvent(self, event: object) -> None:
        self._close_grabber()
        super().closeEvent(event)  # type: ignore[arg-type]

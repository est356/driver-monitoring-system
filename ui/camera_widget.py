"""Live camera preview widget for the Driver Monitoring System.

Responsibility
--------------
Convert OpenCV BGR frames into Qt pixmaps and display them. This widget does
not open cameras, run MediaPipe, or decide driver state — it only paints what
it is given (typically a ``DriverSnapshot.frame_bgr`` from the worker thread,
delivered on the UI thread via a queued signal connection).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from logic.driver_state import DriverSnapshot


class CameraWidget(QWidget):
    """Adaptive camera feed display backed by a ``QLabel``.

    The label expands with the window. Frames are scaled to fit while
    preserving aspect ratio so widescreen captures do not stretch.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._frame_label = QLabel("Camera stopped")
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_label.setMinimumSize(480, 320)
        self._frame_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self._frame_label.setObjectName("cameraFeed")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._frame_label)

        self._last_pixmap: Optional[QPixmap] = None

    def clear_feed(self, message: str = "Camera stopped") -> None:
        """Show a placeholder instead of the last frame."""
        self._last_pixmap = None
        self._frame_label.setPixmap(QPixmap())
        self._frame_label.setText(message)

    def update_snapshot(self, snapshot: DriverSnapshot) -> None:
        """Update the preview from a full ``DriverSnapshot``."""
        self.set_frame(snapshot.frame_bgr)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        """Display one BGR OpenCV frame.

        Parameters
        ----------
        frame_bgr:
            Image with shape ``(H, W, 3)``, dtype ``uint8``, channel order BGR.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            self.clear_feed("No frame")
            return

        pixmap = self._bgr_to_pixmap(frame_bgr)
        self._last_pixmap = pixmap
        self._frame_label.setText("")
        self._show_scaled_pixmap(pixmap)

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        """Re-scale the cached frame when the widget size changes."""
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._show_scaled_pixmap(self._last_pixmap)

    def _show_scaled_pixmap(self, pixmap: QPixmap) -> None:
        scaled = pixmap.scaled(
            self._frame_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._frame_label.setPixmap(scaled)

    @staticmethod
    def _bgr_to_pixmap(frame_bgr: np.ndarray) -> QPixmap:
        """Convert a contiguous BGR ``uint8`` array into a ``QPixmap``.

        Qt's ``QImage.Format_BGR888`` matches OpenCV's channel order, so we
        avoid an extra RGB conversion on every frame. ``copy()`` on the
        ``QImage`` is required because the NumPy buffer may be freed or
        reused after this function returns.
        """
        frame = np.ascontiguousarray(frame_bgr)
        height, width, channels = frame.shape
        if channels != 3:
            raise ValueError(f"Expected a 3-channel BGR image; got shape {frame.shape}.")

        bytes_per_line = channels * width
        image = QImage(
            frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_BGR888,
        )
        return QPixmap.fromImage(image.copy())

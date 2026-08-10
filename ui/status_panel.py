"""Status / metrics panel for the Driver Monitoring System UI.

Responsibility
--------------
Display the fused driver state and key numeric metrics. This panel never
touches OpenCV capture or MediaPipe — it only renders a ``DriverSnapshot``.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from logic.driver_state import DriverSnapshot
from state import DriverState


# BGR is OpenCV; Qt Style Sheets use CSS-like RGB hex.
_STATUS_COLORS: dict[DriverState, str] = {
    DriverState.ATTENTIVE: "#2e7d32",   # green
    DriverState.DISTRACTED: "#f9a825",  # yellow
    DriverState.YAWNING: "#ef6c00",     # orange
    DriverState.DROWSY: "#c62828",      # red
    DriverState.SLEEPING: "#b71c1c",    # deep red
}

_IDLE_COLOR = "#607d8b"


class _MetricRow(QWidget):
    """One label/value pair used inside ``StatusPanel``."""

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = QLabel(title)
        self._title.setObjectName("metricTitle")
        self._value = QLabel("—")
        self._value.setObjectName("metricValue")
        self._value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(1, 1)
        layout.addWidget(self._title, 0, 0)
        layout.addWidget(self._value, 0, 1)

    def set_value(self, text: str) -> None:
        """Update the right-hand value text."""
        self._value.setText(text)


class StatusPanel(QFrame):
    """Right-hand (or bottom) dashboard of driver monitoring metrics.

    Call ``update_snapshot`` whenever the worker emits a new frame result.
    Call ``reset`` when the camera stops.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("statusPanel")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        heading = QLabel("Driver Status")
        heading.setObjectName("panelHeading")

        self._status_value = QLabel("Idle")
        self._status_value.setObjectName("statusValue")
        self._status_value.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._reason_value = QLabel("camera_stopped")
        self._reason_value.setObjectName("reasonValue")
        self._reason_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._reason_value.setWordWrap(True)

        self._ear_row = _MetricRow("Eye Aspect Ratio")
        self._mar_row = _MetricRow("Mouth Aspect Ratio")
        self._head_row = _MetricRow("Head Direction")
        self._pose_row = _MetricRow("Head Pose (Y/P/R)")
        self._fps_row = _MetricRow("FPS")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(self._status_value)
        layout.addWidget(self._reason_value)
        layout.addSpacing(8)
        layout.addWidget(self._ear_row)
        layout.addWidget(self._mar_row)
        layout.addWidget(self._head_row)
        layout.addWidget(self._pose_row)
        layout.addWidget(self._fps_row)
        layout.addStretch(1)

        self._apply_status_color(None)

    def reset(self) -> None:
        """Clear metrics back to the idle placeholder state."""
        self._status_value.setText("Idle")
        self._reason_value.setText("camera_stopped")
        self._ear_row.set_value("—")
        self._mar_row.set_value("—")
        self._head_row.set_value("—")
        self._pose_row.set_value("—")
        self._fps_row.set_value("—")
        self._apply_status_color(None)

    def update_snapshot(self, snapshot: DriverSnapshot) -> None:
        """Bind all fields from a ``DriverSnapshot``."""
        # Idle placeholder snapshots use status_text "Idle".
        if snapshot.status_text == "Idle":
            self.reset()
            self._fps_row.set_value(f"{snapshot.fps:.1f}" if snapshot.fps > 0 else "—")
            return

        self._status_value.setText(snapshot.status_text)
        self._reason_value.setText(snapshot.reason)
        self._ear_row.set_value(self._fmt(snapshot.ear, digits=3))
        self._mar_row.set_value(self._fmt(snapshot.mar, digits=3))
        self._head_row.set_value(snapshot.head_direction or "—")
        self._pose_row.set_value(self._fmt_pose(snapshot.yaw, snapshot.pitch, snapshot.roll))
        self._fps_row.set_value(f"{snapshot.fps:.1f}" if snapshot.fps > 0 else "—")
        self._apply_status_color(snapshot.status)

    def _apply_status_color(self, status: Optional[DriverState]) -> None:
        color = _STATUS_COLORS.get(status, _IDLE_COLOR) if status is not None else _IDLE_COLOR
        self._status_value.setStyleSheet(
            f"color: {color}; font-size: 22px; font-weight: 700;"
        )

    @staticmethod
    def _fmt(value: Optional[float], digits: int = 2) -> str:
        if value is None:
            return "—"
        return f"{value:.{digits}f}"

    @staticmethod
    def _fmt_pose(
        yaw: Optional[float],
        pitch: Optional[float],
        roll: Optional[float],
    ) -> str:
        if yaw is None or pitch is None or roll is None:
            return "—"
        return f"{yaw:+.1f} / {pitch:+.1f} / {roll:+.1f}"

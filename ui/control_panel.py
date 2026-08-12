"""Control buttons for the Driver Monitoring System UI.

Responsibility
--------------
Present Start / Stop / Save Log / Settings actions and emit Qt signals when
clicked. Business logic (opening the camera, writing files, showing dialogs)
lives in ``MainWindow`` or other controllers — not here.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal as Signal
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget


class ControlPanel(QWidget):
    """Horizontal strip of application controls.

    Signals
    -------
    start_requested:
        User clicked Start Camera.
    stop_requested:
        User clicked Stop Camera.
    save_log_requested:
        User clicked Save Session Log.
    settings_requested:
        User clicked Settings.
    """

    start_requested = Signal()
    stop_requested = Signal()
    save_log_requested = Signal()
    settings_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("controlPanel")

        self._start_button = QPushButton("Start Camera")
        self._stop_button = QPushButton("Stop Camera")
        self._save_button = QPushButton("Save Session Log")
        self._settings_button = QPushButton("Settings")

        for button in (
            self._start_button,
            self._stop_button,
            self._save_button,
            self._settings_button,
        ):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            button.setMinimumHeight(36)

        self._start_button.setObjectName("primaryButton")
        self._stop_button.setObjectName("dangerButton")
        self._save_button.setObjectName("secondaryButton")
        self._settings_button.setObjectName("secondaryButton")

        self._start_button.clicked.connect(self.start_requested.emit)
        self._stop_button.clicked.connect(self.stop_requested.emit)
        self._save_button.clicked.connect(self.save_log_requested.emit)
        self._settings_button.clicked.connect(self.settings_requested.emit)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(self._start_button)
        layout.addWidget(self._stop_button)
        layout.addStretch(1)
        layout.addWidget(self._save_button)
        layout.addWidget(self._settings_button)

        self.set_running(False)

    def set_running(self, running: bool) -> None:
        """Enable/disable Start vs Stop to match camera worker state.

        Parameters
        ----------
        running:
            ``True`` when the monitoring thread is active.
        """
        self._start_button.setEnabled(not running)
        self._stop_button.setEnabled(running)

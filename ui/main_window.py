"""Main application window for the Driver Monitoring System.

Responsibility
--------------
Compose the top-level layout and connect UI signals to the camera worker.
This class is a thin controller: it should not contain computer-vision math.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config import DEFAULT_CONFIG
from logic.driver_state import DriverSnapshot
from ui.camera_widget import CameraWidget
from ui.control_panel import ControlPanel
from ui.settings_dialog import AppSettings, SettingsDialog
from ui.status_panel import StatusPanel
from workers.camera_manager import CameraManager


class MainWindow(QMainWindow):
    """Primary desktop window: live feed, metrics, and controls."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Driver Monitoring System")
        self.resize(1180, 720)
        self.setObjectName("mainWindow")

        self._settings = AppSettings(
            ear_threshold=DEFAULT_CONFIG.attention.ear_closed_threshold,
            mar_threshold=DEFAULT_CONFIG.attention.mar_yawn_threshold,
            alert_delay_seconds=DEFAULT_CONFIG.attention.drowsy_eye_closed_seconds,
            camera_index=DEFAULT_CONFIG.camera.device_index,
            theme="Dark",
        )
        self._camera_manager: Optional[CameraManager] = None
        self._log_path = Path(DEFAULT_CONFIG.log_path)

        self._title = QLabel("Driver Monitoring System")
        self._title.setObjectName("appTitle")
        self._title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self._camera_widget = CameraWidget()
        self._status_panel = StatusPanel()
        self._control_panel = ControlPanel()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(self._camera_widget)
        splitter.addWidget(self._status_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([840, 320])

        central = QWidget()
        central.setObjectName("centralRoot")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)
        layout.addWidget(self._title)
        layout.addWidget(splitter, stretch=1)
        layout.addWidget(self._control_panel)
        self.setCentralWidget(central)

        self._control_panel.start_requested.connect(self._start_camera)
        self._control_panel.stop_requested.connect(self._stop_camera)
        self._control_panel.save_log_requested.connect(self._save_log)
        self._control_panel.settings_requested.connect(self._open_settings)

        self._status_panel.reset()
        self._camera_widget.clear_feed("Press Start Camera to begin")

    # ------------------------------------------------------------------
    # Camera worker lifecycle
    # ------------------------------------------------------------------

    def _start_camera(self) -> None:
        """Start the background monitoring thread if it is not already running."""
        if self._camera_manager is not None and self._camera_manager.isRunning():
            return

        # Settings values are stored for a future config bridge; the worker
        # currently uses DEFAULT_CONFIG (explicit Phase-2 wiring).
        self._camera_manager = CameraManager(DEFAULT_CONFIG, parent=self)
        self._camera_manager.snapshot_ready.connect(self._on_snapshot)
        self._camera_manager.error_occurred.connect(self._on_worker_error)
        self._camera_manager.camera_stopped.connect(self._on_camera_stopped)
        self._camera_manager.start()
        self._control_panel.set_running(True)
        self._camera_widget.clear_feed("Starting camera…")

    def _stop_camera(self) -> None:
        """Request a cooperative shutdown of the monitoring thread."""
        if self._camera_manager is None:
            self._control_panel.set_running(False)
            return
        self._camera_manager.stop()
        self._camera_manager = None
        self._control_panel.set_running(False)
        self._status_panel.reset()
        self._camera_widget.clear_feed("Camera stopped")

    def _on_snapshot(self, snapshot: object) -> None:
        """Receive a ``DriverSnapshot`` from the worker (UI thread)."""
        if not isinstance(snapshot, DriverSnapshot):
            return
        self._camera_widget.update_snapshot(snapshot)
        self._status_panel.update_snapshot(snapshot)

    def _on_worker_error(self, message: str) -> None:
        """Show a camera / pipeline failure to the user."""
        QMessageBox.critical(self, "Camera Error", message)
        self._control_panel.set_running(False)
        self._camera_widget.clear_feed("Camera error")
        self._status_panel.reset()

    def _on_camera_stopped(self) -> None:
        """Sync button state when the worker thread exits on its own."""
        self._control_panel.set_running(False)

    # ------------------------------------------------------------------
    # Other actions
    # ------------------------------------------------------------------

    def _save_log(self) -> None:
        """Copy this session's CSV (from the camera worker) to a user path."""
        min_s = DEFAULT_CONFIG.min_log_duration_seconds
        if not self._log_path.exists() or self._log_path.stat().st_size == 0:
            QMessageBox.information(
                self,
                "Save Session Log",
                f"No session log yet.\n\nExpected path:\n{self._log_path}\n\n"
                "Start the camera, then hold Distracted / Drowsy / Sleeping / "
                f"Yawning for at least {min_s:.1f}s so a row is written.\n"
                "Tip: stop the camera first to flush an in-progress episode.",
            )
            return

        destination, _ = QFileDialog.getSaveFileName(
            self,
            "Save Session Log",
            str(Path.home() / "driver_session_log.csv"),
            "CSV Files (*.csv)",
        )
        if not destination:
            return

        dest = Path(destination)
        if dest.suffix.lower() != ".csv":
            dest = dest.with_suffix(".csv")

        try:
            # Binary copy preserves whatever the worker flushed to disk.
            dest.write_bytes(self._log_path.read_bytes())
        except OSError as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))
            return

        QMessageBox.information(self, "Save Session Log", f"Saved to:\n{dest}")

    def _open_settings(self) -> None:
        """Show the settings dialog; store values if the user accepts."""
        dialog = SettingsDialog(self, initial=self._settings)
        if dialog.exec():
            self._settings = dialog.get_settings()
            QMessageBox.information(
                self,
                "Settings",
                "Settings saved in the UI.\n"
                "Connecting them to the live CV pipeline is the next wiring step.",
            )

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        """Ensure the worker thread stops when the window closes."""
        self._stop_camera()
        super().closeEvent(event)

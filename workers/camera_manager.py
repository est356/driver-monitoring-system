"""Background camera + CV worker for the PyQt6 desktop app.

Runs the existing computer-vision pipeline off the Qt UI thread and emits
``DriverSnapshot`` objects for widgets to consume. Also writes this session's
notable state episodes to the configured CSV via ``EventLogger``.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QThread, pyqtSignal as Signal

from attention import (
    EyeAttentionAnalyzer,
    HeadPoseAnalyzer,
    MouthAttentionAnalyzer,
)
from camera import Camera, CameraError
from config import AppConfig, DEFAULT_CONFIG
from detector import FaceDetector
from event_logger import EventLogger
from logic.driver_state import DriverSnapshot
from state import DriverStateEstimator


class CameraManager(QThread):
    """Continuously produce ``DriverSnapshot`` updates from the webcam."""

    snapshot_ready = Signal(object)
    error_occurred = Signal(str)
    camera_stopped = Signal()

    def __init__(self, config: Optional[AppConfig] = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config or DEFAULT_CONFIG

    def stop(self, timeout_ms: int = 3000) -> None:
        """Ask the worker to finish and wait briefly for shutdown."""
        if not self.isRunning():
            return
        self.requestInterruption()
        if not self.wait(timeout_ms):
            self.terminate()
            self.wait(1000)

    def run(self) -> None:
        """Thread entrypoint: open devices, loop until interruption is requested."""
        config = self._config
        eye_analyzer = EyeAttentionAnalyzer(config.attention)
        mouth_analyzer = MouthAttentionAnalyzer(config.attention)
        head_analyzer = HeadPoseAnalyzer(config.attention)
        state_estimator = DriverStateEstimator()

        # Fresh file each Start Camera so "Save Session Log" exports this run only.
        log_path = config.log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists():
            log_path.unlink()

        try:
            with (
                Camera(config.camera) as capture,
                FaceDetector(config.face_mesh) as detector,
                EventLogger(
                    log_path,
                    min_duration_seconds=config.min_log_duration_seconds,
                ) as event_logger,
            ):
                while not self.isInterruptionRequested():
                    packet = capture.read()
                    detection = detector.detect(packet.image)

                    if detection.detected and detection.landmarks_px is not None:
                        eye = eye_analyzer.update(
                            detection.landmarks_px,
                            packet.timestamp,
                        )
                        mouth = mouth_analyzer.update(
                            detection.landmarks_px,
                            packet.timestamp,
                        )
                        head = head_analyzer.update(
                            detection.landmarks_px,
                            detection.image_width,
                            detection.image_height,
                        )
                    else:
                        eye_analyzer.reset()
                        mouth_analyzer.reset()
                        eye = None
                        mouth = None
                        head = None

                    status = state_estimator.update(eye, mouth, head)
                    event_logger.update(status.state, packet.timestamp)
                    snapshot = DriverSnapshot.from_cv(
                        status=status,
                        frame_bgr=packet.image,
                        fps=packet.fps,
                    )
                    self.snapshot_ready.emit(snapshot)

        except CameraError as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.error_occurred.emit(f"Monitoring pipeline error: {exc}")
        finally:
            self.camera_stopped.emit()

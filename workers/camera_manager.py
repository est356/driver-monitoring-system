"""Background camera + CV worker for the PySide6 desktop app.

Runs the existing computer-vision pipeline off the Qt UI thread and emits
``DriverSnapshot`` objects for widgets to consume.

Threading model
---------------
``CameraManager`` is a ``QThread``. Its ``run()`` method owns the blocking
capture / MediaPipe loop. The main thread must never call ``run()`` directly —
use ``start()`` / ``stop()`` instead. Widgets connect to signals and update
only on the UI thread (Qt's automatic queued connections across threads).

Package location
----------------
This module lives under ``workers/`` (not ``camera/``) so it does not shadow
the existing top-level ``camera.py`` CV capture module.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QThread, Signal

from attention import (
    EyeAttentionAnalyzer,
    HeadPoseAnalyzer,
    MouthAttentionAnalyzer,
)
from camera import Camera, CameraError
from config import AppConfig, DEFAULT_CONFIG
from detector import FaceDetector
from logic.driver_state import DriverSnapshot
from state import DriverStateEstimator


class CameraManager(QThread):
    """Continuously produce ``DriverSnapshot`` updates from the webcam.

    Signals
    -------
    snapshot_ready:
        Emitted for each processed frame (payload is a ``DriverSnapshot``).
    error_occurred:
        Emitted with a human-readable message if the camera / pipeline fails.
    camera_stopped:
        Emitted when the worker leaves ``run()`` (clean stop or error).
    """

    snapshot_ready = Signal(object)
    error_occurred = Signal(str)
    camera_stopped = Signal()

    def __init__(self, config: Optional[AppConfig] = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config or DEFAULT_CONFIG

    def stop(self, timeout_ms: int = 3000) -> None:
        """Ask the worker to finish and wait briefly for shutdown.

        Parameters
        ----------
        timeout_ms:
            How long to wait for the thread to exit. If the wait times out,
            the thread may still be winding down; callers should avoid
            starting a second instance until ``isRunning()`` is False.
        """
        if not self.isRunning():
            return
        self.requestInterruption()
        if not self.wait(timeout_ms):
            # Last resort — prefer cooperative interruption; terminate is unsafe
            # for OpenCV/MediaPipe native code but avoids a wedged Stop button.
            self.terminate()
            self.wait(1000)

    def run(self) -> None:
        """Thread entrypoint: open devices, loop until interruption is requested."""
        config = self._config
        eye_analyzer = EyeAttentionAnalyzer(config.attention)
        mouth_analyzer = MouthAttentionAnalyzer(config.attention)
        head_analyzer = HeadPoseAnalyzer(config.attention)
        state_estimator = DriverStateEstimator()

        try:
            with (
                Camera(config.camera) as capture,
                FaceDetector(config.face_mesh) as detector,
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
                    snapshot = DriverSnapshot.from_cv(
                        status=status,
                        frame_bgr=packet.image,
                        fps=packet.fps,
                    )
                    self.snapshot_ready.emit(snapshot)

        except CameraError as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 — surface any worker failure to UI
            self.error_occurred.emit(f"Monitoring pipeline error: {exc}")
        finally:
            self.camera_stopped.emit()

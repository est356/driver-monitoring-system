"""Webcam capture utilities for the Driver Monitoring System.

This module owns all camera I/O: open, read, release, and FPS measurement.
Higher layers (detector / attention / main) should never call cv2.VideoCapture
directly — that keeps hardware concerns isolated and easier to mock in tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

from config import CameraConfig


@dataclass(slots=True)
class FramePacket:
    """One captured frame plus lightweight capture metadata.

    Attributes
    ----------
    image:
        BGR image as produced by OpenCV (H x W x 3, uint8).
    timestamp:
        Monotonic clock time (seconds) when the frame was read. Prefer
        ``time.monotonic()`` over wall-clock for intervals so clock adjustments
        do not skew FPS or duration measurements.
    frame_index:
        Zero-based count of successfully read frames since open.
    fps:
        Smoothed instantaneous FPS estimate at this frame (0.0 until enough
        samples exist).
    """

    image: np.ndarray
    timestamp: float
    frame_index: int
    fps: float


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


class Camera:
    """Context-managed webcam wrapper.

    Example
    -------
    >>> with Camera(CameraConfig()) as cam:
    ...     for packet in cam.frames():
    ...         cv2.imshow("preview", packet.image)
    ...         if cv2.waitKey(1) & 0xFF == ord("q"):
    ...             break
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._capture: Optional[cv2.VideoCapture] = None
        self._frame_index: int = 0
        self._fps: float = 0.0
        self._prev_timestamp: Optional[float] = None

        # Exponential moving average for FPS so the displayed value does not
        # jump wildly when a single frame is slow.
        self._fps_smoothing: float = 0.9

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the configured capture device.

        Raises
        ------
        CameraError
            If OpenCV cannot open the device, or the first property probes
            suggest the stream is dead.
        """
        if self._capture is not None:
            return

        capture = cv2.VideoCapture(self._config.device_index)
        if not capture.isOpened():
            raise CameraError(
                f"Unable to open camera at index {self._config.device_index}. "
                "Check that the device is connected and not used by another app."
            )

        # Best-effort requests. Drivers may ignore these; we verify afterward.
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.height))
        capture.set(cv2.CAP_PROP_FPS, float(self._config.target_fps))

        # Probe one frame so we fail fast instead of discovering a dead
        # stream later inside the main loop.
        ok, _ = capture.read()
        if not ok:
            capture.release()
            raise CameraError(
                f"Camera at index {self._config.device_index} opened but "
                "failed to deliver a frame."
            )

        self._capture = capture
        self._frame_index = 0
        self._fps = 0.0
        self._prev_timestamp = None

    def release(self) -> None:
        """Release the underlying OpenCV capture if it is open."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.release()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        """Return True when a capture handle is currently open."""
        return self._capture is not None and self._capture.isOpened()

    @property
    def actual_width(self) -> int:
        """Negotiated frame width reported by the driver."""
        self._require_open()
        assert self._capture is not None
        return int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def actual_height(self) -> int:
        """Negotiated frame height reported by the driver."""
        self._require_open()
        assert self._capture is not None
        return int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def fps(self) -> float:
        """Most recent smoothed FPS estimate."""
        return self._fps

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------

    def read(self) -> FramePacket:
        """Read a single frame from the camera.

        Returns
        -------
        FramePacket
            Image plus capture metadata.

        Raises
        ------
        CameraError
            If the camera is not open or a read fails.
        """
        self._require_open()
        assert self._capture is not None

        ok, frame = self._capture.read()
        timestamp = time.monotonic()
        if not ok or frame is None:
            raise CameraError("Failed to read frame from camera.")

        self._update_fps(timestamp)
        packet = FramePacket(
            image=frame,
            timestamp=timestamp,
            frame_index=self._frame_index,
            fps=self._fps,
        )
        self._frame_index += 1
        return packet

    def frames(self) -> Iterator[FramePacket]:
        """Yield frames until the camera is released or a read fails.

        Callers typically break out of the loop on a keypress (handled in
        ``main``). Camera hard-failures raise ``CameraError``.
        """
        while self.is_open:
            yield self.read()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _require_open(self) -> None:
        if not self.is_open:
            raise CameraError("Camera is not open. Call open() or use a with-block.")

    def _update_fps(self, timestamp: float) -> None:
        """Update the exponential-moving-average FPS estimate.

        Algorithm
        ---------
        Instantaneous FPS for this frame is ``1 / dt`` where ``dt`` is the
        monotonic time since the previous successful read. We blend that into
        a smoothed value:

            fps = alpha * fps_prev + (1 - alpha) * (1 / dt)

        A high ``alpha`` (closer to 1) favors stability over responsiveness.
        """
        if self._prev_timestamp is None:
            self._prev_timestamp = timestamp
            self._fps = 0.0
            return

        dt = timestamp - self._prev_timestamp
        self._prev_timestamp = timestamp
        if dt <= 0.0:
            return

        instantaneous = 1.0 / dt
        if self._fps <= 0.0:
            self._fps = instantaneous
        else:
            alpha = self._fps_smoothing
            self._fps = alpha * self._fps + (1.0 - alpha) * instantaneous

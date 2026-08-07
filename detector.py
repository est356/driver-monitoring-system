"""MediaPipe Face Landmarker detection for the Driver Monitoring System.

Responsibility
--------------
Given a BGR frame, detect a single face and return:
- normalized landmark coordinates
- pixel landmark coordinates
- a confidence estimate

This module uses the **MediaPipe Tasks** API (``FaceLandmarker``), not the
removed legacy ``mp.solutions.face_mesh`` API.

This module does **not** compute EAR / MAR / head pose and does **not** draw
overlays. Downstream modules consume ``FaceDetectionResult`` instead of
talking to MediaPipe directly.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import FaceMeshConfig


@dataclass(slots=True)
class FaceDetectionResult:
    """Outcome of running Face Landmarker on one frame.

    Attributes
    ----------
    detected:
        True when at least one face mesh was produced.
    landmarks_norm:
        Array of shape ``(N, 3)`` with MediaPipe normalized ``(x, y, z)``.
        ``x`` / ``y`` are in ``[0, 1]`` relative to image width / height.
        ``z`` is roughly scaled like ``x`` (depth relative to the face).
        ``None`` when no face was detected.
    landmarks_px:
        Array of shape ``(N, 2)`` with integer pixel ``(u, v)`` coordinates
        suitable for OpenCV drawing and geometric ratios. ``None`` when no
        face was detected.
    confidence:
        Heuristic face confidence in ``[0, 1]``. Face Landmarker does not
        expose a single detection score to callers the way classic detectors
        do, so we average landmark ``presence`` (falling back to
        ``visibility``) across the mesh. Treat this as a tracking-quality
        signal, not a calibrated probability.
    image_width / image_height:
        Size of the frame used for the pixel conversion.
    """

    detected: bool
    landmarks_norm: Optional[np.ndarray]
    landmarks_px: Optional[np.ndarray]
    confidence: float
    image_width: int
    image_height: int


class FaceDetector:
    """Thin wrapper around MediaPipe Tasks Face Landmarker.

    Example
    -------
    >>> with FaceDetector(FaceMeshConfig()) as detector:
    ...     result = detector.detect(frame_bgr)
    ...     if result.detected:
    ...         print(result.confidence, result.landmarks_px.shape)
    """

    def __init__(self, config: FaceMeshConfig) -> None:
        self._config = config
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._video_start_monotonic: Optional[float] = None
        self._last_timestamp_ms: int = -1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Create the Face Landmarker, downloading the model if needed."""
        if self._landmarker is not None:
            return

        model_path = self._ensure_model(
            self._config.model_path,
            self._config.model_url,
        )

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(model_path),
                # CPU is the most portable choice for a laptop DMS demo.
                delegate=mp_python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self._config.max_num_faces,
            min_face_detection_confidence=self._config.min_detection_confidence,
            min_face_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._video_start_monotonic = time.monotonic()
        self._last_timestamp_ms = -1

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        self._video_start_monotonic = None
        self._last_timestamp_ms = -1

    def __enter__(self) -> FaceDetector:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.close()

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self, frame_bgr: np.ndarray) -> FaceDetectionResult:
        """Run Face Landmarker on a single BGR frame.

        Algorithm
        ---------
        1. Convert BGR -> RGB (MediaPipe expects RGB / SRGB).
        2. Wrap the RGB buffer in ``mp.Image``.
        3. Call ``detect_for_video`` with a monotonically increasing timestamp
           (required by VIDEO mode for temporal tracking).
        4. Convert normalized landmarks to pixel coords and estimate confidence.

        Parameters
        ----------
        frame_bgr:
            OpenCV image, shape ``(H, W, 3)``, dtype ``uint8``.

        Returns
        -------
        FaceDetectionResult
            Structured detection output for this frame.
        """
        if self._landmarker is None:
            raise RuntimeError("FaceDetector is not open. Call open() or use a with-block.")

        height, width = frame_bgr.shape[:2]

        # OpenCV gives BGR; MediaPipe ImageFormat.SRGB expects RGB channel order.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = self._next_timestamp_ms()
        results = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not results.face_landmarks:
            return FaceDetectionResult(
                detected=False,
                landmarks_norm=None,
                landmarks_px=None,
                confidence=0.0,
                image_width=width,
                image_height=height,
            )

        # Portfolio DMS monitors one driver — take the first face only.
        face_landmarks = results.face_landmarks[0]
        landmarks_norm, confidence = self._landmarks_to_array(face_landmarks)
        landmarks_px = self._normalized_to_pixels(landmarks_norm, width, height)

        return FaceDetectionResult(
            detected=True,
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            confidence=confidence,
            image_width=width,
            image_height=height,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _next_timestamp_ms(self) -> int:
        """Return a strictly increasing millisecond timestamp for VIDEO mode.

        MediaPipe rejects non-monotonic timestamps. We derive ms from
        ``time.monotonic()`` and bump by 1 if two frames land in the same ms.
        """
        if self._video_start_monotonic is None:
            self._video_start_monotonic = time.monotonic()

        elapsed_ms = int((time.monotonic() - self._video_start_monotonic) * 1000.0)
        if elapsed_ms <= self._last_timestamp_ms:
            elapsed_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = elapsed_ms
        return elapsed_ms

    @staticmethod
    def _ensure_model(model_path: Path, model_url: str) -> Path:
        """Return a local model path, downloading from ``model_url`` if missing."""
        if model_path.is_file():
            return model_path

        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Face Landmarker model to {model_path} ...")
        urllib.request.urlretrieve(model_url, model_path)  # noqa: S310 - fixed URL from config
        return model_path

    @staticmethod
    def _landmarks_to_array(
        face_landmarks: Sequence[Any],
    ) -> tuple[np.ndarray, float]:
        """Convert Tasks landmarks into a NumPy array + confidence.

        Confidence heuristic
        --------------------
        Each landmark may carry ``presence`` and/or ``visibility`` in
        approximately ``[0, 1]``. We prefer ``presence`` and fall back to
        ``visibility``. The mean across landmarks is our frame-level score.
        If neither field is populated, confidence defaults to ``1.0`` when a
        face was returned (detection itself is evidence).
        """
        coords: list[tuple[float, float, float]] = []
        scores: list[float] = []

        for landmark in face_landmarks:
            coords.append((float(landmark.x), float(landmark.y), float(landmark.z)))

            presence = float(getattr(landmark, "presence", 0.0) or 0.0)
            visibility = float(getattr(landmark, "visibility", 0.0) or 0.0)
            if presence > 0.0:
                scores.append(presence)
            elif visibility > 0.0:
                scores.append(visibility)

        landmarks_norm = np.asarray(coords, dtype=np.float32)
        confidence = float(np.mean(scores)) if scores else 1.0
        confidence = float(np.clip(confidence, 0.0, 1.0))
        return landmarks_norm, confidence

    @staticmethod
    def _normalized_to_pixels(
        landmarks_norm: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Map normalized ``(x, y)`` coords into integer pixel ``(u, v)``."""
        pixels = np.empty((landmarks_norm.shape[0], 2), dtype=np.int32)
        pixels[:, 0] = np.clip(
            np.rint(landmarks_norm[:, 0] * width),
            0,
            max(width - 1, 0),
        ).astype(np.int32)
        pixels[:, 1] = np.clip(
            np.rint(landmarks_norm[:, 1] * height),
            0,
            max(height - 1, 0),
        ).astype(np.int32)
        return pixels

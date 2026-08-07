"""Attention analysis built on facial landmarks.

Tracks:
- Eye Aspect Ratio (EAR) for drowsiness / sleeping
- Mouth Aspect Ratio (MAR) for yawning
- Head pose (solvePnP) for looking left / right / down / forward

"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from config import (
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_INDICES,
    LEFT_IRIS_CENTER_INDEX,
    MOUTH_INDICES,
    RIGHT_EYE_INDICES,
    RIGHT_IRIS_CENTER_INDEX,
    AttentionConfig,
)
from utils import (
    average_ear,
    extract_points,
    eye_aspect_ratio,
    iris_in_eye_aperture,
    mouth_aspect_ratio,
)

# Approximate 3D face model points in millimeters.
# Convention used by many OpenCV head-pose tutorials: +X right, +Y up, +Z
# out of the face toward the camera when the subject faces the camera.
# Order MUST match ``HEAD_POSE_LANDMARK_INDICES`` in config.py.
HEAD_POSE_MODEL_POINTS_MM: np.ndarray = np.array(
    [
        (0.0, 0.0, 0.0),         # nose tip
        (0.0, -63.6, -12.5),     # chin
        (-43.3, 32.7, -26.0),    # left eye outer corner
        (43.3, 32.7, -26.0),     # right eye outer corner
        (-28.9, -28.9, -24.1),   # left mouth corner
        (28.9, -28.9, -24.1),    # right mouth corner
    ],
    dtype=np.float64,
)


class HeadDirection(str, Enum):
    """Coarse gaze / head-orientation bucket for the HUD and DriverState."""

    FORWARD = "looking_forward"
    LEFT = "looking_left"
    RIGHT = "looking_right"
    DOWN = "looking_down"
    UP = "looking_up"


@dataclass(slots=True)
class EyeMetrics:
    """Per-frame eye measurements and closure classification.

    Attributes
    ----------
    left_ear / right_ear / ear:
        Eye Aspect Ratios for each eye and their average.
    eyes_closed:
        True when ``ear`` is below the configured closed-eye threshold.
    closed_duration_s:
        How long the eyes have been continuously classified as closed
        (seconds). Resets to ``0.0`` when the eyes reopen.
    left_iris_visible / right_iris_visible / iris_visible:
        Geometric iris-in-aperture checks. Useful to separate squinting
        (iris often still inside the lids) from fully closed eyes.
    is_drowsy:
        True once ``closed_duration_s`` reaches the drowsy threshold.
    is_sleeping:
        True once closed long enough for sleeping, and — when enabled —
        both irises fail the visibility check. Sleeping implies drowsy.
    """

    left_ear: float
    right_ear: float
    ear: float
    eyes_closed: bool
    closed_duration_s: float
    left_iris_visible: bool
    right_iris_visible: bool
    iris_visible: bool
    is_drowsy: bool
    is_sleeping: bool


class EyeAttentionAnalyzer:
    """Track EAR over time and detect sustained eye closure.

    False-positive strategy
    -----------------------
    A normal blink lasts roughly 100–400 ms. We only escalate to drowsy /
    sleeping after the eyes remain closed for the durations in
    ``AttentionConfig``. Any frame where EAR rises back above the closed
    threshold resets the timer.

    Squint vs sleep
    ---------------
    Squinting can push EAR below the closed threshold while the iris remains
    between the eyelids. When ``require_hidden_iris_for_sleeping`` is enabled,
    Sleeping also requires both irises to be geometrically hidden. Drowsy can
    still fire from sustained low EAR alone.
    """

    def __init__(self, config: AttentionConfig) -> None:
        self._config = config
        self._closed_since: Optional[float] = None
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Clear temporal state (e.g. when the face is lost)."""
        self._closed_since = None
        self._last_timestamp = None

    def update(
        self,
        landmarks_px: np.ndarray,
        timestamp: float,
    ) -> EyeMetrics:
        """Compute EAR metrics for one frame and update closure timers.

        Parameters
        ----------
        landmarks_px:
            Face mesh in pixel coordinates, shape ``(N, 2)``.
            Iris checks require at least 478 points (refined mesh).
        timestamp:
            Monotonic time in seconds for this frame (e.g. from
            ``FramePacket.timestamp``). Must be non-decreasing across calls.

        Returns
        -------
        EyeMetrics
            EAR values plus drowsy / sleeping flags for this frame.
        """
        left_pts = extract_points(landmarks_px, LEFT_EYE_INDICES)
        right_pts = extract_points(landmarks_px, RIGHT_EYE_INDICES)

        left_ear = eye_aspect_ratio(left_pts)
        right_ear = eye_aspect_ratio(right_pts)
        ear = average_ear(left_ear, right_ear)

        left_iris_visible, right_iris_visible = self._iris_visibility(
            landmarks_px,
            left_pts,
            right_pts,
        )
        iris_visible = left_iris_visible or right_iris_visible

        eyes_closed = ear < self._config.ear_closed_threshold
        closed_duration_s = self._update_closed_duration(eyes_closed, timestamp)

        is_drowsy = closed_duration_s >= self._config.drowsy_eye_closed_seconds

        long_enough_for_sleep = (
            closed_duration_s >= self._config.sleeping_eye_closed_seconds
        )
        irises_hidden = (not left_iris_visible) and (not right_iris_visible)
        if self._config.require_hidden_iris_for_sleeping:
            is_sleeping = long_enough_for_sleep and irises_hidden
        else:
            is_sleeping = long_enough_for_sleep

        # Sleeping is a stricter subset of drowsy for UI / state machines.
        if is_sleeping:
            is_drowsy = True

        self._last_timestamp = timestamp
        return EyeMetrics(
            left_ear=left_ear,
            right_ear=right_ear,
            ear=ear,
            eyes_closed=eyes_closed,
            closed_duration_s=closed_duration_s,
            left_iris_visible=left_iris_visible,
            right_iris_visible=right_iris_visible,
            iris_visible=iris_visible,
            is_drowsy=is_drowsy,
            is_sleeping=is_sleeping,
        )

    def _iris_visibility(
        self,
        landmarks_px: np.ndarray,
        left_pts: np.ndarray,
        right_pts: np.ndarray,
    ) -> tuple[bool, bool]:
        """Return (left_visible, right_visible) using iris-center geometry."""
        # Refined Face Landmarker meshes include iris points at 468+.
        if landmarks_px.shape[0] <= RIGHT_IRIS_CENTER_INDEX:
            return False, False

        left_iris = landmarks_px[LEFT_IRIS_CENTER_INDEX].astype(np.float64)
        right_iris = landmarks_px[RIGHT_IRIS_CENTER_INDEX].astype(np.float64)

        left_visible = iris_in_eye_aperture(
            left_pts,
            left_iris,
            min_aperture_ratio=self._config.iris_min_aperture_ratio,
            margin=self._config.iris_aperture_margin,
        )
        right_visible = iris_in_eye_aperture(
            right_pts,
            right_iris,
            min_aperture_ratio=self._config.iris_min_aperture_ratio,
            margin=self._config.iris_aperture_margin,
        )
        return left_visible, right_visible

    def _update_closed_duration(self, eyes_closed: bool, timestamp: float) -> float:
        """Maintain a continuous closed-eye timer.

        Algorithm
        ---------
        - Eyes open  → clear ``_closed_since``, duration = 0.
        - Eyes closed on this frame:
            - If this is the start of a closure bout, record ``timestamp``.
            - Duration = ``timestamp - _closed_since``.

        Using wall-ish monotonic seconds (not frame counts) keeps the
        drowsy/sleeping thresholds stable when FPS fluctuates.
        """
        if not eyes_closed:
            self._closed_since = None
            return 0.0

        if self._closed_since is None:
            self._closed_since = timestamp

        # Guard against a clock going backwards between frames.
        return max(0.0, float(timestamp - self._closed_since))


@dataclass(slots=True)
class MouthMetrics:
    """Per-frame mouth measurements and yawn classification.

    Attributes
    ----------
    mar:
        Mouth Aspect Ratio for this frame.
    mouth_open:
        True when ``mar`` exceeds the configured yawn threshold.
    open_duration_s:
        How long the mouth has been continuously classified as open
        (seconds). Resets to ``0.0`` when it closes again.
    is_yawning:
        True once ``open_duration_s`` reaches ``yawn_min_seconds``.
    """

    mar: float
    mouth_open: bool
    open_duration_s: float
    is_yawning: bool


class MouthAttentionAnalyzer:
    """Track MAR over time and detect sustained yawns.

    False-positive strategy
    -----------------------
    Speech, smiles, and brief mouth openings can spike MAR momentarily.
    We only label ``Yawning`` after the mouth stays above the MAR threshold
    for ``AttentionConfig.yawn_min_seconds`` (default 1.5 s).
    """

    def __init__(self, config: AttentionConfig) -> None:
        self._config = config
        self._open_since: Optional[float] = None
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Clear temporal state (e.g. when the face is lost)."""
        self._open_since = None
        self._last_timestamp = None

    def update(
        self,
        landmarks_px: np.ndarray,
        timestamp: float,
    ) -> MouthMetrics:
        """Compute MAR metrics for one frame and update the open-mouth timer.

        Parameters
        ----------
        landmarks_px:
            Face mesh in pixel coordinates, shape ``(N, 2)``.
        timestamp:
            Monotonic time in seconds for this frame.

        Returns
        -------
        MouthMetrics
            MAR value plus yawning flag for this frame.
        """
        mouth_pts = extract_points(landmarks_px, MOUTH_INDICES)
        mar = mouth_aspect_ratio(mouth_pts)

        mouth_open = mar > self._config.mar_yawn_threshold
        open_duration_s = self._update_open_duration(mouth_open, timestamp)
        is_yawning = open_duration_s >= self._config.yawn_min_seconds

        self._last_timestamp = timestamp
        return MouthMetrics(
            mar=mar,
            mouth_open=mouth_open,
            open_duration_s=open_duration_s,
            is_yawning=is_yawning,
        )

    def _update_open_duration(self, mouth_open: bool, timestamp: float) -> float:
        """Maintain a continuous open-mouth timer.

        Algorithm
        ---------
        - Mouth closed → clear ``_open_since``, duration = 0.
        - Mouth open on this frame:
            - If this starts a new open bout, record ``timestamp``.
            - Duration = ``timestamp - _open_since``.
        """
        if not mouth_open:
            self._open_since = None
            return 0.0

        if self._open_since is None:
            self._open_since = timestamp

        return max(0.0, float(timestamp - self._open_since))


@dataclass(slots=True)
class HeadPoseMetrics:
    """Per-frame head orientation from solvePnP.

    Attributes
    ----------
    yaw_degrees:
        Rotation about the vertical axis. Positive typically means the
        driver's nose is rotated toward their left (camera right), but
        webcams / mirroring can flip the intuitive label — use
        ``AttentionConfig.invert_yaw`` if left/right feel swapped.
    pitch_degrees:
        Rotation about the lateral axis after optional inversion and
        ``pitch_bias_degrees`` subtraction. Near ``0`` should mean facing
        the camera / road; positive after correction means looking down.
    roll_degrees:
        Head tilt (ear toward shoulder).
    direction:
        Coarse bucket used by the HUD / future DriverState fusion.
    success:
        False when solvePnP failed; angles are then zeroed and direction
        falls back to ``FORWARD``.
    """

    yaw_degrees: float
    pitch_degrees: float
    roll_degrees: float
    direction: HeadDirection
    success: bool


class HeadPoseAnalyzer:
    """Estimate head pose with OpenCV solvePnP and classify direction.

    Algorithm
    ---------
    1. Collect 6 corresponding 2D image points from the face mesh.
    2. Build a simple pinhole camera matrix from the frame size (focal length
       ≈ image width — a common approximation when the true intrinsics are
       unknown).
    3. Run ``cv2.solvePnP`` to recover rotation ``rvec`` and translation.
    4. Convert ``rvec`` → rotation matrix → Euler angles (degrees).
    5. Threshold yaw / pitch into a ``HeadDirection`` label.
    """

    def __init__(self, config: AttentionConfig) -> None:
        self._config = config

    def update(
        self,
        landmarks_px: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> HeadPoseMetrics:
        """Estimate head pose for one frame.

        Parameters
        ----------
        landmarks_px:
            Face mesh in pixel coordinates, shape ``(N, 2)``.
        image_width / image_height:
            Frame size used to build the camera matrix.
        """
        image_points = extract_points(
            landmarks_px,
            HEAD_POSE_LANDMARK_INDICES,
        ).astype(np.float64)

        camera_matrix = self._camera_matrix(image_width, image_height)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, _tvec = cv2.solvePnP(
            HEAD_POSE_MODEL_POINTS_MM,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return HeadPoseMetrics(
                yaw_degrees=0.0,
                pitch_degrees=0.0,
                roll_degrees=0.0,
                direction=HeadDirection.FORWARD,
                success=False,
            )

        yaw, pitch, roll = self._rotation_vector_to_euler_degrees(rvec)
        if self._config.invert_yaw:
            yaw = -yaw
        if self._config.invert_pitch:
            pitch = -pitch

        # Remove resting pitch (laptop cam below eye line, etc.) so "facing
        # the camera" lands near 0° before we threshold looking down/up.
        pitch -= self._config.pitch_bias_degrees

        direction = self._classify_direction(yaw, pitch)
        return HeadPoseMetrics(
            yaw_degrees=yaw,
            pitch_degrees=pitch,
            roll_degrees=roll,
            direction=direction,
            success=True,
        )

    @staticmethod
    def _camera_matrix(width: int, height: int) -> np.ndarray:
        """Build an approximate pinhole intrinsics matrix.

        Without a calibration chessboard we assume:
        - principal point at the image center
        - focal length in pixels ≈ frame width

        Good enough for coarse left/right/down detection in a portfolio DMS;
        a real vehicle system would load calibrated intrinsics.
        """
        focal = float(width)
        cx = width / 2.0
        cy = height / 2.0
        return np.array(
            [
                [focal, 0.0, cx],
                [0.0, focal, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rotation_vector_to_euler_degrees(rvec: np.ndarray) -> tuple[float, float, float]:
        """Convert an OpenCV rotation vector into yaw / pitch / roll degrees.

        Uses ``decomposeProjectionMatrix`` on ``[R|0]``, a common practical
        approach for face-pose demos. Exact Euler conventions vary; we care
        about stable signs for thresholding more than aerospace-grade angles.
        """
        rotation_matrix, _ = cv2.Rodrigues(rvec)
        projection = np.hstack((rotation_matrix, np.zeros((3, 1), dtype=np.float64)))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection)
        pitch, yaw, roll = (float(a) for a in euler_angles.flatten()[:3])
        return yaw, pitch, roll

    def _classify_direction(self, yaw: float, pitch: float) -> HeadDirection:
        """Map continuous angles into a coarse driver-looking label.

        Priority
        --------
        1. If |yaw| exceeds the distraction threshold, prefer left/right
           (even if the driver is also glancing slightly down).
        2. Else if pitch exceeds the looking-down threshold → DOWN.
        3. Else if pitch is below the looking-up threshold → UP.
        4. Else → FORWARD.
        """
        yaw_thr = self._config.yaw_distraction_degrees
        if abs(yaw) >= yaw_thr:
            return HeadDirection.LEFT if yaw > 0.0 else HeadDirection.RIGHT

        if pitch >= self._config.pitch_down_degrees:
            return HeadDirection.DOWN
        if pitch <= self._config.pitch_up_degrees:
            return HeadDirection.UP
        return HeadDirection.FORWARD

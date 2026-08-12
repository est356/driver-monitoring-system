"""Central configuration for the Driver Monitoring System.

All tunable parameters live here so algorithm modules stay free of magic
numbers. Adjust thresholds for different lighting, cameras, or demos without
touching detection logic.

Design notes
------------
- Keep this module free of OpenCV / MediaPipe imports so it stays cheap and
  safe to import from unit tests.
- Thresholds are starting points; expect to calibrate EAR / MAR / head-pose
  limits on your face and camera before a portfolio demo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_LOG_PATH: Final[Path] = PROJECT_ROOT / "logs" / "events.csv"
FACE_LANDMARKER_MODEL_PATH: Final[Path] = (
    PROJECT_ROOT / "models" / "face_landmarker.task"
)
# Official MediaPipe Face Landmarker model (Tasks API). Downloaded on first run
# if the local file is missing.
FACE_LANDMARKER_MODEL_URL: Final[str] = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Settings for webcam capture."""

    # Most laptops use index 0. Phone as webcam (e.g. Continuity Camera / DroidCam)
    # may appear as a higher index — change this if the wrong device opens.
    device_index: int = 0

    # Requested capture size. The driver may negotiate a different size; the
    # camera module should report the actual size after open.
    width: int = 1280
    height: int = 720

    # Soft target only — actual FPS depends on USB bandwidth, resolution, and
    # how heavy the per-frame pipeline is.
    target_fps: int = 30


# ---------------------------------------------------------------------------
# MediaPipe Face Mesh
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class FaceMeshConfig:
    """Settings for MediaPipe Tasks Face Landmarker.

    Note
    ----
    MediaPipe 0.10.31+ / 1.x removed the legacy ``mp.solutions`` API. This
    project uses the Tasks ``FaceLandmarker`` API with a ``.task`` model file.

    ``min_detection_confidence`` gates the first face find.
    ``min_presence_confidence`` gates whether a face is still considered present.
    ``min_tracking_confidence`` gates subsequent frame-to-frame tracking.
    Higher values reduce false faces but may drop the track under motion blur.
    """

    max_num_faces: int = 1
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    model_path: Path = FACE_LANDMARKER_MODEL_PATH
    model_url: str = FACE_LANDMARKER_MODEL_URL


# ---------------------------------------------------------------------------
# Landmark index groups (MediaPipe Face Mesh topology)
# ---------------------------------------------------------------------------
# MediaPipe Face Mesh exposes 468 landmarks (478 with iris refinement).
# The index sets below are the conventional EAR / MAR subsets used across
# many open-source DMS tutorials. We keep them in config so the geometry
# helpers stay data-driven rather than hard-coded.
#
# Eye EAR classic 6-point scheme (per eye):
#   p1 ----- p2
#   |         |
#   p0       p3
#   |         |
#   p5 ----- p4
# EAR = (|p1-p5| + |p2-p4|) / (2 * |p0-p3|)

LEFT_EYE_INDICES: Final[tuple[int, ...]] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES: Final[tuple[int, ...]] = (362, 385, 387, 263, 373, 380)

# Iris centers from the refined Face Landmarker mesh (478 points).
# These exist only when the model includes iris landmarks.
LEFT_IRIS_CENTER_INDEX: Final[int] = 468
RIGHT_IRIS_CENTER_INDEX: Final[int] = 473

# Mouth vertical / horizontal pair used by MAR.
# Vertical: upper lip (13) to lower lip (14)
# Horizontal: left mouth corner (78) to right mouth corner (308)
MOUTH_INDICES: Final[tuple[int, int, int, int]] = (13, 14, 78, 308)

# Landmark indices used as 2D image points for solvePnP head-pose estimation.
# Order must stay consistent with HEAD_POSE_MODEL_POINTS in the attention module.
HEAD_POSE_LANDMARK_INDICES: Final[tuple[int, ...]] = (
    1,    # nose tip
    152,  # chin
    33,   # left eye outer corner
    263,  # right eye outer corner
    61,   # left mouth corner
    291,  # right mouth corner
)


# ---------------------------------------------------------------------------
# Attention / drowsiness thresholds
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class AttentionConfig:
    """Behavioral thresholds that drive DriverState transitions.

    Units
    -----
    - EAR / MAR: dimensionless ratios derived from landmark distances.
    - Durations: seconds of continuous condition before promoting a state.
    - Angles: degrees (yaw / pitch / roll from solvePnP).

    False-positive strategy
    -----------------------
    Eye blinks are short (~100–400 ms). Requiring eyes-closed for
    ``drowsy_eye_closed_seconds`` filters blinks. ``sleeping`` requires a
    longer hold so a brief droop does not scream "asleep."

    Squinting often lowers EAR enough to look "closed" while the iris is
    still geometrically inside the eyelid aperture. When
    ``require_hidden_iris_for_sleeping`` is True, Sleeping also requires
    both irises to fail the aperture visibility check.
    """

    # Eyes considered closed when EAR falls below this value.
    ear_closed_threshold: float = 0.21

    # Sustain closed-eye EAR this long before labeling Drowsy.
    drowsy_eye_closed_seconds: float = 1.5

    # Sustain closed-eye EAR this long before escalating to Sleeping.
    sleeping_eye_closed_seconds: float = 3.0

    # If True, Sleeping requires low EAR long enough AND both irises hidden.
    # Squints often keep the iris inside the lid opening, so this blocks
    # many false Sleeping alerts while still allowing Drowsy.
    require_hidden_iris_for_sleeping: bool = True

    # Minimum eyelid gap as a fraction of eye width before an iris can be
    # considered "inside an open aperture." Below this, lids are treated as
    # sealed (iris not visible).
    iris_min_aperture_ratio: float = 0.08

    # Iris center must lie this far inside the upper/lower lid band
    # (fraction of the vertical aperture) to count as visible.
    iris_aperture_margin: float = 0.12

    # Mouth considered open (yawn candidate) when MAR exceeds this value.
    mar_yawn_threshold: float = 0.65

    # Sustain open-mouth MAR this long before labeling Yawning.
    yawn_min_seconds: float = 1.5

    # Absolute yaw beyond this (degrees) counts as looking left / right.
    yaw_distraction_degrees: float = 25.0

    # Subtracted from measured pitch before classification / HUD display.
    # Laptop webcams sit below eye level, so "looking at the camera" often
    # reads as a large positive pitch. Set this near the Pitch= value you see
    # while facing the camera squarely (try 15–35).
    pitch_bias_degrees: float = 40.0

    # Pitch (after bias) above this counts as looking down.
    # This is relative to the biased neutral, not the raw solvePnP angle.
    pitch_down_degrees: float = 15.0

    # Pitch (after bias) below this counts as looking up.
    pitch_up_degrees: float = -15.0

    # If left/right labels feel mirrored for your camera, set True.
    invert_yaw: bool = True

    # If up/down labels feel inverted for your camera, set True.
    invert_pitch: bool = True


# ---------------------------------------------------------------------------
# Overlay / visualization
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class OverlayConfig:
    """BGR colors and UI labels for the live video window.

    OpenCV uses BGR, not RGB — keep that in mind if you copy colors from a
    design tool.
    """

    color_safe: tuple[int, int, int] = (80, 200, 80)       # green-ish
    color_warning: tuple[int, int, int] = (0, 200, 255)    # amber
    color_danger: tuple[int, int, int] = (40, 40, 220)     # red
    color_info: tuple[int, int, int] = (240, 240, 240)     # near-white
    color_landmark: tuple[int, int, int] = (0, 255, 255)   # yellow

    font_scale: float = 0.6
    font_thickness: int = 2
    panel_margin: int = 12


# ---------------------------------------------------------------------------
# Aggregated runtime config
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class AppConfig:
    """Root config object passed into the application entrypoint."""

    camera: CameraConfig = CameraConfig()
    face_mesh: FaceMeshConfig = FaceMeshConfig()
    attention: AttentionConfig = AttentionConfig()
    overlay: OverlayConfig = OverlayConfig()
    log_path: Path = DEFAULT_LOG_PATH
    # Skip CSV rows for unsafe/notable bouts shorter than this (seconds).
    min_log_duration_seconds: float = 3.0
    window_name: str = "Driver Monitoring System"


# Default singleton used by main.py unless overridden (e.g. in tests).
DEFAULT_CONFIG: Final[AppConfig] = AppConfig()

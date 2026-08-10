"""UI-facing driver monitoring snapshot.

This module is the **contract** between the computer-vision worker thread and
the PySide6 widgets. The UI must not import MediaPipe, OpenCV capture code,
or the fusion estimators directly for routine updates — it consumes
``DriverSnapshot`` instances only.

Naming note
-----------
The CV package already defines ``state.DriverState`` as an enum
(Attentive / Distracted / …). This module intentionally uses
``DriverSnapshot`` for the per-frame DTO to avoid that clash.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from state import DriverState, DriverStatus


@dataclass(frozen=True, slots=True)
class DriverSnapshot:
    """One frame of monitoring data packaged for the desktop UI.

    Attributes
    ----------
    status:
        High-level fused label (``DriverState`` enum from the CV layer).
    status_text:
        Display string, typically ``status.value`` (e.g. ``\"Attentive\"``).
    reason:
        Short fusion reason from ``DriverStatus`` (useful in a subtitle).
    ear / mar:
        Latest eye / mouth aspect ratios. ``None`` when no face was found.
    yaw / pitch / roll:
        Head-pose angles in degrees. ``None`` when pose was unavailable.
    head_direction:
        Coarse looking label (e.g. ``looking_forward``), or ``None``.
    fps:
        Capture / pipeline FPS estimate for the HUD.
    frame_bgr:
        OpenCV BGR image for this frame. The camera widget converts this to
        a ``QImage``. May be a copy owned by the snapshot — treat as
        read-only in the UI thread.
    face_detected:
        Convenience flag for the status panel.
    """

    status: DriverState
    status_text: str
    reason: str
    ear: Optional[float]
    mar: Optional[float]
    yaw: Optional[float]
    pitch: Optional[float]
    roll: Optional[float]
    head_direction: Optional[str]
    fps: float
    frame_bgr: np.ndarray
    face_detected: bool

    @classmethod
    def from_cv(
        cls,
        *,
        status: DriverStatus,
        frame_bgr: np.ndarray,
        fps: float,
    ) -> DriverSnapshot:
        """Build a UI snapshot from existing CV outputs.

        Parameters
        ----------
        status:
            Fused ``DriverStatus`` from ``DriverStateEstimator``.
        frame_bgr:
            BGR frame to display (copied so the worker can reuse buffers).
        fps:
            Current FPS estimate from the capture layer.
        """
        eye = status.eye
        mouth = status.mouth
        head = status.head

        return cls(
            status=status.state,
            status_text=status.state.value,
            reason=status.reason,
            ear=None if eye is None else eye.ear,
            mar=None if mouth is None else mouth.mar,
            yaw=None if head is None else head.yaw_degrees,
            pitch=None if head is None else head.pitch_degrees,
            roll=None if head is None else head.roll_degrees,
            head_direction=None if head is None else head.direction.value,
            fps=fps,
            frame_bgr=np.ascontiguousarray(frame_bgr.copy()),
            face_detected=eye is not None and mouth is not None and head is not None,
        )

    @classmethod
    def placeholder(cls, frame_bgr: np.ndarray, fps: float = 0.0) -> DriverSnapshot:
        """Return a neutral snapshot when monitoring is idle or starting."""
        return cls(
            status=DriverState.ATTENTIVE,
            status_text="Idle",
            reason="camera_stopped",
            ear=None,
            mar=None,
            yaw=None,
            pitch=None,
            roll=None,
            head_direction=None,
            fps=fps,
            frame_bgr=np.ascontiguousarray(frame_bgr.copy()),
            face_detected=False,
        )

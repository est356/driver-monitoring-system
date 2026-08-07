"""Fuse eye / mouth / head metrics into a single driver state.

Phase 6 turns low-level detectors into one label the HUD (and later the
event logger) can consume. Keep priority rules here so feature modules stay
about geometry and timing, not product policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from attention import (
    EyeMetrics,
    HeadDirection,
    HeadPoseMetrics,
    MouthMetrics,
)


class DriverState(str, Enum):
    """High-level driver attention state for the portfolio DMS."""

    ATTENTIVE = "Attentive"
    DISTRACTED = "Distracted"
    DROWSY = "Drowsy"
    SLEEPING = "Sleeping"
    YAWNING = "Yawning"


@dataclass(slots=True)
class DriverStatus:
    """Fused assessment for one frame.

    Attributes
    ----------
    state:
        Winning ``DriverState`` after priority rules.
    reason:
        Short human-readable explanation (useful on the HUD and in logs).
    eye:
        Latest eye metrics, or ``None`` if no face this frame.
    mouth:
        Latest mouth metrics, or ``None`` if no face this frame.
    head:
        Latest head-pose metrics, or ``None`` if no face this frame.
    """

    state: DriverState
    reason: str
    eye: Optional[EyeMetrics]
    mouth: Optional[MouthMetrics]
    head: Optional[HeadPoseMetrics]


class DriverStateEstimator:
    """Combine analyzer outputs into one ``DriverStatus``.

    Priority policy (highest severity first)
    ---------------------------------------
    1. ``Sleeping``  — sustained eye closure + iris-hidden gate from Phase 3
    2. ``Drowsy``    — sustained low EAR
    3. ``Distracted``— head looking left / right / down (not up/forward)
    4. ``Yawning``   — sustained high MAR
    5. ``Attentive`` — default when none of the above fire

    Missing face
    ------------
    If any required metrics are ``None`` (face lost), we return
    ``Distracted`` with reason ``face_not_detected``. A real vehicle stack
    might use a dedicated ``Unknown`` state; for this portfolio demo,
    treating a missing face as unsafe is the conservative choice.
    """

    def update(
        self,
        eye: Optional[EyeMetrics],
        mouth: Optional[MouthMetrics],
        head: Optional[HeadPoseMetrics],
    ) -> DriverStatus:
        """Return the fused driver status for this frame."""
        if eye is None or mouth is None or head is None:
            return DriverStatus(
                state=DriverState.DISTRACTED,
                reason="face_not_detected",
                eye=eye,
                mouth=mouth,
                head=head,
            )

        if eye.is_sleeping:
            return DriverStatus(
                state=DriverState.SLEEPING,
                reason=f"eyes_closed_{eye.closed_duration_s:.1f}s_iris_hidden",
                eye=eye,
                mouth=mouth,
                head=head,
            )

        if eye.is_drowsy:
            return DriverStatus(
                state=DriverState.DROWSY,
                reason=f"eyes_closed_{eye.closed_duration_s:.1f}s",
                eye=eye,
                mouth=mouth,
                head=head,
            )

        if self._is_distracted_head(head):
            return DriverStatus(
                state=DriverState.DISTRACTED,
                reason=head.direction.value,
                eye=eye,
                mouth=mouth,
                head=head,
            )

        if mouth.is_yawning:
            return DriverStatus(
                state=DriverState.YAWNING,
                reason=f"mouth_open_{mouth.open_duration_s:.1f}s",
                eye=eye,
                mouth=mouth,
                head=head,
            )

        return DriverStatus(
            state=DriverState.ATTENTIVE,
            reason="eyes_open_looking_forward",
            eye=eye,
            mouth=mouth,
            head=head,
        )

    @staticmethod
    def _is_distracted_head(head: HeadPoseMetrics) -> bool:
        """True when head pose indicates attention away from the road ahead.

        ``looking_up`` is ignored for distraction in this demo (can be a
        mirror check or stretch). Left / right / down count as distracted.
        """
        return head.direction in {
            HeadDirection.LEFT,
            HeadDirection.RIGHT,
            HeadDirection.DOWN,
        }

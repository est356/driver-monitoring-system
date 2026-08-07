"""Pure geometry helpers for the Driver Monitoring System.

These functions have no camera, MediaPipe, or OpenCV drawing dependencies.
That makes them easy to unit-test and reuse from attention / overlay code.

Helpers include Eye Aspect Ratio (EAR), iris-aperture checks, and Mouth
Aspect Ratio (MAR).
"""

from __future__ import annotations

import numpy as np


def euclidean_distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Return the Euclidean distance between two 2D (or ND) points.

    Parameters
    ----------
    point_a, point_b:
        Coordinate vectors with the same shape, e.g. ``(2,)`` for pixel
        ``(u, v)`` pairs.
    """
    diff = point_a.astype(np.float64) - point_b.astype(np.float64)
    return float(np.linalg.norm(diff))


def eye_aspect_ratio(eye_points: np.ndarray) -> float:
    """Compute the Eye Aspect Ratio (EAR) for one eye.

    Algorithm (Soukupová & Čech, 2016 — classic blink / drowsiness feature)
    ---------------------------------------------------------------------
    Represent one eye with six landmark points ordered as:

        p1 ----- p2
        |         |
        p0       p3
        |         |
        p5 ----- p4

    where:
    - ``p0`` / ``p3`` are the outer / inner eye corners (horizontal span)
    - ``p1`` / ``p2`` are upper-lid points
    - ``p5`` / ``p4`` are lower-lid points

    EAR is the average of the two vertical lid distances, normalized by the
    horizontal eye width:

        EAR = (|p1 - p5| + |p2 - p4|) / (2 * |p0 - p3|)

    Why a ratio?
        When the driver moves closer to or farther from the camera, absolute
        pixel distances grow/shrink together. Dividing cancels most of that
        scale change so an open/closed threshold stays meaningful.

    Parameters
    ----------
    eye_points:
        Array of shape ``(6, 2)`` in the order ``[p0, p1, p2, p3, p4, p5]``.
        Pixel coordinates are typical; normalized coords also work as long as
        both axes use a consistent scale.

    Returns
    -------
    float
        EAR value. Larger ⇒ eye more open. Returns ``0.0`` if the horizontal
        width is degenerate (avoids divide-by-zero).
    """
    if eye_points.shape != (6, 2):
        raise ValueError(
            f"eye_points must have shape (6, 2); got {eye_points.shape}."
        )

    p0, p1, p2, p3, p4, p5 = eye_points

    vertical_1 = euclidean_distance(p1, p5)
    vertical_2 = euclidean_distance(p2, p4)
    horizontal = euclidean_distance(p0, p3)

    if horizontal <= 1e-6:
        return 0.0

    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def average_ear(left_ear: float, right_ear: float) -> float:
    """Return the mean EAR of both eyes.

    Averaging reduces single-eye noise (e.g. one eye partially occluded by
    hair, glasses glare on one side, or slight asymmetric blinking).
    """
    return float((left_ear + right_ear) / 2.0)


def extract_points(
    landmarks_px: np.ndarray,
    indices: tuple[int, ...],
) -> np.ndarray:
    """Select landmark rows by index into a ``(len(indices), 2)`` array.

    Parameters
    ----------
    landmarks_px:
        Full face mesh in pixel space, shape ``(N, 2)``.
    indices:
        Landmark indices to extract, e.g. ``LEFT_EYE_INDICES`` from config.
    """
    if landmarks_px.ndim != 2 or landmarks_px.shape[1] != 2:
        raise ValueError(
            f"landmarks_px must have shape (N, 2); got {landmarks_px.shape}."
        )

    max_index = int(np.max(indices)) if indices else -1
    if max_index >= landmarks_px.shape[0]:
        raise IndexError(
            f"Landmark index {max_index} out of range for mesh with "
            f"{landmarks_px.shape[0]} points."
        )

    return landmarks_px[list(indices)].astype(np.float64, copy=False)


def iris_in_eye_aperture(
    eye_points: np.ndarray,
    iris_center: np.ndarray,
    *,
    min_aperture_ratio: float = 0.08,
    margin: float = 0.12,
) -> bool:
    """Return True if the iris center looks geometrically inside an open eye.

    Algorithm
    ---------
    Using the same 6 EAR eye points:

        p1 ----- p2   upper lid
        p0       p3   corners
        p5 ----- p4   lower lid

    1. Estimate the upper-lid midpoint ``(p1+p2)/2`` and lower-lid midpoint
       ``(p5+p4)/2``.
    2. Measure vertical aperture ``gap = lower_y - upper_y`` (image ``y``
       grows downward).
    3. Normalize gap by eye width ``|p0-p3|``. If that ratio is tiny, the
       lids are treated as sealed → iris is not considered visible.
    4. Otherwise require the iris ``y`` to lie strictly inside the lid gap,
       inset by ``margin`` so points sitting on the closed slit do not count.

    Why this helps
    --------------
    Squinting lowers EAR (lids closer) but often keeps the iris between the
    lids. Fully closed eyes collapse the aperture, so this returns False and
    Sleeping can be allowed. This is a geometric heuristic, not true iris
    segmentation.
    """
    if eye_points.shape != (6, 2):
        raise ValueError(
            f"eye_points must have shape (6, 2); got {eye_points.shape}."
        )
    iris = np.asarray(iris_center, dtype=np.float64).reshape(2)

    p0, p1, p2, p3, p4, p5 = eye_points.astype(np.float64, copy=False)
    upper = (p1 + p2) / 2.0
    lower = (p5 + p4) / 2.0
    eye_width = euclidean_distance(p0, p3)
    if eye_width <= 1e-6:
        return False

    gap = float(lower[1] - upper[1])
    if gap <= min_aperture_ratio * eye_width:
        return False

    # Fraction of the way from upper lid to lower lid.
    t = (float(iris[1]) - float(upper[1])) / gap
    return bool(margin < t < (1.0 - margin))


def mouth_aspect_ratio(mouth_points: np.ndarray) -> float:
    """Compute the Mouth Aspect Ratio (MAR) for yawn detection.

    Algorithm
    ---------
    Use four mouth landmarks ordered as:

        mouth_points[0] = upper lip
        mouth_points[1] = lower lip
        mouth_points[2] = left mouth corner
        mouth_points[3] = right mouth corner

    Then:

        MAR = |upper - lower| / |left - right|

    Interpretation
    --------------
    - Mouth mostly closed / talking lightly → smaller MAR
    - Wide open yawn → larger MAR

    As with EAR, dividing by mouth width makes the feature more robust when
    the driver moves closer to or farther from the camera.

    Parameters
    ----------
    mouth_points:
        Array of shape ``(4, 2)`` in the order above (see ``MOUTH_INDICES``).

    Returns
    -------
    float
        MAR value. Returns ``0.0`` if mouth width is degenerate.
    """
    if mouth_points.shape != (4, 2):
        raise ValueError(
            f"mouth_points must have shape (4, 2); got {mouth_points.shape}."
        )

    upper, lower, left, right = mouth_points
    vertical = euclidean_distance(upper, lower)
    horizontal = euclidean_distance(left, right)
    if horizontal <= 1e-6:
        return 0.0
    return float(vertical / horizontal)


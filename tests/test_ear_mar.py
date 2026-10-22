"""Unit tests for the Eye Aspect Ratio and Mouth Aspect Ratio helpers."""

import numpy as np
import pytest

from utils import average_ear, eye_aspect_ratio, mouth_aspect_ratio


def _eye(*points: tuple[float, float]) -> np.ndarray:
    """Six eye landmarks in ``[p0, p1, p2, p3, p4, p5]`` order."""
    return np.asarray(points, dtype=np.float64)


def _mouth(*points: tuple[float, float]) -> np.ndarray:
    """Four mouth landmarks: upper, lower, left corner, right corner."""
    return np.asarray(points, dtype=np.float64)


# Open eye: vertical spans of 2 and 2, horizontal width of 4.
# EAR = (2 + 2) / (2 * 4) = 0.5
OPEN_EYE = _eye(
    (0.0, 0.0),
    (1.0, -1.0),
    (3.0, -1.0),
    (4.0, 0.0),
    (3.0, 1.0),
    (1.0, 1.0),
)

# Closed lids sit on the corner line, so both vertical distances are 0.
CLOSED_EYE = _eye(
    (0.0, 0.0),
    (1.0, 0.0),
    (3.0, 0.0),
    (4.0, 0.0),
    (3.0, 0.0),
    (1.0, 0.0),
)

# Open mouth: lip gap 2, corner width 4. MAR = 2 / 4 = 0.5
OPEN_MOUTH = _mouth(
    (0.0, 0.0),
    (0.0, 2.0),
    (-2.0, 1.0),
    (2.0, 1.0),
)


def test_eye_aspect_ratio_open_eye() -> None:
    assert eye_aspect_ratio(OPEN_EYE) == pytest.approx(0.5)


def test_eye_aspect_ratio_uses_euclidean_lid_distance() -> None:
    # Each lid pair is a 3-4-5 triangle, so the verticals are 5, not the y delta.
    # Horizontal corners are 10 apart. EAR = (5 + 5) / (2 * 10) = 0.5
    eye = _eye(
        (0.0, 0.0),
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 0.0),
        (13.0, 4.0),
        (3.0, 4.0),
    )
    assert eye_aspect_ratio(eye) == pytest.approx(0.5)


def test_eye_aspect_ratio_closed_eye_is_zero() -> None:
    assert eye_aspect_ratio(CLOSED_EYE) == pytest.approx(0.0)


def test_eye_aspect_ratio_is_scale_and_translation_invariant() -> None:
    moved = OPEN_EYE * 7.5 + np.array([40.0, -12.0])
    assert eye_aspect_ratio(moved) == pytest.approx(eye_aspect_ratio(OPEN_EYE))


def test_eye_aspect_ratio_degenerate_width_returns_zero() -> None:
    collapsed = OPEN_EYE.copy()
    collapsed[:, 0] = 0.0
    assert eye_aspect_ratio(collapsed) == 0.0


def test_eye_aspect_ratio_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(6, 2\)"):
        eye_aspect_ratio(np.zeros((5, 2)))


def test_average_ear_means_both_eyes() -> None:
    assert average_ear(0.22, 0.38) == pytest.approx(0.30)
    assert average_ear(0.0, 0.0) == pytest.approx(0.0)


def test_mouth_aspect_ratio_open_mouth() -> None:
    assert mouth_aspect_ratio(OPEN_MOUTH) == pytest.approx(0.5)


def test_mouth_aspect_ratio_uses_euclidean_lip_distance() -> None:
    # Lip gap is a 3-4-5 segment; corners are 8 apart. MAR = 5 / 8
    mouth = _mouth(
        (0.0, 0.0),
        (3.0, 4.0),
        (0.0, 0.0),
        (8.0, 0.0),
    )
    assert mouth_aspect_ratio(mouth) == pytest.approx(5.0 / 8.0)


def test_mouth_aspect_ratio_closed_mouth_is_zero() -> None:
    closed = _mouth(
        (0.0, 1.0),
        (0.0, 1.0),
        (-3.0, 1.0),
        (3.0, 1.0),
    )
    assert mouth_aspect_ratio(closed) == pytest.approx(0.0)


def test_mouth_aspect_ratio_is_scale_and_translation_invariant() -> None:
    moved = OPEN_MOUTH * 3.0 + np.array([-9.0, 15.0])
    assert mouth_aspect_ratio(moved) == pytest.approx(mouth_aspect_ratio(OPEN_MOUTH))


def test_mouth_aspect_ratio_degenerate_width_returns_zero() -> None:
    collapsed = OPEN_MOUTH.copy()
    collapsed[2] = collapsed[3]
    assert mouth_aspect_ratio(collapsed) == 0.0


def test_mouth_aspect_ratio_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(4, 2\)"):
        mouth_aspect_ratio(np.zeros((6, 2)))

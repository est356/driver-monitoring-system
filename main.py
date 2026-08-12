"""Phase 8 entrypoint: fused DriverState HUD + CSV event logging.

Run from the project root (venv activated):

    python main.py

Press ``q`` in the video window to quit.

Events are appended to ``logs/events.csv`` when unsafe / notable state
episodes end (Distracted, Drowsy, Sleeping, Yawning).
"""

from __future__ import annotations

import sys
from typing import Optional

import cv2
import numpy as np

from attention import (
    EyeAttentionAnalyzer,
    EyeMetrics,
    HeadDirection,
    HeadPoseAnalyzer,
    HeadPoseMetrics,
    MouthAttentionAnalyzer,
    MouthMetrics,
)
from camera import Camera, CameraError
from config import (
    DEFAULT_CONFIG,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_INDICES,
    MOUTH_INDICES,
    RIGHT_EYE_INDICES,
    OverlayConfig,
)
from detector import FaceDetectionResult, FaceDetector
from event_logger import EventLogger
from state import DriverState, DriverStateEstimator, DriverStatus
from utils import extract_points


def state_color(state: DriverState, overlay: OverlayConfig) -> tuple[int, int, int]:
    """Map driver state to a HUD color (safe / warning / danger)."""
    if state == DriverState.ATTENTIVE:
        return overlay.color_safe
    if state in (DriverState.YAWNING, DriverState.DISTRACTED):
        return overlay.color_warning
    return overlay.color_danger  # Drowsy / Sleeping


def draw_fps(frame: np.ndarray, fps: float, overlay: OverlayConfig) -> None:
    """Draw the current FPS estimate in the top-left corner."""
    label = f"FPS: {fps:5.1f}" if fps > 0.0 else "FPS: --"
    cv2.putText(
        frame,
        label,
        (overlay.panel_margin, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        overlay.font_scale,
        overlay.color_info,
        overlay.font_thickness,
        cv2.LINE_AA,
    )


def draw_driver_status(
    frame: np.ndarray,
    status: DriverStatus,
    overlay: OverlayConfig,
) -> None:
    """Draw the fused driver state as the primary HUD banner."""
    color = state_color(status.state, overlay)
    margin = overlay.panel_margin

    # Thin colored bar under the top edge so state is readable at a glance.
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 8), color, thickness=-1)

    cv2.putText(
        frame,
        f"STATUS: {status.state.value}",
        (margin, frame.shape[0] - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        overlay.font_scale + 0.35,
        color,
        overlay.font_thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"reason: {status.reason}",
        (margin, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        overlay.font_scale - 0.05,
        overlay.color_info,
        max(1, overlay.font_thickness - 1),
        cv2.LINE_AA,
    )


def draw_feature_landmarks(
    frame: np.ndarray,
    landmarks_px: np.ndarray,
    overlay: OverlayConfig,
) -> None:
    """Emphasize EAR, MAR, and head-pose landmark subsets on the mesh."""
    for indices in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
        points = extract_points(landmarks_px, indices)
        for u, v in points:
            cv2.circle(
                frame,
                (int(u), int(v)),
                radius=3,
                color=overlay.color_safe,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

    mouth_points = extract_points(landmarks_px, MOUTH_INDICES)
    for u, v in mouth_points:
        cv2.circle(
            frame,
            (int(u), int(v)),
            radius=3,
            color=overlay.color_warning,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    head_points = extract_points(landmarks_px, HEAD_POSE_LANDMARK_INDICES)
    for u, v in head_points:
        cv2.circle(
            frame,
            (int(u), int(v)),
            radius=4,
            color=overlay.color_danger,
            thickness=1,
            lineType=cv2.LINE_AA,
        )


def draw_face_overlay(
    frame: np.ndarray,
    result: FaceDetectionResult,
    overlay: OverlayConfig,
) -> None:
    """Draw the full mesh plus face detection status."""
    margin = overlay.panel_margin

    if not result.detected or result.landmarks_px is None:
        cv2.putText(
            frame,
            "Face: not detected",
            (margin, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            overlay.font_scale,
            overlay.color_warning,
            overlay.font_thickness,
            cv2.LINE_AA,
        )
        return

    for u, v in result.landmarks_px:
        cv2.circle(
            frame,
            (int(u), int(v)),
            radius=1,
            color=overlay.color_landmark,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

    draw_feature_landmarks(frame, result.landmarks_px, overlay)

    cv2.putText(
        frame,
        f"Face: detected  conf={result.confidence:.2f}",
        (margin, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        overlay.font_scale,
        overlay.color_safe,
        overlay.font_thickness,
        cv2.LINE_AA,
    )


def _draw_text_lines(
    frame: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    overlay: OverlayConfig,
    start_y: int,
) -> int:
    """Draw HUD text lines and return the next free y position."""
    margin = overlay.panel_margin
    y = start_y
    for text, color in lines:
        cv2.putText(
            frame,
            text,
            (margin, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            overlay.font_scale,
            color,
            overlay.font_thickness,
            cv2.LINE_AA,
        )
        y += 30
    return y


def draw_eye_overlay(
    frame: np.ndarray,
    metrics: Optional[EyeMetrics],
    overlay: OverlayConfig,
) -> int:
    """Draw EAR / drowsiness HUD. Returns the next free text y-position."""
    y = 90

    if metrics is None:
        return _draw_text_lines(frame, [("EAR: --", overlay.color_info)], overlay, y) + 10

    if metrics.is_sleeping:
        status = "SLEEPING"
        color = overlay.color_danger
    elif metrics.is_drowsy:
        status = "DROWSY"
        color = overlay.color_danger
    elif metrics.eyes_closed:
        status = "Eyes closed (blink?)"
        color = overlay.color_warning
    else:
        status = "Eyes open"
        color = overlay.color_safe

    iris_label = "visible" if metrics.iris_visible else "hidden"
    iris_color = (
        overlay.color_warning if metrics.iris_visible and metrics.eyes_closed
        else overlay.color_info
    )

    y = _draw_text_lines(
        frame,
        [
            (f"EAR: {metrics.ear:.3f}  (L={metrics.left_ear:.3f} R={metrics.right_ear:.3f})",
             overlay.color_info),
            (f"Closed for: {metrics.closed_duration_s:.2f}s", overlay.color_info),
            (f"Iris: {iris_label}", iris_color),
            (f"Eyes: {status}", color),
        ],
        overlay,
        y,
    )
    return y + 15


def draw_mouth_overlay(
    frame: np.ndarray,
    metrics: Optional[MouthMetrics],
    overlay: OverlayConfig,
    start_y: int,
) -> int:
    """Draw MAR / yawning HUD. Returns the next free text y-position."""
    if metrics is None:
        return _draw_text_lines(
            frame, [("MAR: --", overlay.color_info)], overlay, start_y
        ) + 10

    if metrics.is_yawning:
        status = "Yawning"
        color = overlay.color_warning
    elif metrics.mouth_open:
        status = "Mouth open (talking?)"
        color = overlay.color_info
    else:
        status = "Mouth closed"
        color = overlay.color_safe

    y = _draw_text_lines(
        frame,
        [
            (f"MAR: {metrics.mar:.3f}", overlay.color_info),
            (f"Open for: {metrics.open_duration_s:.2f}s", overlay.color_info),
            (f"Mouth: {status}", color),
        ],
        overlay,
        start_y,
    )
    return y + 15


def draw_head_overlay(
    frame: np.ndarray,
    metrics: Optional[HeadPoseMetrics],
    overlay: OverlayConfig,
    start_y: int,
) -> None:
    """Draw yaw / pitch / roll and looking-direction HUD."""
    if metrics is None:
        _draw_text_lines(frame, [("Head: --", overlay.color_info)], overlay, start_y)
        return

    direction = metrics.direction
    if direction == HeadDirection.FORWARD:
        dir_color = overlay.color_safe
    elif direction in (HeadDirection.LEFT, HeadDirection.RIGHT, HeadDirection.DOWN):
        dir_color = overlay.color_warning
    else:
        dir_color = overlay.color_info

    _draw_text_lines(
        frame,
        [
            (
                f"Yaw={metrics.yaw_degrees:+6.1f}  "
                f"Pitch={metrics.pitch_degrees:+6.1f}  "
                f"Roll={metrics.roll_degrees:+6.1f}",
                overlay.color_info,
            ),
            (f"Head: {direction.value}", dir_color),
        ],
        overlay,
        start_y,
    )


def run() -> int:
    """Open camera + detectors and run the Phase 8 logged state loop."""
    config = DEFAULT_CONFIG
    eye_analyzer = EyeAttentionAnalyzer(config.attention)
    mouth_analyzer = MouthAttentionAnalyzer(config.attention)
    head_analyzer = HeadPoseAnalyzer(config.attention)
    state_estimator = DriverStateEstimator()

    try:
        with (
            Camera(config.camera) as camera,
            FaceDetector(config.face_mesh) as detector,
            EventLogger(
                config.log_path,
                min_duration_seconds=config.min_log_duration_seconds,
            ) as event_logger,
        ):
            print(
                f"Camera open: index={config.camera.device_index} "
                f"size={camera.actual_width}x{camera.actual_height}"
            )
            print("Phase 8 DriverState + event log ready. Press 'q' to quit.")
            print(f"Logging episodes to: {event_logger.path}")
            print("Priority: Sleeping > Drowsy > Distracted > Yawning > Attentive")

            for packet in camera.frames():
                frame = packet.image
                detection = detector.detect(frame)

                eye_metrics: Optional[EyeMetrics]
                mouth_metrics: Optional[MouthMetrics]
                head_metrics: Optional[HeadPoseMetrics]
                if detection.detected and detection.landmarks_px is not None:
                    eye_metrics = eye_analyzer.update(
                        detection.landmarks_px,
                        packet.timestamp,
                    )
                    mouth_metrics = mouth_analyzer.update(
                        detection.landmarks_px,
                        packet.timestamp,
                    )
                    head_metrics = head_analyzer.update(
                        detection.landmarks_px,
                        detection.image_width,
                        detection.image_height,
                    )
                else:
                    eye_analyzer.reset()
                    mouth_analyzer.reset()
                    eye_metrics = None
                    mouth_metrics = None
                    head_metrics = None

                status = state_estimator.update(eye_metrics, mouth_metrics, head_metrics)
                event_logger.update(status.state, packet.timestamp)

                draw_face_overlay(frame, detection, config.overlay)
                next_y = draw_eye_overlay(frame, eye_metrics, config.overlay)
                next_y = draw_mouth_overlay(frame, mouth_metrics, config.overlay, next_y)
                draw_head_overlay(frame, head_metrics, config.overlay, next_y)
                draw_driver_status(frame, status, config.overlay)
                draw_fps(frame, packet.fps, config.overlay)

                cv2.imshow(config.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        print(
            "Hint: try changing CameraConfig.device_index in config.py "
            "(0 = built-in webcam, 1+ = Continuity Camera / virtual cams).",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        print(
            "Hint: pip install mediapipe opencv-python numpy",
            file=sys.stderr,
        )
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())

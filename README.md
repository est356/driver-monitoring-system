# Driver Monitoring System

Real-time desktop driver monitoring in Python. A webcam (or Continuity Camera / phone virtual cam) feed is analyzed with **MediaPipe Face Landmarker** and classical geometry (EAR, MAR, `solvePnP` head pose) to classify the driver as **Attentive**, **Distracted**, **Drowsy**, **Sleeping**, or **Yawning**.

---

## Features

- Live camera capture with FPS overlay and graceful camera errors
- Face mesh landmarks (MediaPipe Tasks Face Landmarker)
- **EAR** eye-closure tracking with duration-based drowsiness / sleeping
- Iris-in-aperture check to reduce squint → Sleeping false positives
- **MAR** yawn detection with sustained open-mouth timing
- Head pose via OpenCV **`solvePnP`** (yaw / pitch / roll)
- Fused **`DriverState`** with a clear priority policy
- Color-coded HUD overlays
- CSV episode log (`timestamp`, `event`, `duration`) for notable states ≥ 1.0 s

---

## Requirements

- macOS / Linux / Windows
- Python **3.12+**
- Webcam (index `0`) or phone camera exposed as a virtual device (e.g. Continuity Camera → try index `1`)

---

## Installation

```bash
cd driver-monitoring-system
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On first run, the Face Landmarker model (`models/face_landmarker.task`) is downloaded automatically if missing (~3.6 MB).

Grant **Camera** permission to Terminal / your IDE if the OS prompts you.

---

## Running

```bash
python main.py
```

Press **`q`** in the video window to quit.

Useful `config.py` knobs:

| Setting                                       | Purpose                                                    |
| --------------------------------------------- | ---------------------------------------------------------- |
| `CameraConfig.device_index`                   | `0` laptop cam, `1`/`2` Continuity Camera / virtual cams   |
| `AttentionConfig.ear_closed_threshold`        | EAR below this ⇒ eyes closed                               |
| `AttentionConfig.mar_yawn_threshold`          | MAR above this ⇒ mouth open                                |
| `AttentionConfig.pitch_bias_degrees`          | Resting pitch when facing the camera (laptop cams sit low) |
| `AttentionConfig.invert_yaw` / `invert_pitch` | Fix mirrored up/down or left/right labels                  |
| `AppConfig.log_path`                          | Default `logs/events.csv`                                  |

Event log example:

```csv
timestamp,event,duration
2026-08-05 20:28:11,Distracted,2.3
2026-08-05 20:29:04,Drowsy,1.8
```

---

## Architecture

```text
camera.py        → frames + FPS
detector.py      → MediaPipe Face Landmarker → landmarks
utils.py         → EAR / MAR / iris geometry (pure NumPy)
attention.py     → temporal eye / mouth trackers + solvePnP head pose
state.py         → fuse metrics → DriverState
event_logger.py  → CSV episodes
config.py        → thresholds, landmark indices, paths
main.py          → wire loop + HUD
```

Pipeline per frame:

```text
Frame → Face landmarks → EAR / MAR / Head pose
                       → DriverStateEstimator
                       → HUD overlay + EventLogger
```

**DriverState priority (highest first):**  
Sleeping → Drowsy → Distracted → Yawning → Attentive

---

## Algorithms

### Eye Aspect Ratio (EAR)

Classic 6-point blink / drowsiness feature (Soukupová & Čech, 2016):

```text
EAR = (|p1−p5| + |p2−p4|) / (2 · |p0−p3|)
```

Both eyes are averaged. Eyes closed when `EAR < threshold`. **Drowsy** / **Sleeping** require sustained closure in **seconds** (not frame counts) so the logic stays stable if FPS drops. Sleeping also requires both irises to fail a geometric aperture check (helps reject long squints).

### Mouth Aspect Ratio (MAR)

```text
MAR = |upper−lower| / |left_corner−right_corner|
```

**Yawning** when MAR stays above threshold for a configured hold time (filters short speech).

### Head pose (`solvePnP`)

Six 2D mesh points are matched to an approximate 3D face model (mm). OpenCV `solvePnP` recovers rotation; Euler angles yield yaw / pitch / roll. Coarse labels: looking forward / left / right / down / up. Pitch bias compensates for laptop cameras mounted below eye level.

---

## Project layout

```text
driver-monitoring-system/
├── main.py
├── camera.py
├── detector.py
├── attention.py
├── state.py
├── event_logger.py
├── utils.py
├── config.py
├── requirements.txt
├── README.md
├── models/                 # face_landmarker.task (auto-downloaded)
├── logs/                   # events.csv (created at runtime)
└── tests/                  # unit tests (optional)
```

---

## Screenshots

![HUD attentive placeholder](docs/screenshots/attentive.png)

![HUD drowsy placeholder](docs/screenshots/drowsy.png)

![HUD distracted placeholder](docs/screenshots/distracted.png)

---

## Tests

Pure geometry helpers are intended for unit testing without a camera:

```bash
pytest
```

_(Add cases under `tests/` for EAR / MAR and state priority as you harden the project.)_

---

## Future improvements

- Per-user open-eye EAR / resting-pitch calibration wizard
- Temporal smoothing / hysteresis on `DriverState` to reduce chatter
- Audio or haptic alert hooks
- Calibrated camera intrinsics instead of the pinhole approximation
- Optional seat-belt / phone-use classifiers (still without heavy detectors if desired)
- Packaging as a small desktop app; CI with headless landmark fixture tests
- Embedded / Jetson or Raspberry Pi deployment notes for Formula Student–style stacks

---

## License / notes

Portfolio / educational project. MediaPipe Face Landmarker model and library are subject to Google’s MediaPipe terms. Tuned thresholds on one face + webcam; recalibrate before demos.

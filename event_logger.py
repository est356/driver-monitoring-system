"""CSV event logging for the Driver Monitoring System.

Records safety-relevant driver-state episodes as they complete, e.g.::

    2026-08-04 13:22:05,Drowsy,2.1

Design
------
We log when an episode **ends** (the fused state changes away from an
unsafe / notable state). That is the first moment we know the full
duration. Logging every frame would either omit duration or flood the file.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO

from state import DriverState


# States that create a log row when their bout finishes.
LOGGED_STATES: frozenset[DriverState] = frozenset(
    {
        DriverState.DISTRACTED,
        DriverState.DROWSY,
        DriverState.SLEEPING,
        DriverState.YAWNING,
    }
)


@dataclass(slots=True)
class _OpenEpisode:
    """In-progress bout of a single driver state."""

    state: DriverState
    started_monotonic: float
    started_wall: datetime


class EventLogger:
    """Append-only CSV logger for driver-state episodes.

    Example
    -------
    >>> logger = EventLogger(Path("logs/events.csv"), min_duration_seconds=3.0)
    >>> logger.open()
    >>> logger.update(DriverState.DROWSY, timestamp_monotonic=1.0)
    >>> logger.update(DriverState.ATTENTIVE, timestamp_monotonic=3.2)  # writes row
    >>> logger.close()
    """

    def __init__(self, csv_path: Path, *, min_duration_seconds: float) -> None:
        self._csv_path = csv_path
        self._min_duration_seconds = float(min_duration_seconds)
        self._file: Optional[TextIO] = None
        self._writer: Optional[csv.writer] = None
        self._episode: Optional[_OpenEpisode] = None

    @property
    def path(self) -> Path:
        """Return the CSV path this logger writes to."""
        return self._csv_path

    def open(self) -> None:
        """Create the log directory if needed and open the CSV for append."""
        if self._file is not None:
            return

        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self._csv_path.exists() or self._csv_path.stat().st_size == 0
        # newline="" is required by csv module docs on all platforms.
        self._file = self._csv_path.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        if is_new:
            self._writer.writerow(["timestamp", "event", "duration"])
            self._file.flush()

    def close(self) -> None:
        """Finalize any open episode and close the file handle.

        If the caller did not provide a final frame timestamp, duration is
        computed against ``time.monotonic()`` so quit-during-alert still logs
        a meaningful length instead of ``0.0``.
        """
        if self._episode is not None:
            self._finalize_episode(time.monotonic())
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def close_with_timestamp(self, timestamp_monotonic: float) -> None:
        """End any open episode using ``timestamp_monotonic``, then close."""
        self._finalize_episode(timestamp_monotonic)
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None

    def __enter__(self) -> EventLogger:
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.close()

    def update(self, state: DriverState, timestamp_monotonic: float) -> None:
        """Feed the current fused state for this frame.

        Parameters
        ----------
        state:
            Latest ``DriverState`` from ``DriverStateEstimator``.
        timestamp_monotonic:
            ``time.monotonic()``-style clock from the frame packet. Used only
            for duration math (not written to the CSV).
        """
        if self._writer is None:
            raise RuntimeError("EventLogger is not open. Call open() or use a with-block.")

        if self._episode is None:
            if state in LOGGED_STATES:
                self._episode = _OpenEpisode(
                    state=state,
                    started_monotonic=timestamp_monotonic,
                    started_wall=datetime.now(),
                )
            return

        # Same state continues — keep accumulating duration.
        if state == self._episode.state:
            return

        # State changed: close the previous bout, maybe open a new one.
        self._finalize_episode(timestamp_monotonic)
        if state in LOGGED_STATES:
            self._episode = _OpenEpisode(
                state=state,
                started_monotonic=timestamp_monotonic,
                started_wall=datetime.now(),
            )

    def _finalize_episode(self, timestamp_monotonic: float) -> None:
        if self._episode is None:
            return
        duration_s = max(0.0, float(timestamp_monotonic - self._episode.started_monotonic))
        self._write_episode(self._episode, duration_s=duration_s)
        self._episode = None

    def _write_episode(self, episode: _OpenEpisode, duration_s: float) -> None:
        assert self._writer is not None
        assert self._file is not None
        if duration_s < self._min_duration_seconds:
            return
        timestamp = episode.started_wall.strftime("%Y-%m-%d %H:%M:%S")
        self._writer.writerow(
            [
                timestamp,
                episode.state.value,
                f"{duration_s:.1f}",
            ]
        )
        self._file.flush()

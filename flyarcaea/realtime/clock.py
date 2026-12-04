"""One shared device-media to host-monotonic clock for audio and video.

Audio and video are never independently zeroed.  A single low-delay anchor
offset, estimated as ``min(host_receive - device_pts)`` over a rolling window,
maps both streams onto the same host scheduler clock.  The returned mapping is
used for injection deadlines only; perception keeps the original device PTS.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ClockState:
    ready: bool
    offset_ns: int | None
    media_epoch_ns: int | None
    epoch_host_ns: int | None
    observations: int
    video_anchors: int
    audio_anchors: int
    video_offset_ns: int | None
    audio_offset_ns: int | None
    av_offset_skew_ns: int | None
    pts_resets: int
    jitter_ns: int | None

    @property
    def skew_ms(self) -> float | None:
        return None if self.av_offset_skew_ns is None else self.av_offset_skew_ns / 1e6


class MediaClock:
    """Shared low-delay PTS -> host mapping with a rolling anchor window."""

    def __init__(self, *, window_seconds: float = 6.0, max_anchors: int = 512) -> None:
        if window_seconds <= 0 or max_anchors < 4:
            raise ValueError("clock window must be positive and max_anchors >= 4")
        self.window_ns = int(window_seconds * 1e9)
        self.max_anchors = int(max_anchors)
        self._anchors: deque[tuple[int, int, str]] = deque()  # recv_ns, offset_ns, stream
        self._offsets: dict[str, deque[int]] = {"video": deque(), "audio": deque()}
        self._observations = 0
        self._pts_resets = 0
        self._last_pts: dict[str, int] = {}
        self._media_epoch_ns: int | None = None
        self._epoch_host_ns: int | None = None
        self._offset_ns: int | None = None
        self._timebase_locked = False
        self._rewinds = 0

    def rewind_detected(self, pts_ns: int, stream: str, threshold_ms: float = 500.0) -> bool:
        """Detect a device media-clock rewind before it reaches the brain clock.

        A backwards jump larger than the threshold invalidates the shared
        mapping and epoch.  The caller must release touches and either rebuild
        the simulation or terminate; silently continuing would feed a runtime
        clock that can never move backwards.
        """

        previous = self._last_pts.get(stream)
        if previous is None or int(pts_ns) >= previous - int(threshold_ms * 1e6):
            return False
        self._rewinds += 1
        self._anchors.clear()
        for values in self._offsets.values():
            values.clear()
        self._last_pts.clear()
        self._offset_ns = None
        self._media_epoch_ns = None
        self._epoch_host_ns = None
        self._timebase_locked = False
        return True

    def reset(self) -> None:
        self._anchors.clear()
        for values in self._offsets.values():
            values.clear()
        self._last_pts.clear()
        self._offset_ns = None
        self._media_epoch_ns = None
        self._epoch_host_ns = None
        self._timebase_locked = False

    @property
    def rewinds(self) -> int:
        return self._rewinds

    def observe(self, pts_ns: int, recv_ns: int, stream: str) -> None:
        """Observe an original PTS/packet receipt pair.

        Only nonnegative integer PTS values from a monotonic device timeline are
        accepted.  Big backwards jumps reset the anchor window and are counted;
        they must be surfaced by the caller rather than hidden.  A single shared
        epoch is established from the earliest accepted PTS, not per stream.
        """

        if stream not in ("video", "audio"):
            raise ValueError("stream must be 'video' or 'audio'")
        if isinstance(pts_ns, bool) or not isinstance(pts_ns, int) or pts_ns < 0:
            return
        if isinstance(recv_ns, bool) or not isinstance(recv_ns, int):
            raise ValueError("recv_ns must be an integer")
        previous = self._last_pts.get(stream)
        if previous is not None and pts_ns < previous - 500_000_000:
            self._pts_resets += 1
            self._anchors.clear()
            for values in self._offsets.values():
                values.clear()
            self._offset_ns = None
            self._timebase_locked = False
        self._last_pts[stream] = pts_ns
        offset = recv_ns - pts_ns
        self._anchors.append((recv_ns, offset, stream))
        self._offsets[stream].append(offset)
        while len(self._anchors) > self.max_anchors:
            self._anchors.popleft()
        while self._anchors and recv_ns - self._anchors[0][0] > self.window_ns:
            self._anchors.popleft()
        for values in self._offsets.values():
            while len(values) > self.max_anchors:
                values.popleft()
        self._offset_ns = min(offset for _, offset, _ in self._anchors)
        self._observations += 1
        if self._media_epoch_ns is None:
            self._media_epoch_ns = int(pts_ns)
            self._epoch_host_ns = int(pts_ns) + int(self._offset_ns or 0)
            self._timebase_locked = True

    @property
    def ready(self) -> bool:
        return self._offset_ns is not None and self._media_epoch_ns is not None

    @property
    def offset_ns(self) -> int | None:
        return self._offset_ns

    @property
    def media_epoch_ns(self) -> int | None:
        return self._media_epoch_ns

    @property
    def epoch_host_ns(self) -> int | None:
        return self._epoch_host_ns

    def to_host_ns(self, media_pts_ns: int) -> int | None:
        if self._offset_ns is None:
            return None
        return int(media_pts_ns) + self._offset_ns

    def to_media_ns(self, host_ns: int) -> int | None:
        if self._offset_ns is None:
            return None
        return int(host_ns) - self._offset_ns

    def media_to_sim_ms(self, media_pts_ns: int) -> float | None:
        if self._media_epoch_ns is None:
            return None
        return (int(media_pts_ns) - self._media_epoch_ns) / 1e6

    def sim_ms_to_media_ns(self, sim_ms: float) -> int | None:
        if self._media_epoch_ns is None:
            return None
        return self._media_epoch_ns + int(round(sim_ms * 1e6))

    def sim_ms_to_host_ns(self, sim_ms: float) -> int | None:
        media = self.sim_ms_to_media_ns(sim_ms)
        return None if media is None else self.to_host_ns(media)

    def host_ns_to_sim_ms(self, host_ns: int) -> float | None:
        media = self.to_media_ns(host_ns)
        if media is None:
            return None
        return self.media_to_sim_ms(media)

    def simulate_receive(self, pts_ns: int, recv_ns: int, stream: str) -> None:
        """Synthetic transport helper: same contract as a live receipt."""

        self.observe(int(pts_ns), int(recv_ns), stream)

    def snapshot(self) -> ClockState:
        video = self._offsets["video"]
        audio = self._offsets["audio"]
        video_offset = min(video) if video else None
        audio_offset = min(audio) if audio else None
        jitter = None
        if len(self._anchors) >= 4:
            offsets = [offset for _, offset, _ in self._anchors]
            low = min(offsets)
            jitter = int(statistics.median(offsets) - low)
        return ClockState(
            ready=self.ready,
            offset_ns=self._offset_ns,
            media_epoch_ns=self._media_epoch_ns,
            epoch_host_ns=self._epoch_host_ns,
            observations=self._observations,
            video_anchors=len(video),
            audio_anchors=len(audio),
            video_offset_ns=video_offset,
            audio_offset_ns=audio_offset,
            av_offset_skew_ns=None
            if video_offset is None or audio_offset is None
            else audio_offset - video_offset,
            pts_resets=self._pts_resets,
            jitter_ns=jitter,
        )

def clock_from_session(session: Any) -> MediaClock:
    """Create our shared clock; the transport clock remains telemetry-only.

    The transport already exposes a session-wide minimum offset.  We keep a
    rolling view here because scheduling needs an offset that can track device
    clock drift over a long song.  Both are driven from the same original PTS
    and host receive pairs.
    """

    return MediaClock()

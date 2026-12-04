"""Replay a local A/V recording through the device-free realtime loop."""

from __future__ import annotations

from collections.abc import Iterator
from math import isfinite
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..direct_vision.video import iter_rgb_frames
from .synthetic_transport import SyntheticAudioChunk, SyntheticGrabber, SyntheticTouch, SyntheticVideoFrame


NS_PER_S = 1_000_000_000
AUDIO_RATE = 48_000


def _audio_frames(path: Path, start_ns: int, end_ns: int) -> Iterator[tuple[bytes, int, int]]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        if start_ns:
            container.seek(max(0, start_ns - 150_000_000) // 1000, backward=True)
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=AUDIO_RATE)
        for decoded in container.decode(stream):
            for frame in resampler.resample(decoded):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("Replay audio block has no timestamp")
                pts = round(frame.pts * frame.time_base * NS_PER_S)
                if pts >= end_ns:
                    return
                first = max(0, ((start_ns - pts) * AUDIO_RATE + NS_PER_S - 1) // NS_PER_S)
                last = min(frame.samples, (end_ns - pts) * AUDIO_RATE // NS_PER_S)
                if first >= last:
                    continue
                data = frame.to_ndarray().reshape(-1, 2)[first:last].astype("<i2", copy=False).tobytes()
                first_pts = pts + round(first * NS_PER_S / AUDIO_RATE)
                last_pts = pts + round(last * NS_PER_S / AUDIO_RATE)
                yield data, first_pts, last_pts


class RecordedSession:
    """Scrcpy-shaped transport backed only by decoded recording data."""

    def __init__(
        self, video_path: Path, *, start_s: float = 0.0, end_s: float | None = None,
        speed: float = 1.0, video_lag_ms: float = 80.0,
    ) -> None:
        import av

        if not isfinite(start_s) or start_s < 0 or not isfinite(speed) or speed <= 0:
            raise ValueError("Replay start must be nonnegative and speed positive")
        if not isfinite(video_lag_ms) or video_lag_ms < 0:
            raise ValueError("Replay video lag must be finite and nonnegative")
        path = Path(video_path)
        with av.open(str(path)) as container:
            if not container.streams.video or not container.streams.audio:
                raise ValueError("Replay requires both recorded video and audio streams")
            stream = container.streams.video[0]
            size = (stream.codec_context.width, stream.codec_context.height)
            if end_s is None:
                if container.duration is None:
                    raise ValueError("An explicit replay end is needed when the recording has no duration")
                end_s = (container.duration + max(0, container.start_time or 0)) / 1e6
        if not isfinite(end_s) or end_s <= start_s:
            raise ValueError("Replay end must be finite and after replay start")

        self._video_lag_ns = round(video_lag_ms * 1e6)
        self._start_ns = round(start_s * NS_PER_S)
        self._end_ns = round(end_s * NS_PER_S)
        self._wall_start_ns = time.monotonic_ns()
        self._speed = speed
        self.deadline_ns = self._wall_start_ns + self._end_ns - self._start_ns + self._video_lag_ns + 550_000_000
        self.grabber = SyntheticGrabber()
        self.touch = SyntheticTouch()
        self.closed = False
        self.alive = True
        self.info = SimpleNamespace(video_size=size, sample_rate=AUDIO_RATE, channels=2, decoder="pyav-recording")
        self._video = iter_rgb_frames(path, start_s=start_s, end_s=end_s)
        self._audio = _audio_frames(path, self._start_ns, self._end_ns)
        self._next_video = next(self._video, None)
        self._next_audio = next(self._audio, None)
        self._last_video_pts = -1

    def now_ns(self) -> int:
        return self._wall_start_ns + round((time.monotonic_ns() - self._wall_start_ns) * self._speed)

    def _publish_due(self) -> None:
        now = self.now_ns()
        media_ns = self._start_ns + now - self._wall_start_ns
        while self._next_audio is not None and self._next_audio[2] <= media_ns:
            data, pts, end = self._next_audio
            received = self._wall_start_ns + end - self._start_ns
            self.grabber.publish_audio(SyntheticAudioChunk(
                sequence=self.grabber.published_audio + 1, data=data, pts_us=pts // 1000,
                pts_host_ns=received, received_ns=received, host_time_ns=received, sample_rate=AUDIO_RATE, owner=self,
            ))
            self._next_audio = next(self._audio, None)
        while self._next_video is not None and self._next_video[1] + self._video_lag_ns <= media_ns:
            image, pts = self._next_video
            if pts > self._last_video_pts:
                received = self._wall_start_ns + pts - self._start_ns + self._video_lag_ns
                self.grabber.publish_video(SyntheticVideoFrame(
                    sequence=self.grabber.published_video + 1, width=image.shape[1], height=image.shape[0],
                    pixel_format="rgb24", data=np.ascontiguousarray(image).tobytes(), pts_us=pts // 1000,
                    pts_host_ns=received, received_ns=received, host_time_ns=received, owner=self,
                ))
                self._last_video_pts = pts
            self._next_video = next(self._video, None)

    def latest_video(self, max_age_ms: float | None = 250.0) -> SyntheticVideoFrame | None:
        if self.closed:
            return None
        self._publish_due()
        return self.grabber.latest_video(max_age_ms)

    def stats(self) -> Any:
        return self.grabber.stats()

    def close(self) -> None:
        self.closed = True
        self.alive = False
        self._video.close()
        self._audio.close()
        self.touch.release_all()

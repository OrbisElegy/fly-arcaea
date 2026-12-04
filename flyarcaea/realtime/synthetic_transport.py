"""Synthetic scrcpy-shaped session for dry-run orchestration.

Frames and PCM blocks carry absolute device-style PTS values and host receive
times, so the real clock, perception, fusion, controller, gate, and recorder all
run unchanged.  No ADB, APK, or device is touched.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from .synthetic import SyntheticScene


_MEDIA_START_NS = 5_000_000_000


@dataclass(slots=True)
class SyntheticVideoFrame:
    sequence: int
    width: int
    height: int
    pixel_format: str
    data: bytes
    pts_us: int
    pts_host_ns: int
    received_ns: int
    host_time_ns: int
    keyframe: bool = True
    owner: Any = None

    @property
    def pts_ns(self) -> int:
        return self.pts_us * 1000

    @property
    def age_ns(self) -> int:
        if self.owner is None:
            return max(0, time.monotonic_ns() - self.host_time_ns)
        return max(0, self.owner.now_ns() - self.host_time_ns)

    def is_stale(self, max_age_ms: float = 250.0) -> bool:
        return self.age_ns > max_age_ms * 1e6

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=np.uint8).reshape(self.height, self.width, 3)


@dataclass(slots=True)
class SyntheticAudioChunk:
    sequence: int
    data: bytes
    pts_us: int
    pts_host_ns: int
    received_ns: int
    host_time_ns: int
    sample_rate: int = 48_000
    channels: int = 2
    sample_format: str = "s16le"
    owner: Any = None

    @property
    def frames(self) -> int:
        return len(self.data) // (2 * self.channels)

    @property
    def duration_us(self) -> int:
        return round(self.frames * 1_000_000 / self.sample_rate)

    @property
    def end_pts_us(self) -> int:
        return self.pts_us + self.duration_us

    @property
    def age_ns(self) -> int:
        if self.owner is None:
            return max(0, time.monotonic_ns() - self.host_time_ns)
        return max(0, self.owner.now_ns() - self.host_time_ns)

    def is_stale(self, max_age_ms: float = 250.0) -> bool:
        return self.age_ns > max_age_ms * 1e6

    def to_numpy(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype="<i2").reshape(-1, self.channels)


class SyntheticGrabber:
    def __init__(self) -> None:
        self._video: SyntheticVideoFrame | None = None
        self._audio: SyntheticAudioChunk | None = None
        self.last_video_grabbed = 0
        self.video_dropped = 0
        self.audio_dropped = 0
        self.published_video = 0
        self.published_audio = 0

    def publish_video(self, frame: SyntheticVideoFrame) -> None:
        if self._video is not None and self._video.sequence > self.last_video_grabbed:
            self.video_dropped += 1
        self._video = frame
        self.published_video += 1

    def publish_audio(self, chunk: SyntheticAudioChunk) -> None:
        if self._audio is not None:
            self.audio_dropped += 1
        self._audio = chunk
        self.published_audio += 1

    def latest_video(self, max_age_ms: float | None = 250.0) -> SyntheticVideoFrame | None:
        frame = self._video
        if frame is None:
            return None
        if max_age_ms is not None and frame.age_ns > max_age_ms * 1e6:
            return None
        self.last_video_grabbed = frame.sequence
        return frame

    def latest_audio(self, max_age_ms: float | None = 250.0) -> SyntheticAudioChunk | None:
        chunk = self._audio
        if chunk is None:
            return None
        if max_age_ms is not None and chunk.age_ns > max_age_ms * 1e6:
            return None
        return chunk

    def snapshot(self, max_age_ms: float | None = 250.0) -> Any:
        return SimpleNamespace(
            video=self.latest_video(max_age_ms),
            audio=self.latest_audio(max_age_ms),
            host_time_ns=time.monotonic_ns(),
        )

    def stats(self) -> Any:
        return SimpleNamespace(
            video_packets=self.published_video,
            video_frames=self.published_video,
            video_dropped=self.video_dropped,
            video_stale=0,
            video_decode_errors=0,
            video_resyncs=0,
            audio_packets=self.published_audio,
            audio_chunks=self.published_audio,
            audio_dropped=self.audio_dropped,
            audio_errors=0,
            audio_error=None,
            video_error=None,
        )


class SyntheticTouch:
    def __init__(self) -> None:
        self.active: dict[int, tuple[float, float]] = {}
        self.calls: list[tuple[int, str, float, float]] = []
        self.release_count = 0

    def down(self, contact_id: int, x: float, y: float, *, normalized: bool = False) -> None:
        if contact_id in self.active:
            raise ValueError(f"contact {contact_id} already down")
        self.active[contact_id] = (x, y)
        self.calls.append((contact_id, "down", x, y))

    def move(self, contact_id: int, x: float, y: float, *, normalized: bool = False) -> None:
        if contact_id not in self.active:
            raise ValueError(f"contact {contact_id} not down")
        self.active[contact_id] = (x, y)
        self.calls.append((contact_id, "move", x, y))

    def up(self, contact_id: int, x: float | None = None, y: float | None = None, *, normalized: bool = False) -> None:
        if contact_id not in self.active:
            raise ValueError(f"contact {contact_id} not down")
        self.active.pop(contact_id, None)
        self.calls.append((contact_id, "up", x or 0.0, y or 0.0))

    def release_all(self) -> int:
        count = len(self.active)
        self.active.clear()
        self.release_count += count
        return count


class SyntheticReader:
    def __init__(self, session: "SyntheticSession") -> None:
        self.session = session
        self.grabber = session.grabber

    def latest_video(self, max_age_ms: float | None = 250.0) -> SyntheticVideoFrame | None:
        self.session._produce()
        return self.grabber.latest_video(max_age_ms)

    def latest_audio(self, max_age_ms: float | None = 250.0) -> SyntheticAudioChunk | None:
        self.session._produce()
        return self.grabber.latest_audio(max_age_ms)

    def snapshot(self, max_age_ms: float | None = 250.0) -> Any:
        self.session._produce()
        return self.grabber.snapshot(max_age_ms)


class SyntheticSession:
    """A scrcpy-shaped source driven by a wall-clock virtual media timeline."""

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        fps: float = 60.0,
        duration_s: float = 8.0,
        bpm: float = 120.0,
        speed: float = 1.0,
        sample_rate: int = 48_000,
    ) -> None:
        if speed <= 0:
            raise ValueError("synthetic speed must be positive")
        self.scene = SyntheticScene(
            width=width,
            height=height,
            fps=fps,
            duration_s=duration_s,
            bpm=bpm,
            sample_rate=sample_rate,
        )
        self.speed = float(speed)
        self._start_wall_ns = time.monotonic_ns()
        self._started = False
        self._next_video_s = 0.0
        self._next_audio_s = 0.0
        self._video_sequence = 0
        self._audio_sequence = 0
        self.closed = False
        self.alive = True
        self.grabber = SyntheticGrabber()
        self.touch = SyntheticTouch()
        self.info = SimpleNamespace(
            serial="synthetic",
            video_size=(width, height),
            video_codec="synthetic-rgb",
            audio_codec="synthetic-pcm",
            sample_rate=sample_rate,
            channels=2,
            decoder="synthetic",
            started_ns=self._start_wall_ns,
        )
        self.reader = SyntheticReader(self)
        try:
            from flyarcaea.perception.synthetic import make_click_track

            self._audio = make_click_track(
                duration=duration_s + 1.0, bpm=bpm, sample_rate=sample_rate
            )
        except Exception:
            blocks = self.scene.audio_blocks(duration_s + 1.0, 1024)
            mono = np.concatenate(blocks) if blocks else np.zeros(1, dtype=np.float32)
            self._audio = np.repeat(mono[:, None], 2, axis=1)
        self._audio = np.ascontiguousarray(self._audio, dtype=np.float32)
        self._sample_rate = int(sample_rate)
        self._block_frames = 1024

    def _elapsed_s(self) -> float:
        return (time.monotonic_ns() - self._start_wall_ns) / 1e9 * self.speed

    def now_ns(self) -> int:
        self._produce()
        return self._start_wall_ns + int(round(self._elapsed_s() * 1e9))

    def _produce(self) -> None:
        elapsed = self._elapsed_s()
        # Video: generate only the newest due frame.  A slow consumer may skip
        # intermediate frames, exactly like the live newest-frame grabber.
        due_index = int(np.floor(elapsed * self.scene.fps + 1e-9))
        if due_index >= self._next_video_s * self.scene.fps - 1e-9:
            target_index = max(due_index, int(round(self._next_video_s * self.scene.fps)))
            if target_index >= 0:
                t_s = target_index / self.scene.fps
                if t_s <= self.scene.duration_s + 0.75:
                    image = self.scene.render(t_s)
                    pts_ns = _MEDIA_START_NS + int(round(t_s * 1e9))
                    frame = SyntheticVideoFrame(
                        sequence=self._video_sequence + 1,
                        width=self.scene.width,
                        height=self.scene.height,
                        pixel_format="rgb24",
                        data=image.tobytes(),
                        pts_us=pts_ns // 1000,
                        pts_host_ns=self._start_wall_ns + int(round(elapsed * 1e9)) + 1_000_000,
                        received_ns=self._start_wall_ns + int(round(elapsed * 1e9)) + 1_000_000,
                        host_time_ns=self._start_wall_ns + int(round(elapsed * 1e9)),
                        owner=self,
                    )
                    self._video_sequence += 1
                    self._next_video_s = t_s + 1.0 / self.scene.fps
                    self.grabber.publish_video(frame)
        # Audio: every block in order, with original sample PTS.
        audio_duration = self._audio.shape[0] / self._sample_rate
        while self._next_audio_s < min(elapsed, audio_duration):
            start = int(round(self._next_audio_s * self._sample_rate))
            end = min(self._audio.shape[0], start + self._block_frames)
            if end <= start:
                break
            block = np.clip(self._audio[start:end] * 32767.0, -32768, 32767).astype(np.int16)
            pts_ns = _MEDIA_START_NS + int(round(start / self._sample_rate * 1e9))
            chunk = SyntheticAudioChunk(
                sequence=self._audio_sequence + 1,
                data=block.tobytes(),
                pts_us=pts_ns // 1000,
                pts_host_ns=self._start_wall_ns + int(round(elapsed * 1e9)) + 1_000_000,
                received_ns=self._start_wall_ns + int(round(elapsed * 1e9)) + 1_000_000,
                host_time_ns=self._start_wall_ns + int(round(elapsed * 1e9)),
                sample_rate=self._sample_rate,
                channels=2,
                owner=self,
            )
            self._audio_sequence += 1
            self._next_audio_s += self._block_frames / self._sample_rate
            self.grabber.publish_audio(chunk)

    def stats(self) -> Any:
        return self.grabber.stats()

    def latest_video(self, max_age_ms: float | None = 250.0) -> SyntheticVideoFrame | None:
        return self.reader.latest_video(max_age_ms)

    def latest_audio(self, max_age_ms: float | None = 250.0) -> SyntheticAudioChunk | None:
        return self.reader.latest_audio(max_age_ms)

    def snapshot(self, max_age_ms: float | None = 250.0) -> Any:
        return self.reader.snapshot(max_age_ms)

    def close(self) -> None:
        self.closed = True
        self.alive = False
        self.touch.release_all()

"""Low-latency Android scrcpy v3.3.4 transport.

This module owns one live scrcpy session: video, audio and control sockets,
H.264 decoding, newest-frame audio/video grabbing, monotonic timestamps and
multi-touch injection.  It intentionally does not know anything about the game,
the chart, ADB device selection policy or the CLI.

Public API
----------
::

    with ScrcpySession.start(serial, server_path) as session:
        frame = session.wait_for_video()          # newest, <= 250 ms old
        audio = session.latest_audio()            # direct 48 kHz stereo s16le
        session.touch.down(7, x_px, y_px)         # immediate control packet
        session.touch.move(7, x_px, y_px)
        session.touch.up(7)
        stats = session.stats()                   # drops, staleness, errors
        sync = session.clock.snapshot()           # device PTS -> host mapping

``control=False`` is a capture-only mode: the server opens only video and audio,
no control socket is connected, and ``session.touch`` is ``None``.  The realtime
consumer should use ``session.grabber.latest_video()`` / ``latest_audio()`` (or
``session.snapshot()``) rather than accumulating frames.  Pass
``max_age_ms=None`` to inspect the newest value regardless of age; the default
250 ms policy returns ``None`` and increments the stale counter.

PyAV is the preferred decoder (``av==19.0.2`` has a CPython 3.14 wheel).
Install it with ``uv add av==19.0.2`` (or add an optional extra) or
``python -m pip install av==19.0.2``.  Without PyAV, ``decoder="auto"`` falls
back to an external ``ffmpeg``; force either path with ``decoder="pyav"`` or
``decoder="ffmpeg"``.

Wire format was checked against the official v3.3.4 source:

* ``server/.../device/DesktopConnection.java`` (three sockets, dummy byte,
  64-byte device metadata)
* ``server/.../device/Streamer.java`` (codec metadata and 12-byte packet meta)
* ``server/.../audio/AudioConfig.java`` (48 kHz, stereo, s16le for RAW)
* ``server/.../audio/AudioCodec.java`` and ``AudioRawRecorder.java``
* ``app/src/control_msg.c`` and ``server/.../control/ControlMessageReader.java``
  (32-byte touch packet)
* ``server/.../control/PositionMapper.java`` (touch size must equal video size)
* ``server/.../Options.java`` (server options)
* ``server/.../device/Orientation.java`` (``@90`` landscape capture)

The pinned server SHA-256 is the official v3.3.4 release hash used by the
project's Android touch implementation.

Timestamp limitations
----------------------
All host times use :func:`time.monotonic_ns`, so they are comparable inside this
process but have no calendar meaning.  Android PTS values are *device* clock
values (normally ``System.nanoTime``/``uptimeMillis``); they are preserved
exactly per packet and are also mapped to the host monotonic clock by a
session-wide minimum offset.  The offset is estimated from packet arrivals, so
it includes an unknown, mostly one-way transport/encoder delay and must not be
treated as an exact capture timestamp.  Device clock resets (for example after a
rotation or encoder restart) are detected and counted, but old PTS values are
not rewritten.  The external-ffmpeg fallback can only associate decoded frames
with submitted PTS values in decode order; streams containing frame reordering
(B-frames) should use PyAV, which supplies each decoded frame's own PTS.

``VideoFrame.age_ns`` is not decode-publication age.  It uses the encoded
packet's ``received_ns`` as a lower bound and, for PyAV, the mapped frame PTS
when it is plausible, so a frame that waited in the encoded queue or decoder is
treated as old.  Decode-ready time remains available as ``host_time_ns`` and
``publish_age_ns``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import logging
import math
import operator
import os
import queue
import re
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

LOGGER = logging.getLogger(__name__)

SCRCPY_VERSION = "3.3.4"
SCRCPY_SERVER_SHA256 = "8588238c9a5a00aa542906b6ec7e6d5541d9ffb9b5d0f6e1bc0e365e2303079e"
SCRCPY_SERVER_URL = (
    "https://github.com/Genymobile/scrcpy/releases/download/"
    "v3.3.4/scrcpy-server-v3.3.4"
)

VIDEO_CODEC_H264 = 0x68323634  # b"h264"
AUDIO_CODEC_RAW = 0x00726177  # b"\0raw"

_PACKET_FLAG_CONFIG = 1 << 63
_PACKET_FLAG_KEY_FRAME = 1 << 62
_PTS_MASK = (1 << 62) - 1
_PACKET_HEADER = struct.Struct(">QI")
_CODEC_META_VIDEO = struct.Struct(">III")
_CODEC_META_AUDIO = struct.Struct(">I")

_TOUCH_MESSAGE = struct.Struct("!BBQiiHHHII")
_INJECT_TOUCH = 2
_TOUCH_ACTION = {"down": 0, "move": 2, "up": 1}
_MAX_TOUCHES = 10
_MAX_PACKET_BYTES = 64 * 1024 * 1024

_AUDIO_SAMPLE_RATE = 48_000
_AUDIO_CHANNELS = 2
_AUDIO_BYTES_PER_SAMPLE = 2
_AUDIO_BLOCK_ALIGN = _AUDIO_CHANNELS * _AUDIO_BYTES_PER_SAMPLE

DEFAULT_STALE_AFTER_MS = 250.0

_PIXEL_FORMATS = {
    "bgr24": 3,
    "rgb24": 3,
    "bgra": 4,
    "rgba": 4,
    "gray": 1,
}

# Remote shell arguments are assembled by adb from separate argv entries.  Keep
# user-supplied values free of whitespace/metacharacters before they reach the
# device-side shell.
_REMOTE_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")
_CAPTURE_ORIENTATION_RE = re.compile(
    r"^@?(?:0|90|180|270|flip0|flip90|flip180|flip270)$"
)

DecoderChoice = Literal["auto", "pyav", "ffmpeg"]


class TransportError(RuntimeError):
    """Base failure for a live transport session."""


class ProtocolError(TransportError):
    """The scrcpy peer sent data that does not match v3.3.4."""


class SessionClosed(TransportError):
    """The session or one of its sockets has been closed."""


class AudioUnavailable(TransportError):
    """The server could not provide the requested raw audio stream."""


def _now_ns() -> int:
    return time.monotonic_ns()


def _finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive(value: float, label: str) -> float:
    result = _finite(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _pointer_id(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("contact_id must be a nonnegative signed 64-bit integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError("contact_id must be a nonnegative signed 64-bit integer") from error
    if not 0 <= result < 1 << 63:
        raise ValueError("contact_id must be a nonnegative signed 64-bit integer")
    return result


def _coord(value: float, label: str) -> float:
    return _finite(value, label)


def _channel_count(pixel_format: str) -> int:
    try:
        return _PIXEL_FORMATS[pixel_format]
    except KeyError as error:
        supported = ", ".join(sorted(_PIXEL_FORMATS))
        raise ValueError(f"pixel_format must be one of: {supported}") from error


def _decode_packet_header(header: bytes) -> tuple[bool, bool, int, int]:
    if len(header) != _PACKET_HEADER.size:
        raise ProtocolError("scrcpy packet header must be 12 bytes")
    raw, size = _PACKET_HEADER.unpack(header)
    config = bool(raw & _PACKET_FLAG_CONFIG)
    keyframe = bool(raw & _PACKET_FLAG_KEY_FRAME)
    pts_us = raw & _PTS_MASK
    if not 0 < size <= _MAX_PACKET_BYTES:
        raise ProtocolError(f"invalid scrcpy packet size: {size}")
    return config, keyframe, pts_us, size


def _recv_exact(
    sock: socket.socket,
    size: int,
    *,
    stop: threading.Event | None = None,
    deadline: float | None = None,
) -> bytes:
    """Read exactly *size* bytes, waking periodically to observe shutdown."""
    if size < 0:
        raise ValueError("size must be nonnegative")
    if size == 0:
        return b""
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        if stop is not None and stop.is_set():
            raise EOFError("transport closed")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for scrcpy data")
        try:
            received = sock.recv_into(view[offset:], size - offset)
        except socket.timeout:
            continue
        except OSError as error:
            if stop is not None and stop.is_set():
                raise EOFError("transport closed") from error
            raise
        if received == 0:
            raise EOFError("scrcpy stream closed")
        offset += received
    return bytes(data)


def _read_exact_stream(stream: Any, size: int) -> bytes | None:
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        chunk = stream.read(size - offset)
        if not chunk:
            return None
        view[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    return bytes(data)


def _send_touch(
    sock: socket.socket,
    lock: threading.RLock,
    pointer_id: int,
    phase: str,
    point: tuple[int, int],
    screen_size: tuple[int, int],
) -> None:
    width, height = screen_size
    packet = _TOUCH_MESSAGE.pack(
        _INJECT_TOUCH,
        _TOUCH_ACTION[phase],
        pointer_id,
        point[0],
        point[1],
        width,
        height,
        0 if phase == "up" else 0xFFFF,
        0,
        0,
    )
    with lock:
        try:
            sock.sendall(packet)
        except OSError as error:
            raise SessionClosed(f"control socket write failed: {error}") from error


@dataclass(frozen=True, slots=True)
class ClockSnapshot:
    """Estimated device-PTS to host-monotonic mapping."""

    offset_ns: int | None
    video_offset_ns: int | None
    audio_offset_ns: int | None
    observations: int
    pts_resets: int
    last_video_pts_us: int | None
    last_audio_pts_us: int | None


class MediaClock:
    """Map device PTS to the single host ``time.monotonic_ns`` clock.

    The offset is the minimum observed ``host_arrival - pts``.  It is robust to
    scheduling jitter but still contains the unknown minimum pipeline delay.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._offset_ns: int | None = None
        self._stream_offsets: dict[str, int] = {}
        self._observations = 0
        self._pts_resets = 0
        self._last_pts: dict[str, int] = {}
        self._last_pts_us: int | None = None

    @staticmethod
    def now_ns() -> int:
        return time.monotonic_ns()

    def observe(self, pts_us: int, host_ns: int, stream: str) -> None:
        if isinstance(pts_us, bool) or not isinstance(pts_us, int) or pts_us < 0:
            return
        if isinstance(host_ns, bool) or not isinstance(host_ns, int):
            raise ValueError("host_ns must be an integer")
        offset = host_ns - pts_us * 1000
        with self._lock:
            previous = self._last_pts.get(stream)
            if previous is not None and pts_us < previous - 500_000:
                self._pts_resets += 1
            self._last_pts[stream] = pts_us
            self._last_pts_us = pts_us
            if self._offset_ns is None or offset < self._offset_ns:
                self._offset_ns = offset
            stream_offset = self._stream_offsets.get(stream)
            if stream_offset is None or offset < stream_offset:
                self._stream_offsets[stream] = offset
            self._observations += 1

    @property
    def offset_ns(self) -> int | None:
        with self._lock:
            return self._offset_ns

    def to_host_ns(self, pts_us: int | None) -> int | None:
        if pts_us is None:
            return None
        with self._lock:
            if self._offset_ns is None:
                return None
            return pts_us * 1000 + self._offset_ns

    def snapshot(self) -> ClockSnapshot:
        with self._lock:
            return ClockSnapshot(
                offset_ns=self._offset_ns,
                video_offset_ns=self._stream_offsets.get("video"),
                audio_offset_ns=self._stream_offsets.get("audio"),
                observations=self._observations,
                pts_resets=self._pts_resets,
                last_video_pts_us=self._last_pts.get("video"),
                last_audio_pts_us=self._last_pts.get("audio"),
            )


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """A tightly packed decoded video frame in ``pixel_format`` order."""

    sequence: int
    width: int
    height: int
    pixel_format: str
    data: bytes
    pts_us: int | None
    pts_host_ns: int | None
    received_ns: int
    host_time_ns: int
    keyframe: bool
    pts_reliable: bool = True

    @property
    def pts_ns(self) -> int | None:
        return None if self.pts_us is None else self.pts_us * 1000

    @property
    def publish_age_ns(self) -> int:
        """Age since the decoded frame became available (diagnostic only)."""
        return max(0, time.monotonic_ns() - self.host_time_ns)

    @property
    def age_ns(self) -> int:
        """Content age, including encoded-queue and decoder backlog.

        The packet arrival time is the hard lower bound.  If a trustworthy
        mapped PTS is available, its age is used when it is *older* than the
        arrival, because it also includes capture/encode latency.  An obviously
        bogus mapping (for example after a device PTS reset) falls back to
        arrival age instead of declaring everything stale forever.
        """
        now = time.monotonic_ns()
        received_age = max(0, now - self.received_ns)
        if self.pts_reliable and self.pts_host_ns is not None:
            pts_age = now - self.pts_host_ns
            if -100_000_000 <= pts_age <= 5_000_000_000:
                return max(received_age, pts_age)
        return received_age

    def is_stale(self, max_age_ms: float = DEFAULT_STALE_AFTER_MS) -> bool:
        return self.age_ns > _positive(max_age_ms, "max_age_ms") * 1_000_000

    def to_numpy(self) -> Any:
        import numpy as np

        channels = _channel_count(self.pixel_format)
        array = np.frombuffer(self.data, dtype=np.uint8)
        if channels == 1:
            return array.reshape(self.height, self.width)
        return array.reshape(self.height, self.width, channels)


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """A direct PCM chunk; ``data`` is interleaved little-endian s16 samples."""

    sequence: int
    data: bytes
    pts_us: int
    pts_host_ns: int | None
    received_ns: int
    host_time_ns: int
    sample_rate: int = _AUDIO_SAMPLE_RATE
    channels: int = _AUDIO_CHANNELS
    sample_format: str = "s16le"

    @property
    def frames(self) -> int:
        return len(self.data) // _AUDIO_BLOCK_ALIGN

    @property
    def duration_us(self) -> int:
        return round(self.frames * 1_000_000 / self.sample_rate)

    @property
    def end_pts_us(self) -> int:
        return self.pts_us + self.duration_us

    @property
    def age_ns(self) -> int:
        return max(0, time.monotonic_ns() - self.host_time_ns)

    def is_stale(self, max_age_ms: float = DEFAULT_STALE_AFTER_MS) -> bool:
        return self.age_ns > _positive(max_age_ms, "max_age_ms") * 1_000_000

    def to_numpy(self) -> Any:
        import numpy as np

        return np.frombuffer(self.data, dtype="<i2").reshape(-1, self.channels)


@dataclass(frozen=True, slots=True)
class AVSnapshot:
    video: VideoFrame | None
    audio: AudioChunk | None
    host_time_ns: int

    @property
    def media_skew_us(self) -> int | None:
        if self.video is None or self.audio is None or self.video.pts_us is None:
            return None
        return self.audio.pts_us - self.video.pts_us


@dataclass(frozen=True, slots=True)
class GrabberStats:
    video_packets: int
    video_config_packets: int
    video_keyframes: int
    video_frames: int
    video_dropped: int
    video_stale: int
    video_decode_errors: int
    video_resyncs: int
    video_queue_drops: int
    audio_packets: int
    audio_bytes: int
    audio_chunks: int
    audio_dropped: int
    audio_stale: int
    audio_errors: int
    audio_disabled: bool
    last_video_host_ns: int | None
    last_audio_host_ns: int | None
    video_error: str | None
    audio_error: str | None


class StreamingGrabber:
    """Thread-safe newest-frame video/audio holder.

    Decoded video frames and PCM chunks replaced before a consumer grabbed them
    are counted as dropped.  A consumer may apply a freshness limit to avoid
    acting on a stale screen; a stale read returns ``None`` and increments the
    stale counter.  It never blocks the producer.
    """

    def __init__(self, stale_after_ms: float = DEFAULT_STALE_AFTER_MS) -> None:
        self._stale_after_ms = _positive(stale_after_ms, "stale_after_ms")
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._video: VideoFrame | None = None
        self._audio: AudioChunk | None = None
        self._last_video_grabbed = 0
        self._last_audio_grabbed = 0
        self._video_dropped = 0
        self._audio_dropped = 0
        self._video_stale = 0
        self._audio_stale = 0
        self._video_packets = 0
        self._video_config_packets = 0
        self._video_keyframes = 0
        self._video_frames = 0
        self._video_decode_errors = 0
        self._video_resyncs = 0
        self._video_queue_drops = 0
        self._audio_packets = 0
        self._audio_bytes = 0
        self._audio_chunks = 0
        self._audio_errors = 0
        self._audio_disabled = False
        self._last_video_host_ns: int | None = None
        self._last_audio_host_ns: int | None = None
        self._video_error: str | None = None
        self._audio_error: str | None = None
        self._closed = False

    @property
    def stale_after_ms(self) -> float:
        return self._stale_after_ms

    @property
    def video_error(self) -> str | None:
        with self._lock:
            return self._video_error

    @property
    def audio_error(self) -> str | None:
        with self._lock:
            return self._audio_error

    @property
    def error(self) -> str | None:
        with self._lock:
            if self._video_error:
                return self._video_error
            return self._audio_error

    def note_video_packet(self, *, config: bool, keyframe: bool) -> None:
        with self._lock:
            self._video_packets += 1
            if config:
                self._video_config_packets += 1
            if keyframe:
                self._video_keyframes += 1

    def note_audio_packet(self, size: int) -> None:
        with self._lock:
            self._audio_packets += 1
            self._audio_bytes += size

    def note_decode_error(self, message: str) -> None:
        # A single decoder error is recoverable: the pipeline resynchronizes at
        # the next keyframe.  Only repeated failures become the fatal video_error.
        with self._lock:
            self._video_decode_errors += 1
            LOGGER.warning("%s", message)

    def note_resync(self) -> None:
        with self._lock:
            self._video_resyncs += 1

    def note_queue_drop(self, count: int = 1) -> None:
        with self._lock:
            self._video_queue_drops += count

    def note_audio_error(self, message: str) -> None:
        with self._lock:
            self._audio_errors += 1
            self._audio_error = message
            self._condition.notify_all()

    def note_audio_disabled(self) -> None:
        with self._lock:
            self._audio_disabled = True

    def fail_video(self, message: str) -> None:
        with self._lock:
            self._video_error = message
            self._condition.notify_all()

    def publish_video(self, frame: VideoFrame) -> None:
        with self._lock:
            if self._video is not None and self._video.sequence > self._last_video_grabbed:
                self._video_dropped += 1
            self._video = frame
            self._video_frames += 1
            self._last_video_host_ns = frame.host_time_ns
            self._condition.notify_all()

    def publish_audio(self, chunk: AudioChunk) -> None:
        with self._lock:
            if self._audio is not None and self._audio.sequence > self._last_audio_grabbed:
                self._audio_dropped += 1
            self._audio = chunk
            self._audio_chunks += 1
            self._last_audio_host_ns = chunk.host_time_ns
            self._condition.notify_all()

    def latest_video(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> VideoFrame | None:
        with self._lock:
            frame = self._video
            if frame is None:
                return None
            if max_age_ms is not None:
                age_ms = frame.age_ns / 1_000_000
                if age_ms > _positive(max_age_ms, "max_age_ms"):
                    self._video_stale += 1
                    return None
            self._last_video_grabbed = frame.sequence
            return frame

    def latest_audio(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AudioChunk | None:
        with self._lock:
            chunk = self._audio
            if chunk is None:
                return None
            if max_age_ms is not None:
                age_ms = chunk.age_ns / 1_000_000
                if age_ms > _positive(max_age_ms, "max_age_ms"):
                    self._audio_stale += 1
                    return None
            self._last_audio_grabbed = chunk.sequence
            return chunk

    def snapshot(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AVSnapshot:
        with self._lock:
            return AVSnapshot(
                video=self.latest_video(max_age_ms),
                audio=self.latest_audio(max_age_ms),
                host_time_ns=time.monotonic_ns(),
            )

    def wait_for_video(
        self,
        timeout: float = 8.0,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> VideoFrame:
        return self._wait("video", _positive(timeout, "timeout"), max_age_ms)

    def wait_for_audio(
        self,
        timeout: float = 8.0,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AudioChunk:
        return self._wait("audio", _positive(timeout, "timeout"), max_age_ms)

    def _wait(
        self,
        kind: str,
        timeout: float,
        max_age_ms: float | None,
    ) -> Any:
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if kind == "video" and self._video is not None:
                    frame = self.latest_video(max_age_ms)
                    if frame is not None:
                        return frame
                if kind == "audio" and self._audio is not None:
                    chunk = self.latest_audio(max_age_ms)
                    if chunk is not None:
                        return chunk
                error = self._video_error if kind == "video" else self._audio_error
                if error:
                    raise TransportError(error)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for {kind}")
                self._condition.wait(min(remaining, 0.25))

    def stats(self) -> GrabberStats:
        with self._lock:
            return GrabberStats(
                video_packets=self._video_packets,
                video_config_packets=self._video_config_packets,
                video_keyframes=self._video_keyframes,
                video_frames=self._video_frames,
                video_dropped=self._video_dropped,
                video_stale=self._video_stale,
                video_decode_errors=self._video_decode_errors,
                video_resyncs=self._video_resyncs,
                video_queue_drops=self._video_queue_drops,
                audio_packets=self._audio_packets,
                audio_bytes=self._audio_bytes,
                audio_chunks=self._audio_chunks,
                audio_dropped=self._audio_dropped,
                audio_stale=self._audio_stale,
                audio_errors=self._audio_errors,
                audio_disabled=self._audio_disabled,
                last_video_host_ns=self._last_video_host_ns,
                last_audio_host_ns=self._last_audio_host_ns,
                video_error=self._video_error,
                audio_error=self._audio_error,
            )

    def shutdown(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


class TouchController:
    """Immediate scrcpy multi-touch injection with active-contact ownership.

    Coordinates are pixels in the current scrcpy *video* frame.  The scrcpy
    server requires the packet's screen size to match that frame exactly; this
    controller updates it from decoded video and releases active contacts if a
    resolution change occurs.

    ``down``/``move``/``up`` write one packet immediately (no queue).  A contact
    may be moved only after its successful ``down`` and is removed only after its
    successful ``up``.  ``release_all`` and :meth:`close` emit cleanup ups.
    """

    def __init__(
        self,
        sock: socket.socket,
        screen_size: tuple[int, int],
        *,
        lock: threading.RLock | None = None,
    ) -> None:
        self._sock = sock
        self._lock = lock or threading.RLock()
        self._screen_size: tuple[int, int] = (1, 1)
        self._active: dict[int, tuple[int, int]] = {}
        self._closed = False
        self._broken = False
        self._release_write_error: str | None = None
        self.set_screen_size(*screen_size, release_active=False)

    @property
    def screen_size(self) -> tuple[int, int]:
        with self._lock:
            return self._screen_size

    @property
    def active(self) -> Mapping[int, tuple[int, int]]:
        with self._lock:
            return dict(self._active)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    @property
    def release_write_error(self) -> str | None:
        """First unsuccessful UP write to the scrcpy socket in this session."""
        with self._lock:
            return self._release_write_error

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def set_screen_size(self, width: int, height: int, *, release_active: bool = True) -> None:
        if type(width) is not int or type(height) is not int:
            raise ValueError("video size must contain integers")
        if not 0 < height <= 65_535 or not 0 < width <= 65_535:
            raise ValueError("video size must fit scrcpy's unsigned 16-bit fields")
        with self._lock:
            if (width, height) == self._screen_size and release_active:
                return
            if release_active and self._active:
                # scrcpy rejects any packet whose screen_size differs from the
                # current video.  Release old contacts with the NEW dimensions
                # and normalized remapping, before clearing active state.
                self._release_all_locked(target_size=(width, height))
            self._screen_size = (width, height)

    def _ensure_writable(self) -> None:
        if self._closed:
            raise SessionClosed("touch controller is closed")
        if self._broken:
            raise SessionClosed("touch control socket is broken")

    def _point(
        self,
        x: float,
        y: float,
        *,
        normalized: bool,
    ) -> tuple[int, int]:
        width, height = self._screen_size
        if normalized:
            x_value = _coord(x, "x")
            y_value = _coord(y, "y")
            if not 0 <= x_value <= 1 or not 0 <= y_value <= 1:
                raise ValueError("normalized coordinates must be within [0, 1]")
            point = (round(x_value * (width - 1)), round(y_value * (height - 1)))
        else:
            x_value = _coord(x, "x")
            y_value = _coord(y, "y")
            if not 0 <= x_value <= width - 1 or not 0 <= y_value <= height - 1:
                raise ValueError(f"pixel coordinates must be within {width}x{height}")
            point = (round(x_value), round(y_value))
        return point

    def down(
        self,
        contact_id: int,
        x: float,
        y: float,
        *,
        normalized: bool = False,
    ) -> None:
        pointer = _pointer_id(contact_id)
        with self._lock:
            self._ensure_writable()
            if pointer in self._active:
                raise ValueError(f"contact {pointer} is already down")
            if len(self._active) >= _MAX_TOUCHES:
                raise ValueError(f"at most {_MAX_TOUCHES} contacts may be active")
            point = self._point(x, y, normalized=normalized)
            _send_touch(self._sock, self._lock, pointer, "down", point, self._screen_size)
            self._active[pointer] = point

    def move(
        self,
        contact_id: int,
        x: float,
        y: float,
        *,
        normalized: bool = False,
    ) -> None:
        pointer = _pointer_id(contact_id)
        with self._lock:
            self._ensure_writable()
            if pointer not in self._active:
                raise ValueError(f"contact {pointer} is not down")
            point = self._point(x, y, normalized=normalized)
            _send_touch(self._sock, self._lock, pointer, "move", point, self._screen_size)
            self._active[pointer] = point

    def up(
        self,
        contact_id: int,
        x: float | None = None,
        y: float | None = None,
        *,
        normalized: bool = False,
    ) -> None:
        pointer = _pointer_id(contact_id)
        with self._lock:
            self._ensure_writable()
            if pointer not in self._active:
                raise ValueError(f"contact {pointer} is not down")
            if (x is None) != (y is None):
                raise ValueError("both x and y must be supplied, or neither")
            point = self._active[pointer] if x is None else self._point(x, y, normalized=normalized)
            try:
                _send_touch(self._sock, self._lock, pointer, "up", point, self._screen_size)
            except SessionClosed as error:
                if self._release_write_error is None:
                    self._release_write_error = f"UP for pointer {pointer}: {error}"
                raise
            del self._active[pointer]

    def release_all(self) -> int:
        with self._lock:
            if self._closed or not self._active:
                return 0
            return self._release_all_locked()

    def _release_all_locked(
        self,
        target_size: tuple[int, int] | None = None,
    ) -> int:
        active = self._active
        if not active:
            return 0
        old_width, old_height = self._screen_size
        new_width, new_height = target_size or self._screen_size
        remap = target_size is not None and target_size != self._screen_size

        def remapped(point: tuple[int, int]) -> tuple[int, int]:
            if not remap:
                return point
            x = round(point[0] * (new_width - 1) / (old_width - 1)) if old_width > 1 else 0
            y = round(point[1] * (new_height - 1) / (old_height - 1)) if old_height > 1 else 0
            return (
                min(max(x, 0), new_width - 1),
                min(max(y, 0), new_height - 1),
            )

        packets = []
        for pointer, point in active.items():
            px, py = remapped(point)
            packets.append(
                _TOUCH_MESSAGE.pack(
                    _INJECT_TOUCH,
                    _TOUCH_ACTION["up"],
                    pointer,
                    px,
                    py,
                    new_width,
                    new_height,
                    0,
                    0,
                    0,
                )
            )
        count = len(active)
        try:
            self._sock.sendall(b"".join(packets))
        except OSError as error:
            self._broken = True
            message = f"UP batch for {count} pointer(s): {error}"
            if self._release_write_error is None:
                self._release_write_error = message
            raise SessionClosed(message) from error
        finally:
            active.clear()
        return count

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self.release_all()
            finally:
                self._closed = True


@dataclass(frozen=True, slots=True)
class SessionInfo:
    serial: str
    scid: str
    server_version: str
    video_codec: str
    audio_codec: str
    video_size: tuple[int, int]
    sample_rate: int
    channels: int
    sample_format: str
    decoder: str
    started_ns: int
    control: bool = True


@dataclass(frozen=True, slots=True)
class _EncodedPacket:
    sequence: int
    data: bytes
    pts_us: int
    config: bool
    keyframe: bool
    received_ns: int


class _PyAVH264Decoder:
    """PyAV-backed low-latency H.264 decoder.

    Uses packet PTS in microseconds and each decoded frame's own PTS, which is
    correct even with frame reordering.
    """

    def __init__(
        self,
        pixel_format: str,
        on_frame: Callable[[bytes, int, int, int | None, int, bool], None],
        on_error: Callable[[str], None],
    ) -> None:
        import av

        self._av = av
        self._pixel_format = pixel_format
        self._on_frame = on_frame
        self._on_error = on_error
        self._config = b""
        self._started = False
        self._closed = False
        self._codec = self._new_codec()

    def _new_codec(self) -> Any:
        codec = self._av.CodecContext.create("h264", "r")
        with suppress(Exception):
            codec.thread_count = 1
        if self._config:
            codec.extradata = self._config
        return codec

    def _frame_pts_us(self, frame: Any, fallback: int) -> int:
        pts = frame.pts
        if pts is None:
            return fallback
        time_base = frame.time_base
        if time_base is None:
            return int(pts)
        return round(float(Fraction(pts) * Fraction(time_base)) * 1_000_000)

    def feed(self, packet: _EncodedPacket) -> None:
        if self._closed:
            raise SessionClosed("PyAV decoder is closed")
        if packet.config:
            self._config += packet.data
            if self._started:
                # Encoder restarted: the next media packet starts a new context.
                with suppress(Exception):
                    self._codec.close()
                self._codec = self._new_codec()
                self._started = False
            else:
                self._codec.extradata = self._config
            return
        av_packet = self._av.Packet(packet.data)
        av_packet.pts = packet.pts_us
        av_packet.time_base = Fraction(1, 1_000_000)
        frames = self._codec.decode(av_packet)
        self._started = True
        for frame in frames:
            pts_us = self._frame_pts_us(frame, packet.pts_us)
            array = frame.to_ndarray(format=self._pixel_format)
            self._on_frame(
                array.tobytes(),
                int(frame.width),
                int(frame.height),
                pts_us,
                packet.received_ns,
                packet.keyframe,
            )

    def reset(self) -> None:
        with suppress(Exception):
            self._codec.close()
        self._codec = self._new_codec()
        self._started = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(Exception):
            self._codec.close()


class _FFmpegH264Decoder:
    """External ffmpeg fallback decoder.

    ffmpeg is fed raw Annex-B H.264 and emits tightly packed rawvideo.  Raw
    video carries no PTS, so submitted PTS values are paired with decoded frames
    in decode order.  This is exact for the usual low-latency, non-reordered
    scrcpy stream and is reported as a limitation for B-frame streams.
    """

    def __init__(
        self,
        ffmpeg: str | Path,
        width: int,
        height: int,
        pixel_format: str,
        on_frame: Callable[[bytes, int, int, int | None, int, bool], None],
        on_error: Callable[[str], None],
        *,
        threads: int = 1,
    ) -> None:
        self._ffmpeg = str(ffmpeg)
        self._width = width
        self._height = height
        self._pixel_format = pixel_format
        self._channels = _channel_count(pixel_format)
        self._on_frame = on_frame
        self._on_error = on_error
        self._threads = max(1, int(threads))
        self._config = b""
        self._pending: deque[tuple[int | None, int, bool]] = deque()
        self._state_lock = threading.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=50)
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop = threading.Event()
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._spawn()

    def _stderr_tail(self) -> str:
        with self._state_lock:
            lines = list(self._stderr_lines)
        return " | ".join(line for line in lines[-8:] if line)

    def _spawn(self) -> None:
        self._stop = threading.Event()
        command = [
            self._ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            # Do not use -fflags nobuffer here: with raw Annex-B input ffmpeg
            # then discards frames before the rawvideo muxer sees them.
            "-flags",
            "low_delay",
            "-analyzeduration",
            "0",
            "-probesize",
            "32",
            "-threads",
            str(self._threads),
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            self._pixel_format,
            "pipe:1",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                creationflags=creationflags,
            )
        except OSError as error:
            raise TransportError(f"could not start ffmpeg decoder: {error}") from error
        self._proc = proc
        self._stdout_thread = threading.Thread(
            target=self._read_frames,
            args=(proc, self._stop),
            name="scrcpy-ffmpeg-out",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            args=(proc, self._stop),
            name="scrcpy-ffmpeg-err",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()
        if self._config:
            self._write(self._config)

    def _write(self, data: bytes) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise SessionClosed("ffmpeg decoder is not running")
        if proc.poll() is not None:
            raise TransportError(f"ffmpeg decoder exited: {self._stderr_tail()}")
        try:
            view = memoryview(data)
            while view:
                written = proc.stdin.write(view)
                if not written:
                    raise BrokenPipeError("ffmpeg decoder wrote zero bytes")
                view = view[written:]
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise TransportError(f"ffmpeg decoder write failed: {self._stderr_tail()}") from error

    def _read_stderr(self, proc: subprocess.Popen[bytes], stop: threading.Event) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while not stop.is_set():
                line = stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if text:
                    with self._state_lock:
                        self._stderr_lines.append(text)
        except (OSError, ValueError):
            pass

    def _read_frames(self, proc: subprocess.Popen[bytes], stop: threading.Event) -> None:
        stream = proc.stdout
        if stream is None:
            return
        frame_size = self._width * self._height * self._channels
        if frame_size <= 0:
            self._on_error("invalid ffmpeg frame size")
            return
        while not stop.is_set():
            try:
                data = _read_exact_stream(stream, frame_size)
            except (OSError, ValueError) as error:
                if not stop.is_set() and not self._closed:
                    self._on_error(f"ffmpeg frame read failed: {error}")
                return
            if data is None:
                break
            if stop.is_set() or self._closed:
                return
            with self._state_lock:
                meta = self._pending.popleft() if self._pending else None
            if meta is None:
                pts_us, received_ns, keyframe = None, time.monotonic_ns(), False
            else:
                pts_us, received_ns, keyframe = meta
            self._on_frame(
                data,
                self._width,
                self._height,
                pts_us,
                received_ns,
                keyframe,
            )
        if not stop.is_set() and not self._closed:
            tail = self._stderr_tail()
            self._on_error(f"ffmpeg decoder stopped{': ' + tail if tail else ''}")

    def feed(self, packet: _EncodedPacket) -> None:
        if self._closed:
            raise SessionClosed("ffmpeg decoder is closed")
        if packet.config:
            self._config += packet.data
            self._write(packet.data)
            return
        with self._state_lock:
            self._pending.append((packet.pts_us, packet.received_ns, packet.keyframe))
        self._write(packet.data)

    def _stop_process(self) -> None:
        stop = self._stop
        stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            with suppress(OSError, ValueError):
                if proc.stdin is not None:
                    proc.stdin.close()
            try:
                proc.wait(timeout=0.75)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.terminate()
                try:
                    proc.wait(timeout=0.75)
                except subprocess.TimeoutExpired:
                    with suppress(OSError):
                        proc.kill()
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=0.75)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with suppress(OSError, ValueError):
                        stream.close()
        for thread in (self._stdout_thread, self._stderr_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        self._stdout_thread = None
        self._stderr_thread = None
        with self._state_lock:
            self._pending.clear()

    def reset(self) -> None:
        if self._closed:
            return
        self._stop_process()
        self._spawn()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_process()


class _VideoPipeline:
    """Bounded encoded-packet queue and decoder worker.

    On overflow the oldest queued packet is dropped and decoding resynchronizes
    at the next keyframe.  The grabber always retains only the newest decoded
    frame, so a slow consumer cannot build an unbounded frame backlog.
    """

    _SENTINEL = object()

    def __init__(
        self,
        decoder: Any,
        grabber: StreamingGrabber,
        *,
        queue_size: int = 30,
    ) -> None:
        self._decoder = decoder
        self._grabber = grabber
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop = threading.Event()
        # Reader-side: skip incoming non-key packets until a keyframe, then
        # resume queueing (including the packets that follow the keyframe).
        self._reader_drop_until_key = threading.Event()
        # Worker-side: discard already queued packets, reset the decoder at the
        # next keyframe, then decode normally again.
        self._decoder_resync = threading.Event()
        self._closed = False
        self._consecutive_errors = 0
        self._thread = threading.Thread(
            target=self._work,
            name="scrcpy-video-decode",
            daemon=True,
        )
        self._thread.start()

    def _drain_queue(self) -> int:
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return dropped
            dropped += 1

    def feed(self, packet: _EncodedPacket) -> None:
        if self._closed or self._stop.is_set():
            return
        if self._reader_drop_until_key.is_set():
            if not (packet.keyframe or packet.config):
                self._grabber.note_queue_drop()
                return
            if packet.keyframe:
                # Drop old queued deltas so the keyframe is a clean restart.
                self._grabber.note_queue_drop(self._drain_queue())
                self._reader_drop_until_key.clear()
        try:
            # Brief backpressure is preferable to dropping a reference chain.
            # The queue is intentionally small; only a genuinely stuck decoder
            # should reach the resynchronization path below.
            self._queue.put(packet, timeout=0.25)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()
            self._grabber.note_queue_drop()
        except queue.Empty:
            pass
        self._reader_drop_until_key.set()
        self._decoder_resync.set()
        self._grabber.note_resync()
        if packet.keyframe:
            # The keyframe itself starts the new clean segment.
            self._grabber.note_queue_drop(self._drain_queue())
            self._reader_drop_until_key.clear()
            with suppress(queue.Full):
                self._queue.put_nowait(packet)
        elif packet.config:
            with suppress(queue.Full):
                self._queue.put_nowait(packet)

    def _reset_decoder(self) -> bool:
        try:
            self._decoder.reset()
            return True
        except Exception as error:  # noqa: BLE001 - decoder implementations vary
            self._grabber.fail_video(f"could not reset H.264 decoder: {error}")
            return False

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._SENTINEL:
                break
            packet: _EncodedPacket = item
            if self._decoder_resync.is_set():
                if packet.config:
                    # Preserve codec config (possibly from an encoder restart)
                    # before the keyframe arrives.
                    with suppress(Exception):
                        self._decoder.feed(packet)
                    continue
                if not packet.keyframe:
                    self._grabber.note_queue_drop()
                    continue
                if not self._reset_decoder():
                    break
                self._decoder_resync.clear()
                self._consecutive_errors = 0
            try:
                self._decoder.feed(packet)
                self._consecutive_errors = 0
            except Exception as error:  # noqa: BLE001 - surface decoder failures
                self._grabber.note_decode_error(f"H.264 decode failed: {error}")
                self._consecutive_errors += 1
                self._decoder_resync.set()
                self._reader_drop_until_key.set()
                if self._consecutive_errors >= 3:
                    self._grabber.fail_video(f"H.264 decoder failed repeatedly: {error}")
                    break
                if not self._reset_decoder():
                    break

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        with suppress(Exception):
            self._decoder.close()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        with suppress(queue.Full):
            self._queue.put_nowait(self._SENTINEL)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)


def _resolve_executable(value: str | Path, label: str) -> str:
    text = str(value)
    if not text:
        raise ValueError(f"{label} path must not be empty")
    candidate = Path(text)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(text)
    if found is None:
        raise TransportError(f"{label} executable not found: {text}")
    return found


def _verify_server(server_path: Path) -> None:
    digest = hashlib.sha256()
    with server_path.open("rb") as server:
        for block in iter(lambda: server.read(65536), b""):
            digest.update(block)
    if digest.hexdigest() != SCRCPY_SERVER_SHA256:
        raise ValueError(
            f"scrcpy-server SHA-256 does not match official v{SCRCPY_VERSION}: "
            f"{server_path}"
        )


def _adb(
    adb: str | Path,
    *args: str,
    timeout: float = 20.0,
) -> str:
    command = [str(adb), *args]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise TransportError(f"ADB {args[0] if args else 'command'} timed out") from error
    except OSError as error:
        raise TransportError(f"could not execute ADB: {error}") from error
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise TransportError(
            f"ADB {args[0] if args else 'command'} failed "
            f"({result.returncode}): {detail}"
        )
    return result.stdout.strip()


def _quiet_adb(adb: str | Path, *args: str) -> None:
    with suppress(Exception):
        _adb(adb, *args, timeout=10.0)


def _connect(port: int, deadline: float) -> socket.socket:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("could not connect to scrcpy ADB forward")
        try:
            connection = socket.create_connection(
                ("127.0.0.1", port),
                timeout=min(1.0, remaining),
            )
        except OSError:
            time.sleep(0.03)
            continue
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return connection


class ScrcpySession:
    """One live scrcpy v3.3.4 session with video, audio and control.

    Use :meth:`start`; the constructor is internal because it must set up ADB,
    the server, the three ordered stream sockets and a decoder atomically.
    """

    def __init__(self, serial: str, server_path: Path, **options: Any) -> None:
        self.serial = serial
        self.server_path = server_path
        self.clock = MediaClock()
        self.grabber = StreamingGrabber(
            stale_after_ms=float(options.get("stale_after_ms", DEFAULT_STALE_AFTER_MS))
        )
        self.touch: TouchController | None = None
        self.release_write_error: str | None = None
        self.info: SessionInfo | None = None
        self.decoder_name = "unknown"
        self._options = options
        self._started_ns = _now_ns()
        self._scid = ""
        self._remote_path = ""
        self._forward_port: int | None = None
        self._server: subprocess.Popen[bytes] | None = None
        self._log: Any = None
        self._video_sock: socket.socket | None = None
        self._audio_sock: socket.socket | None = None
        self._control_sock: socket.socket | None = None
        self._control_lock = threading.RLock()
        self._video_pipeline: _VideoPipeline | None = None
        self._video_reader: threading.Thread | None = None
        self._audio_reader: threading.Thread | None = None
        self._closing = threading.Event()
        self._close_lock = threading.Lock()
        self._closed = False
        self._video_size: tuple[int, int] | None = None
        self._audio_enabled = False
        self._video_sequence = itertools.count(1)
        self._audio_sequence = itertools.count(1)
        self._control_enabled = bool(options.get("control", True))
        self._pts_reliable = True
        self._last_startup_error: str | None = None

    def _device_adb(self, *args: str, timeout: float = 20.0) -> str:
        return _adb(self._adb_path, "-s", self.serial, *args, timeout=timeout)

    def _quiet_device_adb(self, *args: str) -> None:
        _quiet_adb(self._adb_path, "-s", self.serial, *args)

    @classmethod
    def start(
        cls,
        serial: str,
        server_path: str | Path,
        *,
        adb: str | Path = "adb",
        ffmpeg: str | Path = "ffmpeg",
        decoder: DecoderChoice = "auto",
        max_fps: float = 60.0,
        video_bit_rate: int = 8_000_000,
        max_size: int | None = 1280,
        capture_orientation: str | None = None,
        require_landscape: bool = True,
        require_audio: bool = True,
        control: bool = True,
        pixel_format: str = "bgr24",
        power_on: bool = False,
        stay_awake: bool = False,
        connect_timeout: float = 15.0,
        startup_timeout: float = 8.0,
        wait_for_first_frame: bool = True,
        queue_size: int = 8,
        ffmpeg_threads: int = 1,
        remote_path: str | Path | None = None,
        stale_after_ms: float = DEFAULT_STALE_AFTER_MS,
    ) -> ScrcpySession:
        """Start one live session.

        ``serial`` and ``server_path`` are mandatory.  The official v3.3.4
        server SHA-256 is checked before pushing.  ``max_size=1280`` keeps the
        long edge at most 1280 (a 1280x720 or 16:9 1920x1080 panel therefore
        streams 1280x720); pass ``None`` for native size.  ``capture_orientation``
        defaults to ``None`` because the target is already a 1280x720 landscape
        display; pass ``"@90"`` to rotate a portrait-natural phone to landscape.
        :attr:`info.video_size` is checked unless ``require_landscape=False``.
        Audio is direct RAW, 48 kHz stereo s16le.  ``control=False`` enables
        capture-only mode: only the video and audio sockets are connected and
        :attr:`touch` remains ``None``.
        """
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError("live Android transport requires an explicit ADB serial")
        if decoder not in ("auto", "pyav", "ffmpeg"):
            raise ValueError("decoder must be 'auto', 'pyav' or 'ffmpeg'")
        fps = _positive(max_fps, "max_fps")
        bitrate = int(video_bit_rate)
        if bitrate <= 0:
            raise ValueError("video_bit_rate must be positive")
        if max_size is not None:
            max_size = int(max_size)
            if max_size < 8:
                raise ValueError("max_size must be at least 8, or None for native size")
        connect_wait = _positive(connect_timeout, "connect_timeout")
        startup_wait = _positive(startup_timeout, "startup_timeout")
        _positive(stale_after_ms, "stale_after_ms")
        _channel_count(pixel_format)
        if (
            type(require_landscape) is not bool
            or type(require_audio) is not bool
            or type(control) is not bool
        ):
            raise ValueError("require_landscape, require_audio and control must be booleans")
        if type(wait_for_first_frame) is not bool:
            raise ValueError("wait_for_first_frame must be a boolean")
        if int(queue_size) < 1:
            raise ValueError("queue_size must be positive")
        if capture_orientation is not None:
            if not isinstance(capture_orientation, str) or not capture_orientation:
                raise ValueError("capture_orientation must be a non-empty string or None")
            if not _CAPTURE_ORIENTATION_RE.fullmatch(capture_orientation):
                raise ValueError(
                    "capture_orientation must be one of "
                    "0/90/180/270/flip0/flip90/flip180/flip270, optionally @-prefixed"
                )

        server = Path(server_path).resolve(strict=True)
        _verify_server(server)
        adb_path = _resolve_executable(adb, "ADB")
        if _adb(adb_path, "-s", serial, "get-state") != "device":
            raise TransportError(f"ADB device {serial!r} is not available")

        session = cls(
            serial,
            server,
            decoder=decoder,
            max_fps=fps,
            video_bit_rate=bitrate,
            max_size=max_size,
            capture_orientation=capture_orientation,
            require_landscape=require_landscape,
            require_audio=require_audio,
            control=control,
            pixel_format=pixel_format,
            power_on=power_on,
            stay_awake=stay_awake,
            queue_size=int(queue_size),
            ffmpeg_threads=int(ffmpeg_threads),
            stale_after_ms=float(stale_after_ms),
        )
        session._ffmpeg = str(ffmpeg)
        session._adb_path = adb_path
        try:
            session._start(
                connect_timeout=connect_wait,
                startup_timeout=startup_wait,
                wait_for_first_frame=wait_for_first_frame,
                remote_path=remote_path,
            )
        except BaseException as error:
            # Preserve the original public exception type, but attach the server
            # log so protocol/startup failures are diagnosable.
            detail = session._log_tail()
            session.close()
            if detail and isinstance(error, Exception):
                error.add_note(f"scrcpy server log:\n{detail}")
            raise
        return session

    def _start(
        self,
        *,
        connect_timeout: float,
        startup_timeout: float,
        wait_for_first_frame: bool,
        remote_path: str | Path | None,
    ) -> None:
        options = self._options
        self._started_ns = _now_ns()
        self._scid = f"{secrets.randbits(31):08x}"
        self._remote_path = (
            str(remote_path)
            if remote_path is not None
            else f"/data/local/tmp/flyarcaea-live-{self._scid}.jar"
        )
        if not _REMOTE_PATH_RE.fullmatch(self._remote_path):
            raise ValueError(
                "remote_path must be an absolute ASCII Android path containing "
                "only letters, digits, '.', '_', '-' and '/'"
            )
        self._log = tempfile.TemporaryFile()
        try:
            self._device_adb(
                "push",
                str(self.server_path),
                self._remote_path,
                timeout=30.0,
            )
            port_text = self._device_adb(
                "forward",
                "tcp:0",
                f"localabstract:scrcpy_{self._scid}",
            )
            if not port_text.isdecimal() or not 0 < int(port_text) <= 65_535:
                raise TransportError(
                    f"ADB did not return a TCP forward port: {port_text!r}"
                )
            self._forward_port = int(port_text)
            command = [
                str(self._adb_path),
                "-s",
                self.serial,
                "shell",
                f"CLASSPATH={self._remote_path}",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                SCRCPY_VERSION,
                f"scid={self._scid}",
                "tunnel_forward=true",
                "video=true",
                "audio=true",
                f"control={'true' if options.get('control', True) else 'false'}",
                "video_codec=h264",
                "audio_codec=raw",
                "audio_source=output",
                f"max_fps={options['max_fps']:g}",
                f"video_bit_rate={options['video_bit_rate']}",
                "send_device_meta=false",
                "send_dummy_byte=true",
                "send_frame_meta=true",
                "send_codec_meta=true",
                "clipboard_autosync=false",
                "cleanup=false",
                f"power_on={'true' if options['power_on'] else 'false'}",
            ]
            if options.get("max_size") is not None:
                command.append(f"max_size={int(options['max_size'])}")
            if options.get("stay_awake"):
                command.append("stay_awake=true")
            if options.get("capture_orientation") is not None:
                command.append(f"capture_orientation={options['capture_orientation']}")
            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            )
            self._server = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
            deadline = time.monotonic() + connect_timeout
            self._open_streams(deadline)
            self._read_codec_metadata(deadline, startup_timeout)
            self._build_video_pipeline()
            self._start_workers()
            if wait_for_first_frame:
                try:
                    self.grabber.wait_for_video(timeout=startup_timeout)
                    if options["require_audio"]:
                        self.grabber.wait_for_audio(timeout=startup_timeout)
                except TimeoutError as error:
                    self._last_startup_error = f"live streams did not become ready: {error}"
                    raise TransportError(self._last_startup_error) from error
                except TransportError:
                    self._last_startup_error = "live stream failed during startup"
                    raise
            if self.info is None:
                raise TransportError("session info was not initialized")
        except BaseException as error:
            if not self._last_startup_error:
                self._last_startup_error = f"live transport startup failed: {error}"
            raise

    def _open_streams(self, deadline: float) -> None:
        assert self._forward_port is not None
        port = self._forward_port
        video: socket.socket | None = None
        audio: socket.socket | None = None
        control: socket.socket | None = None
        try:
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("scrcpy video socket did not become ready")
                if self._server is not None and self._server.poll() is not None:
                    raise TransportError("scrcpy server exited during connection")
                try:
                    video = _connect(port, deadline)
                    video.settimeout(0.5)
                    dummy = _recv_exact(video, 1, deadline=deadline)
                except (OSError, EOFError, TimeoutError):
                    if video is not None:
                        with suppress(OSError):
                            video.close()
                        video = None
                    time.sleep(0.03)
                    continue
                if dummy != b"\x00":
                    raise ProtocolError(
                        f"scrcpy dummy byte mismatch: {dummy!r}"
                    )
                break
            # The server accepts video, audio and (if enabled) control in this
            # exact order.  Connect all enabled streams before reading codec
            # metadata, otherwise the server is still blocked in accept() and
            # has not started capture.
            audio = _connect(port, deadline)
            if self._control_enabled:
                control = _connect(port, deadline)
            self._video_sock = video
            self._audio_sock = audio
            self._control_sock = control
        except BaseException:
            for sock in (video, audio, control):
                if sock is not None:
                    with suppress(OSError):
                        sock.close()
            raise

    def _read_codec_metadata(self, deadline: float, startup_timeout: float) -> None:
        assert self._video_sock is not None
        assert self._audio_sock is not None
        video_deadline = max(deadline, time.monotonic() + startup_timeout)
        header = _recv_exact(self._video_sock, _CODEC_META_VIDEO.size, deadline=video_deadline)
        codec_id, width, height = _CODEC_META_VIDEO.unpack(header)
        if codec_id != VIDEO_CODEC_H264:
            raise ProtocolError(
                f"scrcpy video codec id {codec_id:#010x} is not H264"
            )
        if not (0 < width <= 65_535 and 0 < height <= 65_535):
            raise ProtocolError(f"invalid scrcpy video size: {width}x{height}")
        if self._options["require_landscape"] and height >= width:
            raise ProtocolError(
                f"scrcpy video is {width}x{height}, not landscape; "
                "set capture_orientation='@90' (the default) or adjust the device"
            )
        self._video_size = (width, height)

        audio_header = _recv_exact(
            self._audio_sock,
            _CODEC_META_AUDIO.size,
            deadline=video_deadline,
        )
        (audio_codec,) = _CODEC_META_AUDIO.unpack(audio_header)
        if audio_codec == 0:
            self.grabber.note_audio_disabled()
            if self._options["require_audio"]:
                raise AudioUnavailable("scrcpy server disabled audio capture")
        elif audio_codec == 1:
            raise AudioUnavailable("scrcpy server reported a fatal audio configuration error")
        elif audio_codec != AUDIO_CODEC_RAW:
            raise ProtocolError(
                f"scrcpy audio codec id {audio_codec:#010x} is not RAW PCM"
            )
        else:
            self._audio_enabled = True

        # Leave enough time for the encoder's first config/frame packets.
        self._video_sock.settimeout(0.5)
        self._audio_sock.settimeout(0.5)
        if self._control_enabled:
            assert self._control_sock is not None
            self._control_sock.settimeout(1.0)
            self.touch = TouchController(
                self._control_sock,
                (width, height),
                lock=self._control_lock,
            )
        else:
            self.touch = None
        self.info = SessionInfo(
            serial=self.serial,
            scid=self._scid,
            server_version=SCRCPY_VERSION,
            video_codec="h264",
            audio_codec="raw" if self._audio_enabled else "disabled",
            video_size=(width, height),
            sample_rate=_AUDIO_SAMPLE_RATE,
            channels=_AUDIO_CHANNELS,
            sample_format="s16le",
            decoder=self.decoder_name,
            started_ns=self._started_ns,
            control=self._control_enabled,
        )

    def _build_video_pipeline(self) -> None:
        if self._video_size is None:
            raise TransportError("video size is unavailable")
        width, height = self._video_size
        pixel_format = self._options["pixel_format"]

        def on_frame(
            data: bytes,
            frame_width: int,
            frame_height: int,
            pts_us: int | None,
            received_ns: int,
            keyframe: bool,
        ) -> None:
            self._on_decoded_frame(
                data,
                frame_width,
                frame_height,
                pts_us,
                received_ns,
                keyframe,
            )

        def on_error(message: str) -> None:
            self.grabber.fail_video(message)

        decoder_choice = self._options["decoder"]
        decoder_object: Any = None
        self._pts_reliable = False
        if decoder_choice in ("auto", "pyav"):
            if importlib.util.find_spec("av") is not None:
                try:
                    decoder_object = _PyAVH264Decoder(
                        pixel_format,
                        on_frame,
                        on_error,
                    )
                    self.decoder_name = "pyav"
                    self._pts_reliable = True
                except Exception as error:  # noqa: BLE001 - optional dependency
                    if decoder_choice == "pyav":
                        raise TransportError(f"could not create PyAV decoder: {error}") from error
                    LOGGER.warning("PyAV decoder unavailable, using ffmpeg: %s", error)
            elif decoder_choice == "pyav":
                raise TransportError("PyAV is not installed for this Python interpreter")
        if decoder_object is None:
            ffmpeg_path = _resolve_executable(self._ffmpeg, "ffmpeg")
            decoder_object = _FFmpegH264Decoder(
                ffmpeg_path,
                width,
                height,
                pixel_format,
                on_frame,
                on_error,
                threads=int(self._options.get("ffmpeg_threads", 1)),
            )
            self.decoder_name = "ffmpeg"
        self._video_pipeline = _VideoPipeline(
            decoder_object,
            self.grabber,
            queue_size=int(self._options.get("queue_size", 8)),
        )
        if self.info is not None:
            self.info = SessionInfo(
                serial=self.info.serial,
                scid=self.info.scid,
                server_version=self.info.server_version,
                video_codec=self.info.video_codec,
                audio_codec=self.info.audio_codec,
                video_size=self.info.video_size,
                sample_rate=self.info.sample_rate,
                channels=self.info.channels,
                sample_format=self.info.sample_format,
                decoder=self.decoder_name,
                started_ns=self.info.started_ns,
                control=self.info.control,
            )

    def _start_workers(self) -> None:
        assert self._video_sock is not None
        self._video_reader = threading.Thread(
            target=self._video_reader_loop,
            name="scrcpy-video-read",
            daemon=True,
        )
        self._video_reader.start()
        if self._audio_enabled:
            assert self._audio_sock is not None
            self._audio_reader = threading.Thread(
                target=self._audio_reader_loop,
                name="scrcpy-audio-read",
                daemon=True,
            )
            self._audio_reader.start()

    def _on_decoded_frame(
        self,
        data: bytes,
        width: int,
        height: int,
        pts_us: int | None,
        received_ns: int,
        keyframe: bool,
    ) -> None:
        channels = _channel_count(self._options["pixel_format"])
        expected = width * height * channels
        if not (0 < width <= 65_535 and 0 < height <= 65_535):
            self.grabber.fail_video(f"decoder produced invalid frame size {width}x{height}")
            return
        if len(data) != expected:
            self.grabber.fail_video(
                f"decoder produced {len(data)} bytes for {width}x{height} "
                f"{self._options['pixel_format']} (expected {expected})"
            )
            return
        if self._video_size != (width, height):
            self._video_size = (width, height)
            if self.touch is not None:
                with suppress(Exception):
                    self.touch.set_screen_size(width, height)
        now = _now_ns()
        frame = VideoFrame(
            sequence=next(self._video_sequence),
            width=width,
            height=height,
            pixel_format=self._options["pixel_format"],
            data=data,
            pts_us=pts_us,
            pts_host_ns=self.clock.to_host_ns(pts_us),
            received_ns=received_ns,
            host_time_ns=now,
            keyframe=keyframe,
            pts_reliable=self._pts_reliable,
        )
        self.grabber.publish_video(frame)

    def _video_reader_loop(self) -> None:
        sock = self._video_sock
        assert sock is not None
        try:
            while not self._closing.is_set():
                header = _recv_exact(sock, _PACKET_HEADER.size, stop=self._closing)
                config, keyframe, pts_us, size = _decode_packet_header(header)
                data = _recv_exact(sock, size, stop=self._closing)
                received_ns = _now_ns()
                self.grabber.note_video_packet(config=config, keyframe=keyframe)
                if config:
                    packet = _EncodedPacket(
                        sequence=0,
                        data=data,
                        pts_us=0,
                        config=True,
                        keyframe=False,
                        received_ns=received_ns,
                    )
                else:
                    self.clock.observe(pts_us, received_ns, "video")
                    packet = _EncodedPacket(
                        sequence=0,
                        data=data,
                        pts_us=pts_us,
                        config=False,
                        keyframe=keyframe,
                        received_ns=received_ns,
                    )
                if self._video_pipeline is not None:
                    self._video_pipeline.feed(packet)
        except EOFError:
            if not self._closing.is_set():
                self.grabber.fail_video("scrcpy video stream closed unexpectedly")
        except (OSError, ValueError, TransportError) as error:
            if not self._closing.is_set():
                self.grabber.fail_video(f"scrcpy video reader failed: {error}")
        except Exception as error:  # noqa: BLE001 - never leave the waiter hanging
            if not self._closing.is_set():
                self.grabber.fail_video(f"scrcpy video reader crashed: {error}")

    def _audio_reader_loop(self) -> None:
        sock = self._audio_sock
        assert sock is not None
        try:
            while not self._closing.is_set():
                header = _recv_exact(sock, _PACKET_HEADER.size, stop=self._closing)
                config, _keyframe, pts_us, size = _decode_packet_header(header)
                data = _recv_exact(sock, size, stop=self._closing)
                received_ns = _now_ns()
                if config:
                    # RAW audio has no config packet; accept and ignore one for
                    # forward-compatible behavior rather than mislabeling PCM.
                    continue
                if len(data) % _AUDIO_BLOCK_ALIGN:
                    self.grabber.note_audio_error(
                        f"RAW audio packet size {size} is not aligned to "
                        f"{_AUDIO_BLOCK_ALIGN} bytes"
                    )
                    continue
                self.grabber.note_audio_packet(len(data))
                self.clock.observe(pts_us, received_ns, "audio")
                chunk = AudioChunk(
                    sequence=next(self._audio_sequence),
                    data=data,
                    pts_us=pts_us,
                    pts_host_ns=self.clock.to_host_ns(pts_us),
                    received_ns=received_ns,
                    host_time_ns=received_ns,
                )
                self.grabber.publish_audio(chunk)
        except EOFError:
            if not self._closing.is_set():
                self.grabber.note_audio_error("scrcpy audio stream closed unexpectedly")
        except (OSError, ValueError, TransportError) as error:
            if not self._closing.is_set():
                self.grabber.note_audio_error(f"scrcpy audio reader failed: {error}")
        except Exception as error:  # noqa: BLE001 - isolate audio from video
            if not self._closing.is_set():
                self.grabber.note_audio_error(f"scrcpy audio reader crashed: {error}")

    @property
    def screen_size(self) -> tuple[int, int] | None:
        return self._video_size

    @property
    def control_enabled(self) -> bool:
        """Whether the control stream was opened and :attr:`touch` is available."""
        return self._control_enabled

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def alive(self) -> bool:
        return (
            not self._closed
            and self._server is not None
            and self._server.poll() is None
        )

    def latest_video(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> VideoFrame | None:
        return self.grabber.latest_video(max_age_ms)

    def latest_audio(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AudioChunk | None:
        return self.grabber.latest_audio(max_age_ms)

    def snapshot(
        self,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AVSnapshot:
        return self.grabber.snapshot(max_age_ms)

    def wait_for_video(
        self,
        timeout: float = 8.0,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> VideoFrame:
        return self.grabber.wait_for_video(timeout, max_age_ms)

    def wait_for_audio(
        self,
        timeout: float = 8.0,
        max_age_ms: float | None = DEFAULT_STALE_AFTER_MS,
    ) -> AudioChunk:
        return self.grabber.wait_for_audio(timeout, max_age_ms)

    def stats(self) -> GrabberStats:
        return self.grabber.stats()

    def _log_tail(self, limit: int = 8192) -> str:
        if self._log is None:
            return ""
        try:
            self._log.seek(0)
            data = self._log.read(limit)
        except (OSError, ValueError):
            return ""
        if not data:
            return ""
        text = data.decode("utf-8", "replace").strip()
        return text

    def _stop_server(self) -> None:
        server = self._server
        if server is None:
            return
        try:
            server.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
        with suppress(OSError):
            server.terminate()
        try:
            server.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            pass
        with suppress(OSError):
            server.kill()
        with suppress(subprocess.TimeoutExpired):
            server.wait(timeout=2.0)

    def close(self) -> None:
        """Release active contacts, close sockets and clean up device state.

        This method is idempotent and never raises.  Active touch contacts are
        released before the control socket is shut down.
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._closing.set()
            touch = self.touch
            if touch is not None:
                with suppress(Exception):
                    touch.close()
                self.release_write_error = touch.release_write_error
            control = self._control_sock
            if control is not None:
                with suppress(OSError):
                    control.shutdown(socket.SHUT_WR)
            for sock in (self._video_sock, self._audio_sock, control):
                if sock is not None:
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                    with suppress(OSError):
                        sock.close()
            pipeline = self._video_pipeline
            if pipeline is not None:
                with suppress(Exception):
                    pipeline.close()
            for thread in (self._video_reader, self._audio_reader):
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=2.0)
            self._stop_server()
            if self._forward_port is not None:
                self._quiet_device_adb(
                    "forward",
                    "--remove",
                    f"tcp:{self._forward_port}",
                )
                self._forward_port = None
            if self._remote_path:
                self._quiet_device_adb(
                    "shell",
                    "rm",
                    "-f",
                    self._remote_path,
                )
                self._remote_path = ""
            self.grabber.shutdown()
            log = self._log
            self._log = None
            if log is not None:
                with suppress(OSError, ValueError):
                    log.close()
            self._video_sock = None
            self._audio_sock = None
            self._control_sock = None
            self._video_pipeline = None
            self.touch = None

    def __enter__(self) -> ScrcpySession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return (
            f"ScrcpySession(serial={self.serial!r}, scid={self._scid!r}, "
            f"state={state}, size={self._video_size!r}, decoder={self.decoder_name!r})"
        )


__all__ = [
    "AudioChunk",
    "AudioUnavailable",
    "AVSnapshot",
    "ClockSnapshot",
    "DEFAULT_STALE_AFTER_MS",
    "GrabberStats",
    "MediaClock",
    "ProtocolError",
    "SCRCPY_SERVER_SHA256",
    "SCRCPY_SERVER_URL",
    "SCRCPY_VERSION",
    "ScrcpySession",
    "SessionClosed",
    "SessionInfo",
    "StreamingGrabber",
    "TouchController",
    "TransportError",
    "VideoFrame",
]

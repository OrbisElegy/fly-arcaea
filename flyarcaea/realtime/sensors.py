"""Small adapters around the live transport and perception packages.

The sibling packages are developed in parallel, so this module keeps the
realtime package tolerant of their public shapes while never inventing sensor
data.  In particular the transport's grabber is newest-frame for video but its
audio producer is tapped here so *every* PCM block is consumed in order.
"""

from __future__ import annotations

import inspect
import math
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class AudioBlock:
    """One original-timestamp PCM block from the transport."""

    sequence: int
    pcm: np.ndarray  # float32 mono in [-1, 1]
    raw: np.ndarray  # original (frames, channels) int16
    pts_ns: int
    recv_ns: int
    host_ns: int | None
    sample_rate: int
    channels: int

    @property
    def duration_s(self) -> float:
        return self.raw.shape[0] / self.sample_rate


def peak_dbfs(values: np.ndarray) -> float:
    if values.size == 0:
        return -120.0
    peak = float(np.max(np.abs(values)))
    if peak <= 1e-9:
        return -120.0
    return round(20.0 * float(np.log10(peak)), 3)


def apply_audio_gain(block: AudioBlock, gain_db: float) -> AudioBlock:
    """Return a perception-only copy with software gain; never touch saved PCM.

    Gain is applied to the normalized interleaved stereo samples.  The original
    block (and therefore WAV/telemetry energy) stays bit-identical.
    """

    if not math.isfinite(gain_db) or abs(gain_db) < 1e-9:
        return block
    factor = 10.0 ** (float(gain_db) / 20.0)
    normalized = block.raw.astype(np.float32) / 32768.0
    boosted = np.clip(normalized * factor, -1.0, 1.0)
    raw = np.clip(boosted * 32767.0, -32768, 32767).astype(np.int16)
    mono = boosted.mean(axis=1).astype(np.float32)
    return AudioBlock(
        sequence=block.sequence,
        pcm=mono,
        raw=raw,
        pts_ns=block.pts_ns,
        recv_ns=block.recv_ns,
        host_ns=block.host_ns,
        sample_rate=block.sample_rate,
        channels=block.channels,
    )


def downmix_pcm(chunk: Any) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return ``(mono_float32, raw_int16_2d, sample_rate, channels)``.

    ``AudioChunk`` carries interleaved little-endian s16.  A caller may also
    provide an already-decoded NumPy array.  No resampling is performed: PTS is
    the authority and the perceiver receives the original block boundaries.
    """

    if hasattr(chunk, "to_numpy"):
        raw = np.asarray(chunk.to_numpy())
    elif hasattr(chunk, "pcm"):
        raw = np.asarray(chunk.pcm)
    else:
        raw = np.asarray(chunk)
    if raw.ndim == 1:
        raw = raw.reshape(-1, 1)
    if raw.ndim != 2:
        raise ValueError(f"audio block must be 1-D or 2-D, got {raw.shape}")
    channels = int(getattr(chunk, "channels", raw.shape[1]) or raw.shape[1])
    if channels != raw.shape[1]:
        if raw.shape[1] == 1:
            raw = np.repeat(raw, channels, axis=1)
        else:
            channels = raw.shape[1]
    if raw.dtype != np.int16:
        # Be explicit: transport is s16le; other inputs are interpreted as
        # normalized float already, not silently scaled twice.
        if np.issubdtype(raw.dtype, np.floating):
            mono = raw.astype(np.float32, copy=False).mean(axis=1)
            mono = np.clip(mono, -1.0, 1.0)
            raw_i16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)[:, None]
            return mono, raw_i16, int(getattr(chunk, "sample_rate", 48_000)), 1
        raw = raw.astype(np.int16)
    mono = raw.astype(np.float32).mean(axis=1) / 32768.0
    sample_rate = int(getattr(chunk, "sample_rate", 48_000))
    return mono, raw, sample_rate, channels

def audio_block(chunk: Any) -> AudioBlock:
    mono, raw, sample_rate, channels = downmix_pcm(chunk)
    return AudioBlock(
        sequence=int(getattr(chunk, "sequence", 0)),
        pcm=mono,
        raw=raw,
        pts_ns=int(getattr(chunk, "pts_us", 0)) * 1000
        if hasattr(chunk, "pts_us")
        else int(getattr(chunk, "pts_ns", 0)),
        recv_ns=int(getattr(chunk, "received_ns", 0)),
        host_ns=getattr(chunk, "pts_host_ns", None),
        sample_rate=sample_rate,
        channels=channels,
    )


class AudioTap:
    """Capture every audio block published by a ``StreamingGrabber``.

    The transport intentionally keeps only the newest audio chunk for display
    use.  A controller must not silently skip blocks, so the instance-level
    ``publish_audio`` is wrapped before the session starts producing.  The
    original publisher is still called, preserving transport statistics.
    """

    def __init__(self, grabber: Any, *, max_blocks: int = 4096) -> None:
        self._grabber = grabber
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_blocks)
        self._original: Callable[[Any], None] | None = None
        self.dropped = 0
        self.installed = False
        self.sequence_gaps = 0
        self.missing_blocks = 0
        self.duplicate_blocks = 0
        self.out_of_order = 0
        self.first_sequence: int | None = None
        self.last_sequence: int | None = None

    def _note_sequence(self, sequence: int) -> None:
        if self.first_sequence is None:
            self.first_sequence = sequence
        previous = self.last_sequence
        if previous is not None:
            if sequence == previous:
                self.duplicate_blocks += 1
            elif sequence < previous:
                self.out_of_order += 1
            elif sequence > previous + 1:
                self.sequence_gaps += 1
                self.missing_blocks += sequence - previous - 1
        self.last_sequence = sequence

    def install(self) -> None:
        if self.installed:
            return
        original = self._grabber.publish_audio
        self._original = original

        def publish(chunk: Any) -> None:
            sequence = getattr(chunk, "sequence", None)
            if isinstance(sequence, int):
                self._note_sequence(sequence)
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                self.dropped += 1
            original(chunk)

        self._grabber.publish_audio = publish  # type: ignore[method-assign]
        self.installed = True

    def uninstall(self) -> None:
        if not self.installed:
            return
        if self._original is not None:
            self._grabber.publish_audio = self._original  # type: ignore[method-assign]
        self.installed = False

    def drain(self, limit: int | None = None) -> list[Any]:
        blocks: list[Any] = []
        while limit is None or len(blocks) < limit:
            try:
                blocks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return blocks

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def stats(self) -> dict[str, int | None]:
        return {
            "queue_dropped": self.dropped,
            "pending": self.pending,
            "first_sequence": self.first_sequence,
            "last_sequence": self.last_sequence,
            "sequence_gaps": self.sequence_gaps,
            "missing_blocks": self.missing_blocks,
            "duplicate_blocks": self.duplicate_blocks,
            "out_of_order": self.out_of_order,
        }


def _construct(cls: Any, calibration: Any, config: Any) -> Any:
    """Call a perception constructor across the documented variants."""

    attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if config is not None and calibration is not None:
        attempts.extend(
            [
                ((calibration, config), {}),
                ((), {"calibration": calibration, "config": config}),
            ]
        )
    if calibration is not None:
        attempts.extend(
            [
                ((calibration,), {}),
                ((), {"calibration": calibration}),
                ((), {"config": calibration}),
            ]
        )
    if config is not None:
        attempts.extend([((config,), {}), ((), {"config": config})])
    attempts.append(((), {}))
    errors: list[str] = []
    for args, kwargs in attempts:
        try:
            return cls(*args, **kwargs)
        except TypeError as error:
            errors.append(str(error))
    raise TypeError(f"could not construct {cls!r}: {'; '.join(errors[-3:])}")


def load_vision_perceiver(calibration: Any = None, config: Any = None) -> Any:
    """Load the sibling VisionPerceiver without hard-coding its module path."""

    tries = (
        "flyarcaea.perception:VisionPerceiver",
        "flyarcaea.perception.vision:VisionPerceiver",
    )
    errors: list[str] = []
    for target in tries:
        module_name, _, attribute = target.partition(":")
        try:
            module = __import__(module_name, fromlist=[attribute])
            cls = getattr(module, attribute)
        except (ImportError, AttributeError) as error:
            errors.append(f"{target}: {error}")
            continue
        return _construct(cls, calibration, config)
    raise ImportError("VisionPerceiver is not available; tried " + "; ".join(errors))


def load_audio_perceiver(config: Any = None) -> Any | None:
    """Load AudioPerceiver, returning None when that sibling is not ready yet."""

    tries = (
        "flyarcaea.perception:AudioPerceiver",
        "flyarcaea.perception.audio:AudioPerceiver",
    )
    for target in tries:
        module_name, _, attribute = target.partition(":")
        try:
            module = __import__(module_name, fromlist=[attribute])
            cls = getattr(module, attribute)
        except (ImportError, AttributeError):
            continue
        return _construct(cls, None, config)
    return None


def process_audio_block(perceiver: Any, block: AudioBlock) -> Any:
    """Call ``process_block`` with as much original timing as it accepts.

    The documented API is ``process_block(pcm)`` but newer causal audio
    implementations may accept the block PTS.  Passing PTS avoids re-zeroing the
    audio stream and keeps A/V on one device timeline.
    """

    method = getattr(perceiver, "process_block", None)
    if method is None:
        method = getattr(perceiver, "process", None)
    if method is None:
        raise TypeError("AudioPerceiver has neither process_block nor process")
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    accepts = lambda name: name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    kwargs: dict[str, Any] = {}
    for name in ("pts_ns", "pts_us", "timestamp_ns"):
        if accepts(name):
            kwargs[name] = block.pts_ns if name != "pts_us" else block.pts_ns // 1000
            break
    if accepts("sample_rate"):
        kwargs["sample_rate"] = block.sample_rate
    # Preserve the original interleaved block (typically stereo s16le).  The
    # AudioPerceiver downmixes internally; sending a pre-downmixed mono copy
    # would throw away original block/channel evidence.
    pcm = block.raw if block.raw.ndim == 2 and block.raw.shape[1] in (1, 2) else block.pcm
    if kwargs:
        return method(pcm, **kwargs)
    return method(pcm)


def frame_to_rgb(frame: Any) -> np.ndarray:
    """Return the actual decoded RGB frame and verify the transport metadata."""

    if hasattr(frame, "to_numpy"):
        image = frame.to_numpy()
    elif hasattr(frame, "rgb"):
        image = frame.rgb
    elif hasattr(frame, "frame"):
        image = frame.frame
    else:
        image = frame
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"decoded video frame must be HxWx3/4, got {image.shape}")
    pixel_format = str(getattr(frame, "pixel_format", "rgb24")).lower()
    if image.shape[2] == 4:
        # Decoder formats are alpha-last in transport.
        image = image[:, :, :3]
    if pixel_format in ("bgr24", "bgra"):
        image = image[:, :, ::-1]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    declared = _frame_size(frame)
    actual = (int(image.shape[1]), int(image.shape[0]))
    if declared is not None and declared != actual:
        raise ValueError(
            f"transport frame metadata {declared[0]}x{declared[1]} does not match "
            f"decoded image {actual[0]}x{actual[1]}"
        )
    return np.ascontiguousarray(image)


def _frame_size(frame: Any) -> tuple[int, int] | None:
    width = getattr(frame, "width", None)
    height = getattr(frame, "height", None)
    if isinstance(width, (int, np.integer)) and isinstance(height, (int, np.integer)):
        if width > 0 and height > 0:
            return int(width), int(height)
    return None


def frame_pts_ns(frame: Any) -> int:
    pts = getattr(frame, "pts_ns", None)
    if pts is None and hasattr(frame, "pts_us"):
        pts_us = getattr(frame, "pts_us")
        pts = None if pts_us is None else int(pts_us) * 1000
    if pts is None:
        raise ValueError("decoded video frame has no original device PTS")
    return int(pts)


def frame_recv_ns(frame: Any) -> int:
    value = getattr(frame, "received_ns", None)
    if value is None:
        value = getattr(frame, "host_time_ns", None)
    if value is None:
        raise ValueError("decoded video frame has no host receive timestamp")
    return int(value)


def frame_host_ns(frame: Any) -> int | None:
    value = getattr(frame, "pts_host_ns", None)
    return None if value is None else int(value)


def iter_audio_blocks(tap: AudioTap) -> Iterable[Any]:
    while True:
        blocks = tap.drain()
        if not blocks:
            return
        yield from blocks

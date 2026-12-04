"""PyAV adapter for offline RGB frames and their native timestamps."""

from __future__ import annotations

from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from fractions import Fraction
import json

import numpy as np

from .encoder import RetinalEncoder, StimulationBatch


def encode_video(
    path: str | Path,
    encoder: RetinalEncoder,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[StimulationBatch]:
    """Encode an inclusive video interval, in display order, using native PTS."""

    for image, pts_ns in iter_rgb_frames(path, start_s=start_s, end_s=end_s):
        yield encoder.encode(image, pts_ns)


def iter_rgb_frames(
    path: str | Path, *, start_s: float = 0.0, end_s: float | None = None
) -> Iterator[tuple[np.ndarray, int]]:
    """Decode RGB and presentation timestamps without vision processing."""

    if not isfinite(start_s) or start_s < 0.0:
        raise ValueError("video start time must be finite and nonnegative")
    if end_s is not None and (not isfinite(end_s) or end_s < start_s):
        raise ValueError("video end time must be finite and at or after the start time")
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required to encode an offline video") from error

    start_ns = round(start_s * 1_000_000_000)
    end_ns = None if end_s is None else round(end_s * 1_000_000_000)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("the recording contains no video stream")
        stream = container.streams.video[0]
        if start_ns > 0:
            try:
                container.seek(start_ns // 1000, backward=True)
            except av.error.FFmpegError:
                pass
        for frame in container.decode(stream):
            time_base = frame.time_base or stream.time_base
            if frame.pts is None or time_base is None:
                raise ValueError("video frame does not have a presentation timestamp")
            pts_ns = round(frame.pts * time_base * 1_000_000_000)
            if pts_ns < start_ns:
                continue
            if end_ns is not None and pts_ns > end_ns:
                break
            yield frame.to_ndarray(format="rgb24"), pts_ns


def iter_capture_rgb(folder: Path, *, start_s=0.0, end_s=None):
    """Read a project's H.264 packet archive on its recorded music-relative PTS clock."""
    import av

    # Original packet archives can start before the recorded music origin.
    if not isfinite(start_s) or (end_s is not None and
                                (not isfinite(end_s) or end_s < start_s)):
        raise ValueError("Invalid capture time interval")
    metadata = json.loads((folder/"report.json").read_bytes())
    origin_ns = int(metadata["music_origin_pts_us"])*1000 + round(metadata["audio_offset_ms"]*1e6)
    begin_ns = round(start_s*1e9)
    end_ns = None if end_s is None else round(end_s*1e9)
    packets = [tuple(map(int,line.split())) for line in
               (folder/"video-pts.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    first = max((i for i,(t,_,header,key) in enumerate(packets)
                 if not header and key and t*1000-origin_ns<=begin_ns),default=0)
    codec = av.CodecContext.create("h264","r")
    config = b""
    def output(decoded):
        for frame in decoded:
            if frame.pts is None:
                raise ValueError("A decoded capture frame has no presentation timestamp")
            stamp = round(frame.pts*(frame.time_base or Fraction(1,1_000_000))*1_000_000_000)-origin_ns
            if stamp >= begin_ns:
                yield frame,stamp
    with (folder/"video.h264").open("rb") as source:
        for i,(t,size,header,_) in enumerate(packets):
            if size<0:
                raise ValueError("Negative video packet size")
            if i<first and not header:
                source.seek(size,1)
                continue
            raw = source.read(size)
            if len(raw)!=size:
                raise ValueError("Truncated capture packet")
            if header:
                config = raw
                continue
            packet = av.Packet(config+raw)
            config = b""
            packet.pts = packet.dts = t
            packet.time_base = Fraction(1,1_000_000)
            for frame,stamp in output(codec.decode(packet)):
                if end_ns is not None and stamp>end_ns:
                    return
                yield frame.to_ndarray(format="rgb24"),stamp
        for frame,stamp in output(codec.decode(None)):
            if end_ns is not None and stamp>end_ns:
                return
            yield frame.to_ndarray(format="rgb24"),stamp

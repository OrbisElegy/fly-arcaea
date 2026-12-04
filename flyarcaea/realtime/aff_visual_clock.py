"""Align approaching notes in an AFF rehearsal to a calibrated prior recording."""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
import math
from pathlib import Path

import cv2
import numpy as np


def note_features(rgb: np.ndarray) -> np.ndarray:
    """Summarize the colored approach field above the judgement line at 16:9."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an RGB24 frame")
    small = cv2.resize(rgb, (96, 54), interpolation=cv2.INTER_AREA)
    roi = small[15:40, 8:88].astype(np.int16)
    red, green, blue = roi.transpose(2, 0, 1)
    cyan = np.clip(np.minimum(green - red, blue - red), 0, 127)
    blue_excess = np.clip(blue - green, 0, 127)
    colors = np.stack((cyan, blue_excess), axis=-1).astype(np.uint8)
    colors[10:24, 31:49] = 0  # Exclude combo digits and central hit effects.
    return colors.ravel()


def build_reference(capture: Path, output: Path, start_ms=None, end_ms=None) -> int:
    """Read an indexed H.264 archive on its original device media clock."""
    import av

    report = json.loads((capture / "report.json").read_text(encoding="utf-8"))
    origin = report["music_origin_pts_us"]
    if not isinstance(origin, int):
        raise ValueError("capture has no integer music_origin_pts_us")
    if start_ms is not None and end_ms is not None and end_ms <= start_ms:
        raise ValueError("end_ms must follow start_ms")
    codec = av.CodecContext.create("h264", "r")
    times, features = [], []
    config = b""
    with (capture / "video.h264").open("rb") as source, (capture / "video-pts.txt").open(encoding="utf-8") as index:
        for line in index:
            pts, size, header, _ = map(int, line.split())
            if size <= 0:
                raise ValueError("invalid indexed packet size")
            raw = source.read(size)
            if len(raw) != size:
                raise ValueError("truncated indexed video packet")
            if header:
                config = raw
                continue
            packet = av.Packet(config + raw)
            config = b""
            packet.pts = packet.dts = pts
            packet.time_base = Fraction(1, 1_000_000)
            for frame in codec.decode(packet):
                t = (frame.pts - origin) / 1000
                if start_ms is not None and t < start_ms:
                    continue
                if end_ms is not None and t > end_ms:
                    continue
                if times and t <= times[-1]:
                    raise ValueError("nonmonotonic reference video PTS")
                image = frame.reformat(width=384, height=216, format="rgb24").to_ndarray()
                times.append(t)
                features.append(note_features(image))
        if source.read(1):
            raise ValueError("video contains bytes absent from the packet index")
    if len(times) < 8:
        raise ValueError("too few reference samples")
    with output.open("wb") as stream:
        np.savez_compressed(stream, t=np.asarray(times), f=np.asarray(features))
    return len(times)


class VisualClock:
    """Estimate a dispatch correction using current frames and an earlier rehearsal."""

    def __init__(self, reference, *, dispatch_offset_ms: float):
        self.reference = str(reference)
        self.dispatch_offset_ms = float(dispatch_offset_ms)
        with np.load(reference, allow_pickle=False) as values:
            self.times = values["t"]
            self.features = values["f"]
        if (not math.isfinite(self.dispatch_offset_ms) or self.times.ndim != 1
                or not np.isfinite(self.times).all() or len(self.times) < 8
                or np.any(np.diff(self.times) <= 0) or self.features.dtype != np.uint8
                or self.features.shape != (len(self.times), 4000)):
            raise ValueError("invalid visual clock reference or dispatch offset")
        self.history = deque()
        self.last = self.last_update = -math.inf
        self.changes = []
        self.samples = []
        self.delta = 0.

    def estimate(self, audio_ms: float, feature: np.ndarray) -> float | None:
        lo, hi = np.searchsorted(self.times, [audio_ms - 100, audio_ms + 100])
        if hi - lo < 6:
            return None
        candidates = self.features[lo:hi].astype(np.int16)
        moving = np.ptp(candidates, axis=0) >= 18
        if np.count_nonzero(moving) < 38:
            return None
        errors = np.mean(np.abs(candidates[:, moving] - feature[moving]), axis=1)
        best = int(np.argmin(errors))
        if best == 0 or best == len(errors) - 1:
            return None
        matched_ms = self.times[lo + best]
        other = np.abs(self.times[lo:hi] - matched_ms) >= 46
        if not other.any() or errors[best] > 25 or np.median(errors[other]) - errors[best] < 4.5:
            return None
        return float(audio_ms - matched_ms)

    def _vote(self, audio_ms, feature):
        estimate = self.estimate(audio_ms, feature)
        if estimate is not None:
            self.history.append((audio_ms, estimate))
            self.samples.append([round(audio_ms, 2), round(estimate, 2)])
        while self.history and self.history[0][0] < audio_ms - 2300:
            self.history.popleft()
        if (len(self.history) < 8 or self.history[-1][0] - self.history[0][0] < 450
                or audio_ms - self.last_update < 400):
            return
        values = np.array([value for _, value in self.history])
        target = float(np.median(values))
        spread = float(np.percentile(np.abs(values - target), 75))
        if spread > 12 or abs(target) > 75 or abs(target - self.delta) < 3.5:
            return
        correction = self.delta + float(np.clip(target - self.delta, -24, 24))
        self.changes.append(dict(start_chart_ms=audio_ms - self.dispatch_offset_ms,
                                 previous_delta_ms=self.delta, delta_ms=correction, ramp_ms=350,
                                 anchors=len(values), mad_p75_ms=spread))
        self.delta = correction
        self.last_update = audio_ms

    def observe(self, audio_ms, rgb):
        if audio_ms - self.last >= 52:
            self.last = audio_ms
            self._vote(audio_ms, note_features(rgb))
        return self.changes[-1] if self.changes else None

    def report(self):
        return dict(source="observed note motion versus verified reference", reference=self.reference,
                    changes=self.changes, final_delta_ms=self.delta, samples=self.samples)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-ms", type=float)
    parser.add_argument("--end-ms", type=float)
    args = parser.parse_args()
    print(build_reference(args.capture, args.output, args.start_ms, args.end_ms), "reference frames")

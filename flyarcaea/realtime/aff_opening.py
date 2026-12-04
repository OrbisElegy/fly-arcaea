"""Estimate song time from the moving notes of a calibrated quiet chart opening."""
from collections import deque

import cv2
import numpy as np


def opening_patch(rgb):
    """Return the distant playfield between the pause and song panels."""
    return cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)[:75, 110:210].astype(np.int16)


def moving_arc_mask(patch, empty):
    red, green, blue = np.moveaxis(patch, -1, 0)
    coloured = ((blue - red > 33) & (green - red > 9)) | ((red - green > 21) & (blue - green > 12))
    y, x = np.ogrid[:75, :100]
    return coloured & (np.max(abs(patch - empty), axis=2) > 24) & (abs(x - 50) < 24 + y * .53)


class OpeningHeadClock:
    """Estimate a visual song epoch from an advancing sequence of unique matches."""

    def __init__(self, reference):
        times = np.asarray(reference["times"])
        masks = np.asarray(reference["masks"], dtype=bool)
        empty = np.asarray(reference["blank"])
        if (times.ndim != 1 or len(times) < 4 or masks.shape != (len(times), 75, 100) or
                empty.shape != (75, 100, 3) or not np.all(np.diff(times) > 0) or not np.isfinite(times).all()):
            raise ValueError("invalid opening reference frames or times")
        self.ref = dict(reference, times=times, masks=masks, blank=empty.astype(np.int16),
                        counts=masks.sum(axis=(1, 2)))
        self.rows = deque(maxlen=6)
        self.accepted = None
        self.last_pts = None

    def observe(self, pts_us, rgb):
        if self.accepted is not None:
            return self.accepted
        if self.last_pts is not None and pts_us <= self.last_pts:
            return None
        self.last_pts = pts_us
        mask = moving_arc_mask(opening_patch(rgb), self.ref["blank"])
        count = mask.sum()
        if count < 45:
            return None
        overlap = (self.ref["masks"] & mask).sum(axis=(1, 2))
        scores = 2 * overlap / np.maximum(1, self.ref["counts"] + count)
        best = int(np.argmax(scores))
        reference_ms = float(self.ref["times"][best])
        alternatives = scores[np.abs(self.ref["times"] - reference_ms) > 85]
        if scores[best] < .73 or not len(alternatives) or scores[best] - alternatives.max() < .075:
            return None
        epoch_us = pts_us - 1000 * reference_ms
        self.rows.append((pts_us, reference_ms, float(scores[best]), epoch_us))
        if len(self.rows) >= 4:
            media_pts_us, matched_ms, _, epochs = np.asarray(self.rows).T
            if (75 <= matched_ms[-1] - matched_ms[0] <= 300 and np.ptp(epochs) <= 27000 and
                    np.ptp(media_pts_us) >= 75000 and np.all(np.diff(matched_ms) >= 0)):
                self.accepted = dict(pts_us=round(float(np.median(epochs))), observations=list(self.rows),
                                     last_reference_ms=reference_ms, reference=self.ref["path"])
        return self.accepted


class FirstFloorTapClock:
    """Estimate the first floor crossing from its current perspective motion.

    The AFF identifies the opening lane and chart time. The inverse-depth slope
    comes from this play, so changing note speed does not rescale song time.
    Coordinates are normalized to the game capture before the 640x360 resize.
    """

    def __init__(self, lane_x, line_y, crossing_audio_ms):
        if not (0 < lane_x < 1 and .5 < line_y < 1 and np.isfinite(crossing_audio_ms)):
            raise ValueError("invalid floor opening geometry or chart time")
        self.line_y = float(line_y) * 360
        self.lane_x = float(lane_x) * 640
        self.crossing_audio_ms = float(crossing_audio_ms)
        self.ys = np.arange(45, min(310, int(self.line_y)))
        depth = (self.ys + 10) / (self.line_y + 10)
        center = 320 + (self.lane_x - 320) * depth
        self.xs = np.clip(np.rint(center[:, None] + depth[:, None] * np.arange(-25, 26, 4)), 0, 639).astype(int)
        self.track = deque()
        self.predictions = deque(maxlen=3)
        self.recent_bands = deque(maxlen=8)
        self.last_pts = None
        self.accepted = None

    def _heads(self, rgb):
        image = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        bands = image[self.ys[:, None], self.xs].astype(np.int16)
        r, g, b = np.moveaxis(bands, -1, 0)
        cyan = (b - r > 45) & (g - r > 22) & (b > 125) & (g > 105)
        lavender = ((b > 174) & (g > 138) & (r > 155) & (b - g > 8)
                    & (b - r < 53) & (r - g > -3) & (r - g < 63))
        # On a light playfield lavender bars can be upcoming sky taps. Use the
        # nearby road surface to distinguish them from dark-side floor taps.
        bright_road = np.median(image[260:285:4, 225:416:8, 1]) > 145
        floor_colour = cyan if bright_road else cyan | lavender
        stripe = floor_colour.mean(axis=1) >= .80
        edges = np.flatnonzero(np.diff(np.r_[False, stripe, False])).reshape(-1, 2)
        return [self.ys[0] + (start + end - 1) / 2 for start, end in edges
                if start > 0 and end < len(stripe) and 2 <= end - start <= 42]

    def observe(self, pts_us, rgb):
        if self.accepted is not None:
            return self.accepted
        if self.last_pts is not None and pts_us <= self.last_pts:
            return None
        if self.last_pts is not None and pts_us - self.last_pts > 90000:
            self.recent_bands.clear()
        self.last_pts = pts_us
        if self.track and pts_us - self.track[-1][0] > 90000:
            self.track.clear()
            self.predictions.clear()
        bands = self._heads(rgb)
        # A static sky or judgement line can have the same colour as a floor head.
        heads = [y for y in bands if sum(any(abs(y - old) <= 1 for old in row)
                                         for row in self.recent_bands) < 5]
        self.recent_bands.append(bands)
        if self.track:
            last_pts, last_y = self.track[-1]
            elapsed_ms = (pts_us - last_pts) / 1000
            candidates = [y for y in heads if last_y - 1 <= y <= last_y + 2.5 * elapsed_ms + 2]
            if not candidates:
                return None
            y = min(candidates, key=lambda height: abs(height - last_y))
        else:
            candidates = [y for y in heads if y < self.line_y * .55]
            if not candidates:
                return None
            y = max(candidates)
        self.track.append((pts_us, y))
        while pts_us - self.track[0][0] > 210000:
            self.track.popleft()
        if len(self.track) < 5 or pts_us - self.track[0][0] < 75000 or y - self.track[0][1] < 31:
            return None
        stamps, height = np.array(self.track).T
        relative_ms = (stamps - pts_us) / 1000
        # Effective vanishing point for note centres on the 640x360 floor.
        # The slope, which changes with scroll speed, is fitted for each approach.
        inverse_depth = 1 / (height + 17)
        slope, intercept = np.polyfit(inverse_depth, relative_ms, 1)
        horizon_ms = slope / (self.line_y + 17) + intercept
        residuals = abs(relative_ms - (inverse_depth * slope + intercept))
        # A game frame may persist for one display refresh. Keep a bounded
        # outlier while requiring the rest of the approach and forecasts to agree.
        if (slope >= 0 or not 75 <= horizon_ms <= 190 or
                np.percentile(residuals, 80) > 10 or residuals.max() > 19):
            self.predictions.clear()
            return None
        self.predictions.append(pts_us + 1000 * horizon_ms)
        if len(self.predictions) == 3 and np.ptp(self.predictions) <= 9000:
            crossing = round(float(np.median(self.predictions)))
            self.accepted = dict(pts_us=round(crossing - self.crossing_audio_ms * 1000),
                                 crossing_pts_us=crossing, last_frame_pts_us=pts_us,
                                 horizon_ms=(crossing - pts_us) / 1000, slope_ms_px=float(slope),
                                 observations=list(self.track), reference="first_floor_kinematics")
        return self.accepted

"""Causal perspective forecast against an explicitly calibrated apparent tap width."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from .arctap import ArcTapObservation

if TYPE_CHECKING:
    from .arctap_shadow import ArcTapShadowEstimate


@dataclass(frozen=True, slots=True)
class ArcTapEstimate:
    hit_pts_ns: int
    xy: tuple[float, float]


def project_arctap(
    track: ArcTapObservation,
    frame_size: tuple[int, int],
    contact_width_fraction: float,
) -> ArcTapEstimate | None:
    """Forecast the plane defined by apparent width, using only the current track history.

    Inverse width estimates time under perspective. Fitting center against
    apparent width preserves the projected height of each individual object.
    The plane is a replay calibration, separate from a verified hit position.
    """
    width, height = frame_size
    if width <= 0 or height <= 0 or not (isfinite(contact_width_fraction) and 0 < contact_width_fraction <= 1):
        raise ValueError("Invalid frame size or calibrated contact width")
    if not (track.fresh and track.confirmed) or len(track.history) < 3:
        return None
    samples = track.history
    if samples[-1].source_pts_ns != track.source_pts_ns:
        return None
    times = np.array([(sample.source_pts_ns - track.source_pts_ns) / 1e6 for sample in samples])
    sizes = np.array([sample.width_px for sample in samples])
    target_width = contact_width_fraction * width
    if (times[0] > -30 or np.any(np.diff(times) <= 0) or np.any(sizes <= 0)
            or sizes[-1] < 1.035 * sizes[0] or np.any(np.diff(sizes) < -3)
            or not sizes[-1] < target_width):
        return None

    time_basis = np.column_stack((times, np.ones(len(times))))
    inverse_slope, inverse_now = np.linalg.lstsq(time_basis, 1.0 / sizes, rcond=None)[0]
    if inverse_slope >= 0:
        return None
    projected_inverse = time_basis @ (inverse_slope, inverse_now)
    if np.any(projected_inverse <= 0):
        return None
    width_error = float(np.max(np.abs(1.0 / projected_inverse - sizes)))
    eta_ms = (1.0 / target_width - inverse_now) / inverse_slope
    if width_error > max(3.0, 0.032 * sizes[-1]) or not 0 < eta_ms <= 300:
        return None

    xy_samples = np.asarray([sample.xy_px for sample in samples])
    size_basis = np.column_stack((sizes - sizes[-1], np.ones(len(sizes))))
    position_coefficients = np.linalg.lstsq(size_basis, xy_samples, rcond=None)[0]
    position_error = float(np.max(np.linalg.norm(size_basis @ position_coefficients - xy_samples, axis=1)))
    predicted = (np.asarray((target_width - sizes[-1], 1.0)) @ position_coefficients) / (width, height)
    if position_error > max(5.0, 0.045 * sizes[-1]) or not all(0 <= value <= 1 for value in predicted):
        return None
    return ArcTapEstimate(
        hit_pts_ns=track.source_pts_ns + round(eta_ms * 1e6),
        xy=(float(predicted[0]), float(predicted[1])),
    )


def project_arctap_from_shadow(
    track: ArcTapObservation,
    frame_size: tuple[int, int],
    shadow: ArcTapShadowEstimate,
) -> ArcTapEstimate | None:
    """Project the measured cuboid center against the matched floor depth."""
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid frame size")
    if (not (track.fresh and track.confirmed) or shadow.track_id != track.track_id
            or shadow.source_pts_ns != track.source_pts_ns
            or not 0 < shadow.crossing_pts_ns - track.source_pts_ns <= 300_000_000):
        return None
    centers = {sample.source_pts_ns: sample.xy_px for sample in track.history}
    joint = [(item.center_xy_px[1], centers[item.source_pts_ns])
             for item in shadow.history if item.source_pts_ns in centers]
    if len(joint) < 3:
        return None
    depth = np.array([y for y, _ in joint])
    if not depth[-1] < shadow.floor_y_px or depth[-1] - depth[0] < 18 or np.any(np.diff(depth) <= 0):
        return None
    xy = np.array([point for _, point in joint])
    basis = np.column_stack((depth - depth[-1], np.ones(len(depth))))
    line = np.linalg.lstsq(basis, xy, rcond=None)[0]
    position_error = float(np.max(np.linalg.norm(basis @ line - xy, axis=1)))
    predicted = (np.array((shadow.floor_y_px - depth[-1], 1.0)) @ line) / (width, height)
    if position_error > max(5.0, .045 * track.width_px) or not all(0 <= value <= 1 for value in predicted):
        return None
    return ArcTapEstimate(shadow.crossing_pts_ns, (float(predicted[0]), float(predicted[1])))

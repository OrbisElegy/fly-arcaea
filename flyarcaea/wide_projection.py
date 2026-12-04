"""Project the built-in 16:9 wide-camera transition onto a calibrated touch plane."""
from dataclasses import replace
from itertools import groupby
from math import ceil

from .chart import parse_aff


def project_wide_16x9(text, events, mapping):
    controls = []
    parse_aff(text, fixed_projection=True, widen_controls=controls)
    camera = []
    for start, name, duration, value in sorted(controls):
        if name != "enwidencamera":
            continue
        if camera and start < camera[-1][0] + camera[-1][1]:
            raise ValueError("overlapping wide-camera transitions need separate calibration")
        camera.append((start, duration, camera[-1][3] if camera else 0, value))
    def factor(t):
        value = 0.
        for start, duration, before, after in camera:
            if t < start:
                break
            if duration and t < start + duration:
                return before + (after - before) * (t - start) / duration
            value = after
        return value

    # At 16:9 the reference camera at (0,9,9) translates by (0,4.5,4.5).
    # Express the input plane relative to its centre before the screen map.
    def point(event, t, phase):
        scale = 1 + .5 * factor(t)
        x = .5 + (event.x - .5) / scale
        px, py = mapping.project(event.surface, x, event.y / scale)
        return replace(event, t_ms=t, x=px, y=py, phase=phase)

    ticks = {time: list(batch) for time, batch in groupby(events, key=lambda e: e.t_ms)}
    # A held neural contact needs screen motion when the camera moves even if
    # its chart-space coordinates are stationary. Preserve the original DOWN/UP.
    for start, duration, _, _ in camera:
        steps = max(1, ceil(duration / (1000 / 60)))
        for i in range(steps + 1):
            ticks.setdefault(round(start + duration*i/steps, 3), [])
    active, sent, result = {}, {}, []
    extra = 0
    for t, batch in sorted(ticks.items()):
        updated = set()
        for event in batch:
            finger = event.contact_id
            projected = point(event, t, event.phase)
            result.append(projected)
            updated.add(finger)
            if event.phase == "up":
                del active[finger], sent[finger]
            else:
                active[finger], sent[finger] = event, projected
        for finger in active.keys() - updated:
            projected = point(active[finger], t, "move")
            previous = sent[finger]
            if max(abs(projected.x-previous.x), abs(projected.y-previous.y)) >= .001:
                result.append(projected)
                sent[finger] = projected
                extra += 1
    if active:
        raise ValueError("unreleased source pointer at end of wide projection")
    return result, dict(camera_transitions=camera, scene_controls=controls,
                        projection_only_moves=extra, aspect="16:9")

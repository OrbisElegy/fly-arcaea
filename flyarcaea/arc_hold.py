"""Causal lateral hold readout operating on already-gated chart-space touches."""
from collections import deque
from dataclasses import dataclass, replace

import numpy as np


def _event_windows(events):
    """Each item uses only the current event and its preceding contact history."""
    histories = {}
    offsets = np.arange(-160, 1, 10)
    for event in events:
        finger = event.contact_id
        point = (event.t_ms, event.x, event.y)
        observation = None
        if event.phase == "down":
            histories[finger] = deque([point])
        elif event.phase == "up":
            histories.pop(finger)
        elif event.surface == "sky":
            history = histories[finger]
            history.append(point)
            while len(history) > 2 and history[1][0] < event.t_ms - 180:
                history.popleft()
            if history[0][0] > event.t_ms - 170:
                yield event, None
                continue
            times, xs, ys = np.asarray(history).T
            x = np.interp(event.t_ms + offsets, times, xs)
            steps = np.diff(x)
            directions = np.sign(steps[np.abs(steps) > .025])
            features = np.array([np.abs(steps).sum() - abs(x[-1] - x[0]), np.ptp(x),
                                 np.count_nonzero(np.diff(directions)), np.abs(steps).max()])
            observation = features, float((x.min() + x.max()) / 2), float(np.ptp(ys))
        yield event, observation


def arc_windows(events):
    """Yield labelled-trace indices and their available movement features."""
    for index, (_, observation) in enumerate(_event_windows(events)):
        if observation is not None:
            yield (index, *observation)


@dataclass
class _Hold:
    entry_x: float
    centre_at_entry: float
    seen_ms: float
    x: float
    y: float


def arc_hold_decisions(events, model):
    """Yield (raw event, emitted event or None, feature available, hold recognised)."""
    mean, scale, weights = (np.asarray(model[k], dtype=float) for k in ("mean", "scale", "weights"))
    threshold = float(model["threshold"])
    if (mean.shape != (4,) or scale.shape != (4,) or weights.shape != (5,) or
            not np.isfinite(np.r_[mean, scale, weights]).all() or (scale <= 0).any() or
            not 0 < threshold < 1):
        raise ValueError("invalid arc hold readout")
    holds, streaks, starts, last_positions = {}, {}, {}, {}
    for event, window in _event_windows(events):
        finger = event.contact_id
        output = event
        has_window = window is not None
        recognised = False
        if event.phase == "down":
            streaks[finger] = 0
            starts[finger] = event.t_ms, event.x
        if has_window:
            features, centre, height_span = window
            logit = weights[0] + ((features - mean) / scale) @ weights[1:]
            probability = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
            streaks[finger] = streaks[finger] + 1 if probability >= threshold else 0
            recognised = streaks[finger] >= 3
            if recognised:
                if finger not in holds:
                    first_ms, first_x = starts[finger]
                    x = first_x if event.t_ms - first_ms <= 300 else event.x
                    holds[finger] = _Hold(x, centre, event.t_ms, x, event.y)
                holds[finger].seen_ms = event.t_ms
            hold = holds.get(finger)
            if hold is not None:
                if event.t_ms - hold.seen_ms > 60:
                    del holds[finger]
                else:
                    drifted_x = hold.entry_x + centre - hold.centre_at_entry
                    if abs(drifted_x - hold.x) > .10:
                        hold.x = drifted_x
                    if height_span > .085 or abs(event.y - hold.y) > .065:
                        hold.y = event.y
                    output = replace(event, x=float(np.clip(hold.x, -.5, 1.5)), y=hold.y)
        position = (output.x, output.y)
        previous = last_positions.get(finger)
        if (event.phase == "move" and finger in holds and previous is not None and
                max(abs(a - b) for a, b in zip(position, previous)) < 1e-8):
            output = None
        last_positions[finger] = position
        if event.phase == "up":
            for table in (starts, streaks, holds, last_positions):
                table.pop(finger, None)
        yield event, output, has_window, recognised

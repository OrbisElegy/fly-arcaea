"""Learn when two spike-gated chart objects can share a physical fingertip."""
from collections import defaultdict
from dataclasses import replace
from itertools import groupby

import numpy as np

from .mixed_observation import FRAME_MS, POSITION_GRID, PREVIEW_MS


BINDING_GRID = 512


def _features(dx, dy, dt):
    # The relation readout sees differences between binned onsets/tails and
    # chart positions. A distant boundary saturates at the preview horizon.
    return [1., min(abs(dx), 8), min(abs(dy), 8), min(abs(dt), 8)]


def _view(other, arc, now, version):
    other_time = other.end_ms if other.kind == "hold" else other.start_ms
    if version >= 2:
        # Relative offsets in the local AFF view can distinguish two nearby
        # heads that occupy the same coarse position bin in the motion model.
        dt = np.clip(other_time - now, -PREVIEW_MS, PREVIEW_MS) - np.clip(
            arc.start_ms - now, -PREVIEW_MS, PREVIEW_MS)
        return _features(round((other.x0 - arc.x0) * BINDING_GRID),
                         round((other.y0 - arc.y0) * BINDING_GRID), dt)
    def time_bin(t):
        return round(np.clip(t - now, -PREVIEW_MS, PREVIEW_MS) / FRAME_MS)
    return _features(round(other.x0 * POSITION_GRID) - round(arc.x0 * POSITION_GRID),
                     round(other.y0 * POSITION_GRID) - round(arc.y0 * POSITION_GRID),
                     time_bin(other_time) - time_bin(arc.start_ms))


def _fit(x, y):
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    weights = np.zeros(x.shape[1])
    ridge = np.diag([.002, .10, .10, .10])
    for _ in range(45):
        p = 1 / (1 + np.exp(-np.clip(x @ weights, -40, 40)))
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + ridge,
                               x.T @ (p - y) + ridge @ weights)
        weights -= step / max(1., np.max(np.abs(x @ step)) / 4)
        if np.linalg.norm(step) < 1e-6:
            break
    return weights.tolist()


def fit_bindings(charts, *, seed=61202, include_floor_taps=False):
    """Fit on train-split chart boundaries plus labelled calibration motifs.

    The motifs cover same-position near misses and each independent axis.
    At 5 ms resolution boundaries in the same observed bin can be ambiguous.
    """
    rng = np.random.default_rng(seed)
    kinds = ("hold", "arctap", "tap") if include_floor_taps else ("hold", "arctap")
    model = dict(version=3 if include_floor_taps else 2, position_grid=BINDING_GRID, frame_ms=FRAME_MS, seed=seed,
                 training_charts=[c.sha256 for c in charts], weights={}, examples={})
    objects = [chart.notes() for chart in charts]
    for kind in kinds:
        x, y = [], []
        for notes in objects:
            others = [n for n in notes if n.kind == kind]
            for arc in notes:
                if arc.kind != "arc":
                    continue
                for other in others:
                    delta = other.end_ms - arc.start_ms
                    if abs(delta) > PREVIEW_MS:
                        continue
                    x.append(_view(other, arc, arc.start_ms - 8, model["version"]))
                    y.append(abs(delta) <= 1 and abs(other.x0-arc.x0) < .001
                             and abs(other.y0-arc.y0) < .001)
        actual = len(y)
        positives = sum(y)
        for _ in range(120):
            x.append(_features(0, 0, rng.integers(0, 2)))
            y.append(True)
            for axis in range(3):
                distance = [0, 0, 0]
                distance[axis] = rng.integers(2 if axis == 2 else 1, 9)
                x.append(_features(*distance))
                y.append(False)
        model["weights"][kind] = _fit(x, y)
        model["examples"][kind] = dict(chart_pairs=actual, chart_positive=positives,
                                       synthetic_positive=120, synthetic_negative=360)
    return model


def _offset_endpoints(notes, gap_ms):
    """Identify a unique same-group/colour/XY successor at the requested signed gap."""
    radius = abs(gap_ms)
    heads, tails = defaultdict(list), defaultdict(list)
    arcs = [n for n in notes if n.kind == "arc" and n.color is not None and n.start_ms < n.end_ms]
    for n in arcs:
        heads[n.timing_group, n.color, n.x0, n.y0, n.start_ms].append(n)
        tails[n.timing_group, n.color, n.x1, n.y1, n.end_ms].append(n)
    predecessors = {}
    for n in arcs:
        key = (n.timing_group, n.color, n.x0, n.y0)
        before = [old for t in range(n.start_ms - radius, n.start_ms + radius + 1)
                  for old in tails.get((*key, t), ()) if old.start_ms < n.start_ms]
        if len(before) != 1 or n.start_ms - before[0].end_ms != gap_ms:
            continue
        old = before[0]
        after = [new for t in range(old.end_ms - radius, old.end_ms + radius + 1)
                 for new in heads.get((*key, t), ()) if new.start_ms > old.start_ms]
        if len(after) == 1:
            predecessors[id(n)] = old
    return predecessors


def _bridged_endpoints(notes, bridges):
    """Match both ends of an explicit instantaneous AFF connector at its timestamp."""
    heads, tails = defaultdict(list), defaultdict(list)
    for note in notes:
        if note.kind == "arc" and note.start_ms < note.end_ms:
            heads[note.timing_group, note.color, note.start_ms, note.x0, note.y0].append(note)
            tails[note.timing_group, note.color, note.end_ms, note.x1, note.y1].append(note)
    starts, ends = defaultdict(list), defaultdict(list)
    for bridge in bridges:
        key = (bridge.timing_group, bridge.color, bridge.start_ms)
        start = (*key, bridge.x0, bridge.y0)
        end = (*key, bridge.x1, bridge.y1)
        starts[start].append(end)
        ends[end].append(start)
    predecessors = {}
    for start, destinations in starts.items():
        if len(destinations) != 1:
            continue
        end = destinations[0]
        if (len(ends[end]) == len(tails[start]) == len(heads[end]) == 1
                and not heads[start] and not tails[end] and start not in ends and end not in starts):
            predecessors[id(heads[end][0])] = tails[start][0]
    return predecessors


def _rounded_x_endpoints(notes):
    """At an isolated joint, two-decimal exports can differ by one x step."""
    heads, tails = defaultdict(list), defaultdict(list)
    for note in notes:
        if note.kind == "arc" and note.start_ms < note.end_ms:
            heads[note.timing_group, note.color, note.start_ms].append(note)
            tails[note.timing_group, note.color, note.end_ms].append(note)
    pairs = {}
    for key in heads.keys() & tails.keys():
        if len(heads[key]) == len(tails[key]) == 1:
            head, tail = heads[key][0], tails[key][0]
            if (head.y0 == tail.y1 and all(x == round(x, 2) for x in (head.x0, tail.x1))
                    and abs(round(100 * head.x0) - round(100 * tail.x1)) == 1):
                pairs[id(head)] = tail
    return pairs


def bind_contacts(notes, events, capture, model, *, continue_arc_ends=False, arc_bridges=(),
                  continue_rounded_x=False, continue_two_ms_gaps=False):
    """Read active logical contacts in order, preserving independent chords.

    Only DOWNs emitted by the neural gate are eligible. A physical contact
    follows the arc once joined. Its UP waits for all its logical members.
    """
    version = model.get("version")
    if ((version, model.get("position_grid")) not in ((1, POSITION_GRID), (2, BINDING_GRID), (3, BINDING_GRID))
            or model.get("frame_ms") != FRAME_MS):
        raise ValueError("incompatible contact-binding model")
    kinds = ("hold", "arctap", "tap") if version == 3 else ("hold", "arctap")
    weights = {k: np.asarray(model["weights"][k], dtype=float) for k in kinds}
    if any(w.shape != (4,) or not np.isfinite(w).all() for w in weights.values()):
        raise ValueError("invalid contact-binding weights")
    notes = sorted(notes, key=lambda n: n.start_ms)
    joints = {}
    if continue_arc_ends:
        joints.update({k: (n, "arc") for k, n in _offset_endpoints(notes, -1).items()})
    if continue_two_ms_gaps:
        joints.update({k: (n, "arc_gap_2ms") for k, n in _offset_endpoints(notes, 2).items()})
    if continue_rounded_x:
        joints.update({k: (n, "arc_rounded_x") for k, n in _rounded_x_endpoints(notes).items()})
    if arc_bridges:
        joints.update({k: (n, "arc_bridge") for k, n in _bridged_endpoints(notes, arc_bridges).items()})
    active, owners, drivers, shared = {}, {}, {}, set()
    output, joins = [], []
    for tick, batch in groupby(events, key=lambda e: e.t_ms):
        frame = int(np.searchsorted(capture["times_ms"], tick - FRAME_MS, side="right") - 1)
        for event in batch:
            slot = event.contact_id
            if event.phase == "down":
                if frame < 0:
                    raise ValueError("neural DOWN preceded the first available observation")
                track = int(capture["tracks"][frame, slot - 1])
                if not track or slot in active:
                    raise ValueError("invalid neural track at DOWN")
                incoming = notes[track - 1]
                predecessor, joint = joints.get(id(incoming), (None, None))
                candidates = []
                for old, (previous, down_at) in active.items():
                    finger = owners[old]
                    continuation = predecessor is previous and abs(incoming.start_ms - tick) <= PREVIEW_MS
                    if finger in shared and not (continuation and sum(owner == finger for owner in owners.values()) == 1):
                        continue
                    if continuation:
                        candidates.append((float("inf"), -old, old, joint, incoming))
                        continue
                    if incoming.kind == "arc" and previous.kind in weights:
                        other, arc = previous, incoming
                    elif incoming.kind in weights and incoming.kind != "hold" and previous.kind == "arc":
                        other, arc = incoming, previous
                    else:
                        continue
                    # Do not join a fresh tap to the middle of a held arc.
                    if other.kind != "hold" and tick - down_at > PREVIEW_MS:
                        continue
                    # Independently observed boundaries must both be in view.
                    if abs(arc.start_ms - tick) > PREVIEW_MS or abs(other.end_ms - tick) > PREVIEW_MS:
                        continue
                    logit = float(np.dot(weights[other.kind], _view(other, arc, tick, version)))
                    if logit > 0:
                        candidates.append((logit, -old, old, other.kind, arc))
                if candidates:
                    _, _, old, kind, arc = max(candidates, key=lambda row: row[:2])
                    finger = owners[old]
                    shared.add(finger)
                    if incoming.kind == "arc":
                        drivers[finger] = (slot, replace(event, contact_id=finger, phase="move"))
                        output.append(drivers[finger][1])
                    joins.append(dict(kind=kind, chart_ms=tick, arc_start_ms=arc.start_ms,
                                      physical_id=finger, incoming_slot=slot, active_slot=old))
                else:
                    finger = slot
                    if finger in drivers:
                        finger = next(i for i in range(1, 11) if i not in drivers)
                    point = replace(event, contact_id=finger)
                    drivers[finger] = (slot, point)
                    output.append(point)
                active[slot], owners[slot] = (incoming, tick), finger
            elif event.phase == "move":
                finger = owners[slot]
                if drivers[finger][0] == slot:
                    point = replace(event, contact_id=finger)
                    output.append(point)
                    drivers[finger] = (slot, point)
            else:
                finger = owners.pop(slot)
                del active[slot]
                if finger not in owners.values():
                    _, point = drivers.pop(finger)
                    output.append(replace(point, t_ms=tick, phase="up"))
                    shared.discard(finger)
                elif drivers[finger][0] == slot:
                    remaining = next(k for k, value in owners.items() if value == finger)
                    drivers[finger] = remaining, drivers[finger][1]
    if owners or drivers:
        raise ValueError("physical contacts remained active at chart end")
    return tuple(output), joins

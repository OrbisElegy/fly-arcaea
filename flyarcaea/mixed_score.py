"""Score full gestures in chart coordinates without controller track IDs."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .controller import _release_time


ONSET_MS = 35
SAMPLE_MS = 5
SKY_DISTANCE = 0.16
FLOOR_DISTANCE = 0.22
CONTACT_COVERAGE = 0.92


@dataclass
class Contact:
    down: object
    samples: list
    up: object = None
    times: object = None
    xy: object = None


def _contacts(events):
    active = {}
    contacts = []
    last_ms = float("-inf")
    for event in events:
        if event.t_ms < last_ms or event.surface not in {"floor", "sky"}:
            raise ValueError("expected ordered chart-space events with a surface")
        if not np.isfinite([event.t_ms, event.x, event.y]).all():
            raise ValueError("nonfinite contact event")
        last_ms = event.t_ms
        pointer = event.contact_id
        if event.phase == "down":
            if pointer in active:
                raise ValueError("down on an active pointer")
            contact = Contact(event, [event])
            active[pointer] = contact
            contacts.append(contact)
        else:
            contact = active.get(pointer)
            if contact is None or contact.down.surface != event.surface:
                raise ValueError("contact phase without its matching down")
            if event.phase == "move":
                contact.samples.append(event)
            elif event.phase == "up":
                contact.up = event
                contact.times = np.array([sample.t_ms for sample in contact.samples])
                contact.xy = np.array([(sample.x, sample.y) for sample in contact.samples])
                del active[pointer]
            else:
                raise ValueError("unknown touch phase")
    if active:
        raise ValueError("unreleased pointer")
    return contacts


def _error(surface, touch_xy, expected_xy):
    x, y = np.subtract(touch_xy, expected_xy)
    return max(abs(x), abs(y)) if surface == "floor" else np.hypot(x, y)


def _limit(surface):
    return FLOOR_DISTANCE if surface == "floor" else SKY_DISTANCE


def _path_cost(note, contact):
    # Some charts start two divergent arcs and an arctap at exactly the same
    # coordinate and tick. Onsets alone cannot identify the intended pairing.
    if note.kind in {"tap", "arctap"}:
        duration = contact.up.t_ms - contact.down.t_ms
        return min(3., max(0., duration - 60.) / 40.)
    length = note.end_ms - note.start_ms
    if length <= 0:
        return 0.
    ticks = note.start_ms + length * np.array([.25, .50, .75, .90])
    positions, active = _sample(contact, ticks)
    errors = [
        min(3., _error(note.surface, point, note.position(tick)) / _limit(note.surface))
        if engaged else 3.
        for point, tick, engaged in zip(positions, ticks, active, strict=True)
    ]
    return float(np.mean(errors))


def _assign_component(targets, candidates):
    """Augment the lowest-cost path in one connected group of feasible pairs."""
    assigned_touch, assigned_target = {}, {}
    while True:
        roots = [target for target in targets if target not in assigned_target]
        distance = dict.fromkeys(roots, 0.)
        parent, endpoint = {}, None
        queue = deque(roots)
        queued = set(roots)
        while queue:
            target = queue.popleft()
            queued.remove(target)
            for touch, cost in candidates[target].items():
                if assigned_target.get(target) == touch:
                    continue
                neighbor = assigned_touch.get(touch)
                cost += distance[target]
                if neighbor is None:
                    choice = cost, target, touch
                    if endpoint is None or choice < endpoint:
                        endpoint = choice
                    continue
                cost -= candidates[neighbor][touch]
                if neighbor not in distance or cost < distance[neighbor] - 1e-10:
                    distance[neighbor] = cost
                    parent[neighbor] = target, touch
                    if neighbor not in queued:
                        queue.append(neighbor)
                        queued.add(neighbor)
        if endpoint is None:
            return assigned_target
        _, target, touch = endpoint
        while True:
            assigned_target[target] = touch
            assigned_touch[touch] = target
            if target not in parent:
                break
            target, touch = parent[target]


def _associate(notes, contacts):
    """Maximize onset matches, then minimize timing and positional error."""
    times = [contact.down.t_ms for contact in contacts]
    candidates = []
    competing = defaultdict(list)
    for target, note in enumerate(notes):
        left = bisect_left(times, note.start_ms - ONSET_MS)
        right = bisect_right(times, note.start_ms + ONSET_MS)
        options = {}
        for i in range(left, right):
            down = contacts[i].down
            if note.surface != down.surface:
                continue
            distance = _error(note.surface, (down.x, down.y), note.position(note.start_ms))
            if distance <= _limit(note.surface):
                options[i] = abs(down.t_ms - note.start_ms) / ONSET_MS + distance / _limit(note.surface)
                competing[i].append(target)
        candidates.append(options)
    result, seen = {}, set()
    for target, choices in enumerate(candidates):
        if not choices or target in seen:
            continue
        component = [target]
        seen.add(target)
        touched = set()
        for member in component:
            for index in candidates[member]:
                if index not in touched:
                    touched.add(index)
                    for neighbor in competing[index]:
                        if neighbor not in seen:
                            component.append(neighbor)
                            seen.add(neighbor)
        if len(component) == 1:
            result[target] = min(choices, key=choices.__getitem__)
        else:
            # Use trajectory and contact duration only when multiple chart
            # objects are competing for the same physical contact.
            for member in component:
                for touch in candidates[member]:
                    candidates[member][touch] += _path_cost(notes[member], contacts[touch])
            result.update(_assign_component(component, candidates))
    return result


def _sample(contact, ticks):
    ticks = np.asarray(ticks)
    indexes = np.searchsorted(contact.times, ticks, side="right") - 1
    available = (indexes >= 0) & (ticks < contact.up.t_ms)
    return contact.xy[np.maximum(indexes, 0)], available


def score_mixed(notes, events):
    """Check timing, independent lifecycles, positional coverage and overlap."""
    notes = tuple(sorted(notes, key=lambda note: note.start_ms))
    contacts = _contacts(events)
    association = _associate(notes, contacts)
    scores = defaultdict(Counter)
    arc_contact = dict(chains=0, matched=0, held_to_tail=0, released_early=0,
                       missing_onset=0, paths_with_interior_gaps=0, longest_interior_gap_ms=0)
    details, onset_errors, pos_errors = [], [], []
    overlap_deltas = defaultdict(list)
    for index, note in enumerate(notes):
        total = scores[note.kind]
        total["targets"] += 1
        timestamp = note.start_ms
        original_end = _release_time(note)
        overlap_deltas[timestamp].append((index, True))
        overlap_deltas[original_end].append((index, False))
        continuous = note.kind in {"arc", "hold"}
        if note.kind == "arc":
            arc_contact["chains"] += 1
        ticks = np.arange(timestamp, note.end_ms, SAMPLE_MS) if continuous else ()
        total["samples"] += len(ticks)
        if index not in association:
            if note.kind == "arc":
                arc_contact["missing_onset"] += 1
            details.append(dict(kind=note.kind, start_ms=timestamp, matched=False))
            continue
        contact = contacts[association[index]]
        onset_errors.append(contact.down.t_ms - timestamp)
        total["onsets"] += 1
        result = dict(kind=note.kind, start_ms=timestamp, matched=True,
                      down_ms=contact.down.t_ms, up_ms=contact.up.t_ms,
                      pointer=contact.down.contact_id, complete=True)
        if len(ticks):
            observed, active = _sample(contact, ticks)
            errors = np.array([_error(note.surface, xy, note.position(tick))
                               for tick, xy in zip(ticks, observed, strict=True)])
            valid = active & (errors <= _limit(note.surface))
            total["samples_hit"] += int(valid.sum())
            pos_errors.extend(errors[active].tolist())
            result["coverage"] = float(valid.mean())
            result["complete"] = bool(result["coverage"] >= CONTACT_COVERAGE)
            if note.kind == "arc":
                # A stationary MOVE-free contact is still held until its UP.
                # A path gap counts only between two supported samples on this
                # same pointer. A premature final release is reported separately.
                arc_contact["matched"] += 1
                early = max(0, note.end_ms - contact.up.t_ms)
                result["early_release_ms"] = early
                arc_contact["released_early" if early else "held_to_tail"] += 1
                supported = np.flatnonzero(valid)
                gap = int(np.max(np.diff(supported) - 1, initial=0)) * SAMPLE_MS
                result["longest_interior_gap_ms"] = gap
                arc_contact["paths_with_interior_gaps"] += int(gap > 0)
                arc_contact["longest_interior_gap_ms"] = max(gap, arc_contact["longest_interior_gap_ms"])
        total["complete"] += int(result["complete"])
        details.append(result)

    # Probe the middle of each stable overlap. Ignore groups shorter than one
    # observation frame because they may fall between two decisions.
    active, overlaps = set(), defaultdict(Counter)
    boundaries = sorted(overlap_deltas)
    for i, begin in enumerate(boundaries[:-1]):
        for index, entered in overlap_deltas[begin]:
            if entered:
                active.add(index)
            else:
                active.discard(index)
        end = boundaries[i + 1]
        if len(active) < 2 or end - begin < SAMPLE_MS:
            continue
        reaches = association.keys() >= active
        group = overlaps[len(active)]
        group["windows"] += 1
        key = "mixed" if len({notes[index].surface for index in active}) > 1 else "same_surface"
        group[key] += 1
        if reaches:
            middle = (begin + end) / 2
            fingers = sorted(active)
            matched = [contacts[association[index]] for index in fingers]
            reaches = len({contact.down.contact_id for contact in matched}) == len(active)
            for index, contact in zip(fingers, matched, strict=True):
                note = notes[index]
                xy, touching = _sample(contact, [middle])
                if not touching[0] or _error(note.surface, xy[0], note.position(middle)) > _limit(note.surface):
                    reaches = False
                    break
        group["complete"] += int(reaches)
        group[f"{key}_complete"] += int(reaches)

    normalized = {}
    for kind in ("tap", "arctap", "hold", "arc"):
        counters = scores[kind]
        normalized[kind] = {field: counters[field] for field in
                            ("targets", "onsets", "complete", "samples", "samples_hit")}
    errors = np.abs(onset_errors)
    return dict(targets=len(notes), presses=len(contacts), matched_onsets=len(association),
                complete=sum(row["complete"] for row in normalized.values()), arc_contact=arc_contact,
                false=len(contacts) - len(association), by_type=normalized,
                onset_median_signed_ms=float(np.median(onset_errors)) if len(errors) else None,
                onset_p95_abs_ms=float(np.percentile(errors, 95)) if len(errors) else None,
                path_p95_error=float(np.percentile(pos_errors, 95)) if pos_errors else None,
                overlaps_by_fingers={str(k): dict(v) for k, v in sorted(overlaps.items())},
                details=details)

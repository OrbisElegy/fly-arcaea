"""Score four-lane ground touches against a chart using their event timestamps."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True, slots=True)
class _Tap:
    time: float
    lane: int
    index: int


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _taps(values):
    taps = []
    for index, (time, lane) in enumerate(values):
        time = _number(time, "timestamp")
        lane = _number(lane, "lane")
        if not lane.is_integer() or not 1 <= lane <= 4:
            raise ValueError("lane must be an integer from 1 through 4")
        taps.append(_Tap(time, int(lane), index))
    return sorted(taps, key=lambda tap: tap.time)


def _match(targets, presses, tolerance):
    """Find the longest increasing chain of feasible pairs, then the cheapest.

    For absolute errors, uncrossing two same-lane matches preserves the window
    and cannot increase their sum. A prefix-maximum tree finds the best earlier
    chain without building a matrix over all target and press combinations.
    """
    times = [tap.time for tap in presses]
    tree = [0] * (len(presses) + 1)
    # Larger ranks prefer more pairs, then less absolute error. Finally prefer
    # an earlier-created chain for deterministic ties in the stable time sort.
    rank = [(0, 0., 0)]
    links = [None]

    def best_prefix(end):
        best = 0
        while end:
            candidate = tree[end]
            if rank[candidate] > rank[best]:
                best = candidate
            end -= end & -end
        return best

    for target in targets:
        start = bisect_left(times, target.time - tolerance)
        stop = bisect_right(times, target.time + tolerance)
        updates = []
        for j in range(start, stop):
            previous = best_prefix(j)
            count, neg_cost, _ = rank[previous]
            index = len(links)
            rank.append((count + 1, neg_cost - abs(times[j] - target.time), -index))
            links.append((previous, target, presses[j]))
            updates.append((j + 1, index))
        # All candidates for one target must see only the preceding targets.
        for slot, index in updates:
            while slot < len(tree):
                if rank[index] > rank[tree[slot]]:
                    tree[slot] = index
                slot += slot & -slot

    pairs = []
    index = best_prefix(len(presses))
    while index:
        index, target, press = links[index]
        pairs.append((target, press))
    pairs.reverse()
    return pairs


def _details(target, press):
    return dict(target_index=target.index, press_index=press.index, target_lane=target.lane,
                press_lane=press.lane, target_ms=target.time, press_ms=press.time,
                signed_error_ms=press.time - target.time)


def score_taps(targets, presses, *, duration_ms, tolerance_ms=40):
    """Score (time in ms, lane 1..4) pairs in an inclusive timing window.

    Each target and press is used at most once. A chord contains targets on at
    least two distinct lanes at one exact chart timestamp. A complete chord
    requires every target at that timestamp to match. Positive error means late.
    Duration normalizes false presses per minute. Callers supply their assessed
    event lists, including any early or late presses that should count as false.
    """
    duration = _number(duration_ms, "duration_ms")
    tolerance = _number(tolerance_ms, "tolerance_ms")
    if duration <= 0 or tolerance < 0:
        raise ValueError("duration_ms must be positive and tolerance_ms must be nonnegative")
    targets = _taps(targets)
    presses = _taps(presses)
    pairs = []
    for lane in range(1, 5):
        pairs.extend(_match([t for t in targets if t.lane == lane],
                            [p for p in presses if p.lane == lane], tolerance))
    pairs.sort(key=lambda pair: (pair[0].time, pair[0].index))
    hit_targets = {t.index for t, _ in pairs}
    used_presses = {p.index for _, p in pairs}
    misses = [t for t in targets if t.index not in hit_targets]
    false_presses = [p for p in presses if p.index not in used_presses]
    # An unmatched target/press pair inside the window must be on different
    # lanes: a same-lane pair would increase the optimum cardinality above.
    wrong = _match(misses, false_presses, tolerance)
    groups = defaultdict(list)
    for target in targets:
        groups[target.time].append(target)
    chords = []
    for tick, members in groups.items():
        if len({t.lane for t in members}) >= 2:
            chords.append(dict(target_ms=tick, target_indices=[t.index for t in members],
                               lanes=[t.lane for t in members],
                               matched_lanes=[t.lane for t in members if t.index in hit_targets],
                               missed_lanes=[t.lane for t in members if t.index not in hit_targets],
                               complete=all(t.index in hit_targets for t in members)))
    matches = [_details(t, p) for t, p in pairs]
    return dict(targets=len(targets), presses=len(presses), matched=len(matches),
                missed=len(misses), false=len(false_presses), chords=len(chords),
                chords_matched=sum(c["complete"] for c in chords),
                signed_errors_ms=[m["signed_error_ms"] for m in matches],
                false_per_minute=len(false_presses) * 60000 / duration,
                wrong_lane=len(wrong), wrong_lane_pairs=[_details(t, p) for t, p in wrong],
                matches=matches, misses=[dict(target_index=t.index, target_ms=t.time,
                                              target_lane=t.lane) for t in misses],
                false_presses=[dict(press_index=p.index, press_ms=p.time,
                                    press_lane=p.lane) for p in false_presses],
                chord_details=chords, duration_ms=duration, tolerance_ms=tolerance)

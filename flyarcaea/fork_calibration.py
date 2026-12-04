"""Calibrate opposed, level sky forks in an existing screen-space contact trace."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .android_touch import _number as _finite_number
from .android_touch import _validate_events
from .controller import TouchEvent


def _number(value, field, low, high=None):
    value = _finite_number(value, field)
    if value < low or (high is not None and value > high):
        raise ValueError(f"invalid {field}: {value!r}")
    return value


@dataclass(frozen=True)
class ForkCalibration:
    version: int
    chart_sha256: str
    expected_pairs: int
    start_x: float
    source_y: float
    source_end_x: tuple[float, float]
    target_end_x: tuple[float, float]
    target_y: float
    start_x_tolerance: float
    position_tolerance: float
    min_duration_ms: float
    max_start_gap_ms: float

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported fork calibration version")
        if not isinstance(self.chart_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.chart_sha256):
            raise ValueError("chart_sha256 must be a lowercase SHA-256 digest")
        if type(self.expected_pairs) is not int or self.expected_pairs < 1:
            raise ValueError("expected_pairs must be a positive integer")
        for key in ("start_x", "source_y", "target_y", "start_x_tolerance", "position_tolerance"):
            _number(getattr(self, key), key, 0, 1)
        for name in ("source_end_x", "target_end_x"):
            ends = getattr(self, name)
            if not isinstance(ends, (tuple, list)) or len(ends) != 2:
                raise ValueError(f"{name} requires left and right coordinates")
            left, right = (_number(v, name, 0, 1) for v in ends)
            if left >= right:
                raise ValueError(f"{name} must be strictly ordered")
            object.__setattr__(self, name, (left, right))
        left, right = self.source_end_x
        if abs((left + right) / 2 - self.start_x) > 1e-8:
            raise ValueError("source endpoints must be symmetric about start_x")
        if self.position_tolerance + self.start_x_tolerance >= (right - left) / 2:
            raise ValueError("start and endpoint tolerance regions must be disjoint")
        _number(self.min_duration_ms, "min_duration_ms", 0)
        if _number(self.max_start_gap_ms, "max_start_gap_ms", 0) == 0:
            raise ValueError("max_start_gap_ms must be positive")


def _contacts(events):
    active = {}
    for index, event in enumerate(events):
        finger = event["contact_id"]
        if event["phase"] == "down":
            active[finger] = []
        active[finger].append(index)
        if event["phase"] == "up":
            yield active.pop(finger)


def _pairs(events, profile):
    candidates = []
    for path in _contacts(events):
        head, tail = events[path[0]], events[path[-1]]
        if (head["surface"] != "sky" or abs(head["x"] - profile.start_x) > profile.start_x_tolerance
                or tail["t_ms"] - head["t_ms"] <= profile.min_duration_ms):
            continue
        if any(events[i]["surface"] != "sky" or abs(events[i]["y"] - profile.source_y) > profile.position_tolerance
               for i in path):
            continue
        for side, endpoint in enumerate(profile.source_end_x):
            if abs(tail["x"] - endpoint) <= profile.position_tolerance:
                candidates.append((head["t_ms"], side, path))
    candidates.sort(key=lambda candidate: candidate[2][0])
    partners = defaultdict(list)
    for i, (start, side, path) in enumerate(candidates):
        for j in range(i + 1, len(candidates)):
            other_start, other_side, other_path = candidates[j]
            if other_start - start >= profile.max_start_gap_ms:
                break
            if (side != other_side and other_start < events[path[-1]]["t_ms"]
                    and events[path[0]]["contact_id"] != events[other_path[0]]["contact_id"]):
                partners[i].append(j)
                partners[j].append(i)
    if any(len(matches) > 1 for matches in partners.values()):
        raise ValueError("ambiguous opposed fork: one contact has multiple partners")
    pairs = [(candidates[i][2], candidates[j][2]) for i, matches in sorted(partners.items())
             for j in matches if i < j]
    if len(pairs) != profile.expected_pairs:
        raise ValueError(f"expected {profile.expected_pairs} fork pairs, matched {len(pairs)}")
    return pairs


def _selection(requested, allowed, name):
    if requested is None:
        return set(allowed)
    values = list(requested)
    if (not values or any(type(v) is not int for v in values)
            or len(set(values)) != len(values) or not set(values) <= allowed):
        raise ValueError(f"{name} requires unique one-based pair numbers from {sorted(allowed)}")
    return set(values)


def calibrate_forks(trace, profile, *, advance_ms=0, pairs=None, advance_pairs=None):
    """Return a new trace. Select pairs by one-based chronological order of the first DOWN."""
    _number(advance_ms, "advance_ms", 0)
    if (not isinstance(trace, dict) or type(trace.get("version")) is not int or trace["version"] != 1
            or not isinstance(trace.get("screen_map"), dict) or not isinstance(trace.get("report"), dict)
            or not isinstance(trace.get("events"), list)):
        raise ValueError("expected a version 1 screen trace with screen_map, report and events")
    if trace["report"].get("chart_sha256") != profile.chart_sha256:
        raise ValueError("trace and calibration chart SHA-256 differ")
    if "fork_calibration" in trace["report"]:
        raise ValueError("trace already has a fork_calibration report; supply the original trace")
    events = [dict(e) for e in trace["events"]]
    fields = {"t_ms", "contact_id", "phase", "x", "y", "surface"}
    for e in events:
        if not fields <= e.keys() or e["surface"] not in ("floor", "sky"):
            raise ValueError("each screen event requires time, contact, phase, coordinates and surface")

    def validate():
        _validate_events(TouchEvent(**{k: e[k] for k in fields}) for e in events)

    validate()
    matched = _pairs(events, profile)
    selected = _selection(pairs, set(range(1, len(matched) + 1)), "pairs")
    advanced = _selection(advance_pairs, selected, "advance_pairs")
    source_left, source_right = profile.source_end_x
    left, right = profile.target_end_x
    scale = (right - left) / (source_right - source_left)
    target_center = (left + right) / 2
    audit = []
    for number, paths in enumerate(matched, 1):
        info = dict(pair=number, down_ms=[events[p[0]]["t_ms"] for p in paths],
                    contacts=[events[p[0]]["contact_id"] for p in paths],
                    calibrated=number in selected, advance_ms=advance_ms if number in advanced else 0)
        audit.append(info)
        if number in selected:
            for path in paths:
                for i in path:
                    e = events[i]
                    e["x"] = target_center + (e["x"] - profile.start_x) * scale
                    e["y"] = profile.target_y
                    if number in advanced and advance_ms and e["phase"] != "up":
                        e["t_ms"] -= advance_ms
    # Do not let an advanced event move across an earlier lifetime on the same finger.
    previous = {}
    for e in events:
        if e["t_ms"] < previous.get(e["contact_id"], 0):
            raise ValueError("motion advance crosses time zero or another event on the same contact")
        previous[e["contact_id"]] = e["t_ms"]
    events.sort(key=lambda e: e["t_ms"])
    validate()
    report = dict(trace["report"], fork_calibration=dict(chart_sha256=profile.chart_sha256, pairs=audit))
    return dict(trace, events=events, report=report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="input screen-trace.json")
    parser.add_argument("profile", type=Path, help="fork calibration JSON")
    parser.add_argument("--out", type=Path, required=True, help="destination screen-trace.json")
    parser.add_argument("--chart", type=Path, help="also verify this local AFF file against the profile")
    parser.add_argument("--pairs", type=int, nargs="+", help="one-based pairs to calibrate (default: all)")
    parser.add_argument("--advance-ms", type=float, default=0, help="advance DOWN/MOVE only (default: 0)")
    parser.add_argument("--advance-pairs", type=int, nargs="+", help="pairs to advance (default: all calibrated pairs)")
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in {p.resolve() for p in (args.trace, args.profile, args.chart) if p is not None}:
            raise ValueError("output must differ from input files")
        profile = ForkCalibration(**json.loads(args.profile.read_text(encoding="utf-8")))
        if args.chart and hashlib.sha256(args.chart.read_bytes()).hexdigest() != profile.chart_sha256:
            raise ValueError("local AFF and calibration chart SHA-256 differ")
        trace = json.loads(args.trace.read_text(encoding="utf-8"))
        output = calibrate_forks(trace, profile, advance_ms=args.advance_ms,
                                 pairs=args.pairs, advance_pairs=args.advance_pairs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
            tmp = Path(directory) / "trace.json"
            with tmp.open("w", encoding="utf-8") as stream:
                json.dump(output, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            tmp.replace(args.out)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

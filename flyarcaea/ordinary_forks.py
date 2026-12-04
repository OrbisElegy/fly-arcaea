"""Reproject existing neural contacts on ordinary-camera, high-to-low 16:9 forks."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .android_touch import _number, _validate_events
from .arc_projection import project_arc_16x9
from .chart import parse_aff
from .controller import ScreenMap, TouchEvent
from .fork_calibration import _contacts


def _ordinary_interval(camera, start, end):
    state = 0
    for when, duration, target in camera:
        if when > end:
            break
        if when + duration <= start:
            state = target
        elif target != 0 or state != 0:
            return False
    return state == 0


def _shapes(chart):
    controls = []
    notes = parse_aff(chart, fixed_projection=True, widen_controls=controls)
    camera = sorted((t, duration, target) for t, name, duration, target in controls if name == "enwidencamera")
    if any(b[0] < a[0] + a[1] for a, b in zip(camera, camera[1:])):
        raise ValueError("overlapping camera transitions")
    heads = defaultdict(list)
    stationary = defaultdict(list)
    for note in notes:
        if note.kind != "arc":
            continue
        heads[note.timing_group, note.start_ms, note.end_ms, note.x0, note.y0].append(note)
        if (note.x0, note.y0) == (note.x1, note.y1):
            stationary[note.timing_group, note.color, note.start_ms, note.x0, note.y0].append(note.end_ms)
    forks = []
    for (group, start, end, x, y), branches in heads.items():
        if (x, y) != (0.5, 1) or not 80 <= end - start <= 90 or len(branches) != 2:
            continue
        left, right = sorted(branches, key=lambda n: n.x1)
        if ({left.color, right.color} != {0, 1} or (left.easing, right.easing) != ("s", "s")
                or (left.x1, left.y1, right.x1, right.y1) != (-0.25, 0, 1.25, 0)):
            continue
        ends = [stationary.get((group, n.color, end, n.x1, n.y1), []) for n in (left, right)]
        if any(len(tail) > 1 for tail in ends):
            raise ValueError(f"ambiguous stationary continuation at chart time {end}")
        if all(ends) and _ordinary_interval(camera, start, max(ends[0][0], ends[1][0])):
            forks.append((start, ends[0][0], ends[1][0]))
    return sorted(forks), camera


def _validate(rows, *, world):
    contacts = []
    for row in rows:
        if row.get("surface") not in ("floor", "sky"):
            raise ValueError("a floor or sky surface is required for every event")
        x, y = _number(row["x"], "x"), _number(row["y"], "y")
        # Lifecycle validation is shared with injection. AFF/world positions may lie outside [0, 1].
        contacts.append(TouchEvent(row["t_ms"], row["contact_id"], row["phase"],
                                   0.5 if world else x, 0.5 if world else y, row["surface"]))
    _validate_events(contacts)


def _key(row):
    return row["t_ms"], row["contact_id"], row["phase"]


def project_forks(screen, motor, chart_bytes, *, expected_pairs):
    """Return a new screen trace. Both input traces retain their original content and ordering."""
    digest = sha256(chart_bytes).hexdigest()
    if type(expected_pairs) is not int or expected_pairs < 1:
        raise ValueError("expected_pairs must be a positive integer")
    report = screen["report"]
    if (type(screen.get("version")) is not int or screen["version"] != 1 or report.get("event_clock") != "chart_ms"
            or motor.get("format") != "flywire-chart-space"):
        raise ValueError("expected chart-clock screen trace v1 and flywire-chart-space neural readout")
    if report.get("chart_sha256") != digest or motor.get("chart_sha256") != digest:
        raise ValueError("AFF SHA-256 must match both traces")
    if "ordinary_forks" in report:
        raise ValueError("this screen trace already carries an ordinary-fork projection")
    shapes, camera = _shapes(chart_bytes.decode("utf-8-sig"))
    if len(shapes) != expected_pairs:
        raise ValueError(f"expected {expected_pairs} ordinary forks, found {len(shapes)}")
    original = screen["events"]
    neural = motor["events"]
    _validate(original, world=False)
    _validate(neural, world=True)
    world = {_key(row): row for row in neural}
    if len(world) != len(neural):
        raise ValueError("ambiguous event key in the neural trace")
    neural_paths = {_key(neural[path[0]]): [_key(neural[i]) for i in path] for path in _contacts(neural)}
    mapping = ScreenMap(**screen["screen_map"])
    paths = list(_contacts(original))
    rows = list(original)
    used = set()
    pairs = []
    for start, left_end, right_end in shapes:
        fingers = []
        for end, endpoint_x in ((left_end, -0.25), (right_end, 1.25)):
            matches = []
            for path in paths:
                first, last = original[path[0]], original[path[-1]]
                if (first["surface"] != "sky" or abs(first["t_ms"] - start) >= 12
                        or abs(last["t_ms"] - end) >= 40):
                    continue
                head, tail = world.get(_key(first)), world.get(_key(last))
                if head and tail and (head["x"], head["y"], tail["x"], tail["y"]) == (0.5, 1, endpoint_x, 0):
                    matches.append(path)
            if len(matches) != 1:
                raise ValueError(f"expected one neural contact at {start} towards {endpoint_x}, found {len(matches)}")
            path = matches[0]
            if used.intersection(path) or not _ordinary_interval(camera, original[path[0]]["t_ms"], original[path[-1]]["t_ms"]):
                raise ValueError(f"overlapping selection or camera transition at {start}")
            if [_key(original[i]) for i in path] != neural_paths.get(_key(original[path[0]])):
                raise ValueError(f"screen and neural contact lifecycles differ at {start}")
            for i in path:
                e = original[i]
                point = world.get(_key(e))
                if point is None or point["surface"] != "sky" or e["surface"] != "sky":
                    raise ValueError(f"missing matching sky readout for event {_key(e)}")
                prior = mapping.project("sky", point["x"], point["y"])
                if max(abs(prior[0] - e["x"]), abs(prior[1] - e["y"])) > 1e-6:
                    raise ValueError(f"selected screen coordinates differ from the ordinary baseline at {_key(e)}")
                x, y = project_arc_16x9(point["x"], point["y"])
                rows[i] = dict(e, x=x, y=y)
            used.update(path)
            fingers.append(original[path[0]]["contact_id"])
        pairs.append(dict(start_ms=start, left_id=fingers[0], right_id=fingers[1]))
    _validate(rows, world=False)
    audit = dict(pairs=pairs, selected_events=len(used), changed_events=sum(original[i] != rows[i] for i in used))
    return dict(screen, report=dict(report, ordinary_forks=audit), events=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path, help="frozen normalized screen trace")
    parser.add_argument("motor", type=Path, help="matching frozen neural touch trace in chart space")
    parser.add_argument("chart", type=Path, help="operator-supplied AFF")
    parser.add_argument("--expect-pairs", type=int, required=True)
    parser.add_argument("--motor-sha256", help="also require this SHA-256 for the source neural file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in {p.resolve() for p in (args.screen, args.motor, args.chart)}:
            raise ValueError("output must differ from the three input files")
        motor = args.motor.read_bytes()
        digest = sha256(motor).hexdigest()
        if args.motor_sha256 is not None and args.motor_sha256 != digest:
            raise ValueError("neural trace SHA-256 mismatch")
        output = project_forks(json.loads(args.screen.read_bytes()), json.loads(motor), args.chart.read_bytes(),
                               expected_pairs=args.expect_pairs)
        output["report"]["ordinary_forks"]["motor_sha256"] = digest
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as temp:
            tmp = Path(temp) / "screen.json"
            tmp.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(args.out)
    except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

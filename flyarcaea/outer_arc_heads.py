"""Apply measured horizontal offsets only to the DOWN of configured descending outer arcs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .android_touch import _number
from .chart import parse_aff
from .fork_calibration import _contacts
from .ordinary_forks import _key, _validate


def _same(a, b, tolerance=1e-8):
    return abs(a - b) <= tolerance


def calibrate_heads(screen, motor_bytes, chart_bytes, profile, *, side="both"):
    """Return a separate screen trace, with per-target details in report.outer_arc_heads."""
    if side not in ("both", "left", "right") or type(profile.get("version")) is not int or profile["version"] != 1:
        raise ValueError("unrecognized side or profile version")
    report = screen["report"]
    if type(screen.get("version")) is not int or screen["version"] != 1 or report.get("event_clock") != "chart_ms":
        raise ValueError("expected chart-clock screen trace v1")
    if "outer_arc_heads" in report:
        raise ValueError("outer arc head calibration already applied")
    motor = json.loads(motor_bytes)
    chart_hash, motor_hash = sha256(chart_bytes).hexdigest(), sha256(motor_bytes).hexdigest()
    if (profile.get("chart_sha256") != chart_hash or report.get("chart_sha256") != chart_hash
            or motor.get("chart_sha256") != chart_hash or motor.get("format") != "flywire-chart-space"):
        raise ValueError("chart and both trace hashes or formats disagree")
    local_lf_match = b"\r" not in motor_bytes and profile.get("motor_lf_sha256") == motor_hash
    if profile.get("motor_sha256") != motor_hash and not local_lf_match:
        raise ValueError("frozen neural input hash differs from profile")
    if not isinstance(profile.get("targets"), list) or not profile["targets"]:
        raise ValueError("profile needs at least one arc")
    notes = parse_aff(chart_bytes.decode("utf-8-sig"), fixed_projection=True, widen_controls=[])
    neural, original = motor["events"], screen["events"]
    _validate(neural, world=True)
    _validate(original, world=False)
    neural_paths = {_key(neural[p[0]]): [neural[i] for i in p] for p in _contacts(neural)}
    paths = list(_contacts(original))
    rows = list(original)
    used = set()
    applied = []
    for target in profile["targets"]:
        at, down, tap = (target[k] for k in ("arc_start_ms", "down_ms", "arctap_ms"))
        if any(type(t) is not int or t < 0 for t in (at, down, tap)):
            raise ValueError("target times must be nonnegative integer milliseconds")
        outer, inner = (_number(target[k], k) for k in ("arc_x", "arctap_x"))
        if not (outer < 0 <= inner < .5 or .5 < inner <= 1 < outer):
            raise ValueError("expected an outer arc and an inboard arctap on the same side")
        orientation = "left" if outer < 0 else "right"
        arcs = [n for n in notes if n.kind == "arc" and n.start_ms == at and n.x0 == n.x1 == outer
                and n.easing == "sisi" and n.y0 > 0 and n.y1 == 0 and n.start_ms < tap < n.end_ms]
        if len(arcs) != 1:
            raise ValueError(f"expected one descending outer arc at {at}")
        arc, = arcs
        taps = [n for n in notes if n.kind == "arctap" and n.timing_group == arc.timing_group
                and n.start_ms == tap and n.x0 == inner and n.y0 == arc.y0]
        if len(taps) != 1:
            raise ValueError(f"ambiguous or missing paired arctap at {tap}")
        choices = []
        for path in paths:
            first = original[path[0]]
            if first["surface"] != "sky" or first["t_ms"] != down:
                continue
            source = neural_paths.get(_key(first), [])
            if len(source) < 3 or not any(r["phase"] == "move" for r in source):
                continue
            if (abs(down - at) >= 12 or abs(source[-1]["t_ms"] - arc.end_ms) >= 40
                    or not _same(source[0]["y"], arc.y0, 0.02) or not _same(source[-1]["y"], 0)
                    or any(r["surface"] != "sky" or not _same(r["x"], outer, 0.02) for r in source)):
                continue
            if [_key(r) for r in source] != [_key(original[i]) for i in path]:
                raise ValueError(f"screen and neural contact lifecycles differ at {down}")
            if any(original[i]["surface"] != "sky" for i in path):
                raise ValueError(f"screen contact changes surface at {down}")
            choices.append(path[0])
        if len(choices) != 1 or choices[0] in used:
            raise ValueError(f"expected a unique, unused outer-arc DOWN at {down}")
        index, = choices
        used.add(index)
        first = original[index]
        old_x, old_y = target["source_screen_xy"]
        new_x = _number(target["target_screen_x"], "target_screen_x")
        if not (_same(first["x"], _number(old_x, "source x")) and _same(first["y"], _number(old_y, "source y"))
                and 0 <= new_x <= 1 and (new_x < .5 if outer < 0 else new_x > .5)):
            raise ValueError(f"invalid screen calibration or unexpected source position at {down}")
        if side in ("both", orientation):
            rows[index] = dict(first, x=new_x)
            applied.append(dict(arc_start_ms=at, arctap_ms=tap, down_ms=down, side=orientation,
                                contact_id=first["contact_id"], index=index, old_x=first["x"], new_x=new_x))
    if not applied:
        raise ValueError(f"no calibrated targets on the requested side {side}")
    _validate(rows, world=False)
    audit = dict(motor_sha256=motor_hash, side=side, targets=applied)
    return dict(screen, events=rows, report=dict(report, outer_arc_heads=audit))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("screen", "motor", "chart", "profile"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() in {p.resolve() for p in (args.screen, args.motor, args.chart, args.profile)}:
            raise ValueError("output must differ from all input files")
        output = calibrate_heads(json.loads(args.screen.read_bytes()), args.motor.read_bytes(), args.chart.read_bytes(),
                                 json.loads(args.profile.read_bytes()), side=args.side)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as temp:
            path = Path(temp) / "screen.json"
            path.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            path.replace(args.out)
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

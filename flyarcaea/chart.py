"""Read playable AFF events in chart time and playfield coordinates."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math
from operator import attrgetter
from pathlib import Path
import re
from typing import Literal


Surface = Literal["floor", "sky"]


# Fractions along each axis, following the ArcCreate AFF curve definitions.
_CURVES = {
    "s": ("s", "s"),
    "b": ("b", "b"),
    "si": ("si", "s"),
    "so": ("so", "s"),
    "sisi": ("si", "si"),
    "siso": ("si", "so"),
    "sosi": ("so", "si"),
    "soso": ("so", "so"),
}
_FRACTION = {
    "s": lambda t: t,
    "b": lambda t: t * t * (3 - 2 * t),
    "si": lambda t: math.sin(math.pi / 2 * t),
    "so": lambda t: 1 - math.cos(math.pi / 2 * t),
}
_QUOTED = r'"(?:[^"\\]|\\.)*"'
_EVENT = re.compile(rf"\s*(\w*)\s*\(((?:[^()\"]|{_QUOTED})*)\)\s*")
_ARCTAPS = re.compile(r"\[([^\[\]]*)\]\s*")
_ARCTAP = re.compile(r"\s*arctap\(\s*([+-]?[0-9]+)\s*(?:,\s*([^,)]+)\s*)?\)\s*")
_GROUP_END = re.compile(r"\s*}\s*;")
_HEADER_END = re.compile(r"(?m)^[ \t]*-[ \t]*\r?$")
_NO_INPUT = re.compile(r"(?:^|[,_])\s*noinput\s*(?:[,_]|$)", re.IGNORECASE)
_NONSPACE = re.compile(r"\S")
_METADATA_EVENTS = {"timing", "camera", "scenecontrol"}
_FIXED_PLANE_SCENES = {"redline", "arcahvdistort", "arcahvdebris", "trackhide", "trackshow"}
_VISUAL_GROUP_FLAGS = {"name", "noinput", "noclip", "noheightindicator", "nohead", "noarccap",
                       "noshadow", "noconnection", "fadingholds", "ignoremirror", "light", "conflict",
                       "arcresolution", "judgesizex", "judgesizey"}


@dataclass(frozen=True, slots=True)
class Note:
    """A playable event. Sky uses AFF x/y. Floor has y=0 and its own projection."""

    kind: str
    start_ms: int
    end_ms: int
    x0: float
    y0: float
    x1: float
    y1: float
    easing: str = "s"
    color: int | None = None
    timing_group: int = 0

    @property
    def surface(self) -> Surface:
        return "floor" if self.kind in ("tap", "hold") else "sky"

    def position(self, t_ms: float) -> tuple[float, float]:
        if t_ms <= self.start_ms:
            return self.x0, self.y0
        if t_ms >= self.end_ms:
            return self.x1, self.y1
        t = (t_ms - self.start_ms) / (self.end_ms - self.start_ms)
        x_curve, y_curve = _CURVES[self.easing]
        x = self.x0 + (self.x1 - self.x0) * _FRACTION[x_curve](t)
        y = self.y0 + (self.y1 - self.y0) * _FRACTION[y_curve](t)
        return x, y


@dataclass(frozen=True, slots=True)
class ArcChain(Note):
    """One held contact across contiguous AFF segments, each retaining its own curve."""

    segments: tuple[Note, ...] = ()

    def position(self, t_ms: float) -> tuple[float, float]:
        index = bisect_left(self.segments, t_ms, key=attrgetter("end_ms"))
        return self.segments[min(index, len(self.segments)-1)].position(t_ms)


def join_arc_chains(notes: tuple[Note, ...]) -> tuple[Note, ...]:
    """Join only unambiguous same-group/color endpoints at exactly 0 or +1 ms."""
    notes = tuple(seg for n in notes for seg in (n.segments if isinstance(n, ArcChain) else (n,)))
    heads = defaultdict(list)
    for i, note in enumerate(notes):
        if note.kind == "arc" and note.color is not None and note.end_ms > note.start_ms:
            heads[note.start_ms, note.timing_group, note.color, note.x0, note.y0].append(i)
    candidates = {}
    incoming = defaultdict(int)
    for i, note in enumerate(notes):
        if note.kind != "arc" or note.color is None or note.end_ms <= note.start_ms:
            continue
        key = (note.timing_group, note.color, note.x1, note.y1)
        following = [j for t in (note.end_ms, note.end_ms + 1) for j in heads.get((t, *key), ())]
        for j in following:
            incoming[j] += 1
        if len(following) == 1:
            candidates[i] = following[0]
    links = {i: j for i, j in candidates.items() if incoming[j] == 1}
    linked_heads = set(links.values())
    gestures = []
    for i, note in enumerate(notes):
        if i in linked_heads:
            continue
        if i not in links:
            gestures.append(note)
            continue
        chain = [note]
        while i in links:
            i = links[i]
            chain.append(notes[i])
        last = chain[-1]
        gestures.append(ArcChain("arc", note.start_ms, last.end_ms, note.x0, note.y0,
                                 last.x1, last.y1, "piecewise", note.color, note.timing_group, tuple(chain)))
    return tuple(sorted(gestures, key=lambda n: n.start_ms))


def parse_audio_offset(text: str) -> int:
    """Read the AFF header in ms. Audio time = raw chart time + this signed offset."""
    text = text.lstrip("\ufeff")
    separator = _HEADER_END.search(text)
    header = text[:separator.start()] if separator else ""
    offsets = []
    for i, line in enumerate(header.splitlines(), 1):
        key, _, value = line.partition(":")
        if key.strip().casefold() == "audiooffset":
            if offsets or not re.fullmatch(r"[+-]?[0-9]+", value.strip()):
                raise ValueError(f"AFF line {i}: expected one signed integer AudioOffset in ms")
            offsets.append(int(value))
    return offsets[0] if offsets else 0


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("coordinates and sizes must be finite")
    return number


def _read_notes(kind: str, args: str, arc_taps: str | None, group: int, arc_bridges=None) -> list[Note]:
    fields = [field.strip() for field in args.split(",")]
    if kind in {"", "hold"}:
        start, *until, lane_text = fields
        if len(until) != (1 if kind == "hold" else 0):
            raise ValueError("expected (time,lane) or hold(start,end,lane)")
        start_ms = int(start)
        end_ms = int(until[0]) if until else start_ms
        lane = int(lane_text)
        if not 0 <= lane <= 5 or end_ms < start_ms:
            raise ValueError("expected lane 0–5 and a nonnegative note duration")
        # The four regular lane centers in AFF coordinates are -.25, .25, .75, 1.25.
        x = 0.5 * lane - 0.75
        return [Note(kind or "tap", start_ms, end_ms, x, 0.0, x, 0.0, timing_group=group)]

    if kind in _METADATA_EVENTS:
        return []
    if kind != "arc":
        raise ValueError(f"unsupported AFF event {kind!r}")
    if len(fields) not in {10, 11}:
        raise ValueError("expected an arc with 10 fields, or 11 with ArcCreate resolution")
    start, end, x0, x1, easing, y0, y1, color, _, trace, *resolution = fields
    start_ms, end_ms, color = int(start), int(end), int(color)
    if end_ms < start_ms or color < 0 or easing not in _CURVES or trace not in {"true", "false"}:
        raise ValueError("invalid arc duration, color, easing or trace flag")
    if resolution:
        _finite(resolution[0])
    arc = Note("arc", start_ms, end_ms, *map(_finite, (x0, y0, x1, y1)), easing, color, group)
    notes = [arc] if trace == "false" and end_ms > start_ms else []
    if (arc_bridges is not None and trace == "false" and start_ms == end_ms
            and (arc.x0, arc.y0) != (arc.x1, arc.y1)):
        arc_bridges.append(arc)
    if arc_taps is not None and arc_taps.strip():
        for part in re.split(r"(?<=\))\s*,\s*", arc_taps):
            match = _ARCTAP.fullmatch(part)
            if not match:
                raise ValueError("expected arctap(time) or arctap(time,width)")
            time = int(match[1])
            if not start_ms <= time <= end_ms:
                raise ValueError("arctap falls outside its arc")
            if match[2] is not None and _finite(match[2]) <= 0:
                raise ValueError("arctap width must be positive")
            x, y = arc.position(time)
            notes.append(Note("arctap", time, time, x, y, x, y, timing_group=group))
    return notes


def parse_aff(text: str, *, fixed_projection: bool = False, widen_controls=None,
              arc_bridges: list[Note] | None = None) -> tuple[Note, ...]:
    """Extract touch targets in raw chart time, ordered by their start times.

    Timing, camera, scene changes and the audio offset do not enter this static
    playfield representation. With fixed_projection, reject effects whose touch
    plane or judgement the five fixed screen anchors cannot verify. Optionally
    collect zero-duration coloured connectors separately from playable notes.
    """
    source = re.sub(r"(?m)^[ \t]*//[^\n]*", "", text.lstrip("\ufeff"))
    header = _HEADER_END.search(source)
    cursor = header.end() if header else 0
    prev_start = cursor
    line = source.count("\n", 0, cursor) + 1
    groups = [(0, False)]
    next_group = 1
    notes: list[Note] = []
    while (pending := _NONSPACE.search(source, cursor)) is not None:
        cursor = pending.start()
        line += source.count("\n", prev_start, cursor)
        prev_start = cursor
        try:
            match = _GROUP_END.match(source, cursor)
            if match:
                if len(groups) == 1:
                    raise ValueError("unexpected end of timing group")
                groups.pop()
                cursor = match.end()
                continue
            match = _EVENT.match(source, cursor)
            if not match:
                raise ValueError("expected an AFF event")
            kind, args = match.groups()
            cursor = match.end()
            if kind == "timinggroup":
                if source[cursor:cursor + 1] != "{":
                    raise ValueError("expected '{' after timinggroup")
                options = re.sub(_QUOTED, '""', args)
                ignored = groups[-1][1] or bool(_NO_INPUT.search(options))
                if fixed_projection and not ignored:
                    for flag in re.split("[,_]", options):
                        key = flag.strip().partition("=")[0].strip().lower()
                        if (key and key not in _VISUAL_GROUP_FLAGS
                                and not re.fullmatch(r"angle[xy](?:[+-]?[0-9]+)?", key)):
                            raise ValueError(f"unsupported timinggroup option for fixed projection: {flag.strip()}")
                groups.append((next_group, ignored))
                next_group += 1
                cursor += 1
                continue
            arc_taps = _ARCTAPS.match(source, cursor) if kind == "arc" else None
            if arc_taps:
                cursor = arc_taps.end()
            if source[cursor:cursor + 1] != ";":
                raise ValueError("expected ';' after AFF event")
            cursor += 1
            if fixed_projection and kind == "camera":
                raise ValueError("camera motion requires a dynamic projection")
            if fixed_projection and kind == "scenecontrol":
                fields = [s.strip() for s in args.split(",")]
                scene = fields[1] if len(fields) > 1 else ""
                if widen_controls is not None and scene in {"enwidencamera", "enwidenlanes", "hidegroup"}:
                    if len(fields) != 4 or _finite(fields[2]) < 0 or _finite(fields[3]) not in (0, 1):
                        raise ValueError(f"invalid {scene} transition")
                    if scene != "hidegroup":
                        widen_controls.append((int(fields[0]), scene, _finite(fields[2]), int(fields[3])))
                elif scene not in _FIXED_PLANE_SCENES:
                    raise ValueError(f"unsupported scenecontrol for fixed projection: {scene!r}")
            group, ignored = groups[-1]
            if not ignored:
                notes.extend(_read_notes(kind, args, arc_taps[1] if arc_taps else None, group, arc_bridges))
        except ValueError as error:
            raise ValueError(f"AFF line {line}: {error}") from error
    if len(groups) > 1:
        raise ValueError("AFF ended inside a timing group")
    return tuple(sorted(notes, key=lambda note: note.start_ms))


def load_aff(path: Path | str, *, fixed_projection: bool = False) -> tuple[Note, ...]:
    return parse_aff(Path(path).read_text(encoding="utf-8-sig"), fixed_projection=fixed_projection)

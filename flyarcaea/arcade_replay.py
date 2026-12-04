"""Export a post-FlyWire touch trace as a native ArcCreate 1.2.68 scene overlay."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
import wave
import zlib

from .android_touch import _validate_events
from .chart import parse_aff, parse_audio_offset
from .controller import ScreenMap, TouchEvent


UPSTREAM = "https://github.com/Arcthesia/ArcCreate/tree/1.2.68"
_COLORS = ((72, 255, 208), (255, 211, 69), (246, 110, 231), (108, 204, 255),
           (255, 139, 74), (185, 255, 91), (163, 143, 255), (255, 139, 167),
           (202, 231, 255), (183, 224, 159))


def _marker(color):
    """Original transparent ring with a center point in touch coordinates."""
    side = 80
    raw = bytearray()
    for y in range(side):
        raw.append(0)
        for x in range(side):
            r = math.hypot(x + .5 - side/2, y + .5 - side/2)
            if r < 4 or 26 <= r < 29 or 34 <= r < 37:
                raw.extend((20, 20, 26, 250))
            elif r < 7 or 29 <= r < 34:
                raw.extend((*color, 255))
            else:
                raw.extend((0, 0, 0, 0))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", side, side, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _world_position(x, y, surface, mapping):
    if surface == "floor":
        ox, oy = mapping.lane1
        dx, dy = mapping.lane4[0] - ox, mapping.lane4[1] - oy
        length_sq = dx*dx + dy*dy
        if length_sq < 1e-12:
            raise ValueError("Singular floor calibration")
        fraction = ((x-ox)*dx + (y-oy)*dy) / length_sq
        if math.hypot(ox + fraction*dx - x, oy + fraction*dy - y) > 1e-6:
            raise ValueError("Floor contact falls outside the calibrated judgement line")
        lane = 1 + 3*fraction
        return 4.25*(2.5-lane), 0.
    if surface != "sky":
        raise ValueError("World display requires a floor/sky surface on each post-gate event")
    ox, oy = mapping.sky00
    xx, xy = mapping.sky10[0] - ox, mapping.sky10[1] - oy
    yx, yy = mapping.sky01[0] - ox, mapping.sky01[1] - oy
    determinant = xx*yy - xy*yx
    if abs(determinant) < 1e-9:
        raise ValueError("Singular sky calibration")
    arc_x = ((x-ox)*yy - (y-oy)*yx) / determinant
    arc_y = (xx*(y-oy) - xy*(x-ox)) / determinant
    # ArcCreate Gameplay.ArcFormula and Values, native judgement plane at z=0.
    return 4.25 - 8.5*arc_x, 1 + 4.5*arc_y


def _pointer_keys(events, raw_events, mapping):
    contacts = defaultdict(dict)
    surfaces = {}
    for ev, raw in zip(events, raw_events, strict=True):
        # The editor samples its chart clock as integer ms. Replay an event
        # at the first sample at or after it and hold until the next delivery.
        if mapping is None:
            x, y = ev.x, 1 - ev.y
        else:
            surface = raw.get("surface")
            if ev.phase != "down" and surfaces[ev.contact_id] != surface:
                raise ValueError("Touch surface changed within a contact lifecycle")
            surfaces[ev.contact_id] = surface
            x, y = _world_position(ev.x, ev.y, surface, mapping)
        contacts[ev.contact_id][math.ceil(ev.t_ms)] = (x, y, int(ev.phase != "up"))
    return contacts


def _lua(contacts, space):
    lines = [
        "-- Actual contact state sampled on the ArcCreate chart clock.",
    ]
    if space == "world":
        # This canvas is a direct identity child of Playfield. The built-in
        # scene.worldCanvas instead inherits the WorldCanvasRealign x/z flips.
        lines += ["local playfield = Scene.createCanvas(true)", "local function pointer(file, rows)",
                  '  local image = Scene.createSprite(file, "default", "notes")',
                  "  image.setParent(playfield)"]
    else:
        lines += ["local function pointer(file, rows)",
                  '  local image = Scene.createImage(file, "default", "overlay")']
    lines += [
        '  local x = Channel.keyframe().setDefaultEasing("inconstant")',
        '  local y = Channel.keyframe().setDefaultEasing("inconstant")',
        '  local visible = Channel.keyframe().setDefaultEasing("inconstant")',
        "  visible.addKey(-1, 0)",
        "  local px, py, pv = nil, nil, 0",
        "  for _, row in ipairs(rows) do",
        "    local t, nx, ny, v = row[1], row[2], row[3], row[4]",
        "    if nx ~= px then x.addKey(t, nx) end",
        "    if ny ~= py then y.addKey(t, ny) end",
        "    if v ~= pv then visible.addKey(t, v) end",
        "    px, py, pv = nx, ny, v",
        "  end",
    ]
    if space == "world":
        lines += ["  image.translationX, image.translationY, image.translationZ = x, y, 0",
                  "  image.rotationX, image.rotationY, image.rotationZ = 0, 180, 0",
                  "  image.scaleX, image.scaleY, image.scaleZ = 2.5, 2.5, 1",
                  "  image.sort = 500"]
    else:
        lines += ["  image.anchorMinX, image.anchorMaxX = x, x",
                  "  image.anchorMinY, image.anchorMaxY = y, y",
                  "  image.pivotX, image.pivotY = 0.5, 0.5",
                  "  image.translationX, image.translationY = 0, 0",
                  "  image.rectW, image.rectH = 72, 72"]
    lines += ["  image.active = visible", "end"]
    for contact_id, keys in sorted(contacts.items()):
        lines.append(f'pointer("finger-{contact_id}.png", {{')
        for tick, (x, y, active) in keys.items():
            lines.append(f"  {{{tick},{x:.12g},{y:.12g},{active}}},")
        lines.append("})")
    return "\n".join(lines) + "\n"


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_project(chart, trace, out, *, audio=None, title=None, composer=None, difficulty=None,
                   space="screen"):
    chart, trace, out = Path(chart), Path(trace), Path(out)
    if space not in ("screen", "world"):
        raise ValueError("space must be screen or world")
    chart_bytes = chart.read_bytes()
    contents = chart_bytes.decode("utf-8-sig")
    payload = json.loads(trace.read_bytes())
    if payload.get("version") != 1 or not isinstance(payload.get("events"), list):
        raise ValueError("Expected a version 1 post-gate FlyWire trace")
    events = _validate_events(TouchEvent(**row) for row in payload["events"])
    info = payload.get("report", {})
    source = Path(info["chart"]) if info.get("chart") else None
    chart_sha = hashlib.sha256(chart_bytes).hexdigest()
    declared_sha = info.get("chart_sha256")
    verification = "legacy_trace_without_available_source"
    if declared_sha is not None:
        if declared_sha != chart_sha:
            raise ValueError("The recorded chart SHA-256 differs from the requested AFF")
        verification = "recorded_sha256"
    elif source is not None and source.is_file():
        if _sha(source) != chart_sha:
            raise ValueError("The source chart in the legacy FlyWire report differs from the requested AFF")
        verification = "legacy_source_file_compared"
    offset = parse_audio_offset(contents)
    if info.get("event_clock", "chart_ms") != "chart_ms" or info.get("audio_offset_ms", offset) != offset:
        raise ValueError("Trace clock or audio offset differs from the requested AFF")
    first_bpm = re.search(r"(?i)\btiming\(\s*[+-]?\d+\s*,\s*([+-]?[\d.]+)", contents)
    bpm = float(first_bpm[1]) if first_bpm and float(first_bpm[1]) > 0 else 120.
    if space == "world" and not payload.get("screen_map"):
        raise ValueError("World display requires the trace's recorded screen_map")
    mapping = ScreenMap(**payload["screen_map"]) if space == "world" else None
    contacts = _pointer_keys(events, payload["events"], mapping)
    sidecar = chart.with_suffix(".json")
    metadata = {}
    if sidecar.is_file():
        record = json.loads(sidecar.read_bytes())
        if isinstance(record, dict) and isinstance(record.get("chart"), dict):
            if record["chart"].get("sha256") == chart_sha:
                metadata = record
    source_difficulty = " ".join(str(value) for value in
                                 (metadata.get("difficulty_class"), metadata.get("display_level"))
                                 if value is not None)
    if out.exists():
        raise FileExistsError(f"Project destination already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as workdir:
        work = Path(workdir) / "project"
        scene = work / "Scenecontrol"
        scene.mkdir(parents=True)
        (work / "0.aff").write_bytes(chart_bytes)
        (scene / "0.lua").write_text(_lua(contacts, space), encoding="utf-8")
        for index, contact_id in enumerate(sorted(contacts)):
            (scene / f"finger-{contact_id}.png").write_bytes(_marker(_COLORS[index % len(_COLORS)]))
        if audio is not None:
            audio = Path(audio)
            audio_name = "audio" + audio.suffix.lower()
            shutil.copyfile(audio, work / audio_name)
        else:
            audio_name = "silence.wav"
            # Include the chart tail even when the controller emits zero contacts.
            notes = parse_aff(contents)
            max_ms = max([0, *(ev.t_ms for ev in events), *(n.end_ms for n in notes)]) + offset + 1500
            with wave.open(str(work / audio_name), "wb") as writer:
                writer.setparams((1, 1, 8000, 0, "NONE", "not compressed"))
                writer.writeframes(bytes([128]) * max(8000, math.ceil(max_ms * 8)))
        chart_settings = dict(chartPath="0.aff", audioPath=audio_name,
                              title=title or metadata.get("title") or chart.stem, baseBpm=bpm)
        if composer or metadata.get("artist"):
            chart_settings["composer"] = composer or metadata["artist"]
        if difficulty or source_difficulty:
            chart_settings["difficulty"] = difficulty or source_difficulty
        project = dict(lastOpenedChartPath="0.aff", charts=[chart_settings])
        # JSON is valid flow-style YAML, read by ArcCreate's YamlDotNet deserializer.
        (work / "FlyWire.arcproj").write_text(json.dumps(project, indent=2), encoding="utf-8")
        sc_events = Counter(re.findall(r"(?i)scenecontrol\(\s*[+-]?\d+\s*,\s*([\w]+)", contents))
        built_in = {"trackdisplay", "hidegroup", "groupalpha", "enwidenlanes", "enwidencamera"}
        manifest = dict(renderer="ArcCreate 1.2.68", upstream=UPSTREAM, chart_sha256=chart_sha,
                        trace_sha256=_sha(trace), trace_chart_verification=verification,
                        trace_chart_verified=verification != "legacy_trace_without_available_source",
                        flywire_revision=info.get("flywire_revision"), original_audio=audio is not None,
                        audio_sha256=_sha(work / audio_name), audio_offset_ms=offset,
                        timing="source chart milliseconds, ceil to editor millisecond; zero-order hold",
                        space=space, metadata_source=sidecar.name if metadata else None,
                        coordinates=("normalized touch viewport, x right and y down" if space == "screen"
                                     else "inverse recorded floor/sky calibration, ArcCreate judgement plane z=0"),
                        events_by_surface=dict(Counter(row.get("surface", "unknown") for row in payload["events"])),
                        phases=dict(Counter(e.phase for e in events)), scenecontrol_types=dict(sc_events),
                        scenecontrol_without_handler=sorted(set(sc_events) - built_in),
                        contacts=len(contacts), events=len(events))
        (work / "replay-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        work.rename(out)
    return out / "FlyWire.arcproj"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--composer")
    parser.add_argument("--difficulty")
    parser.add_argument("--space", choices=("screen", "world"), default="screen")
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args(argv)
    print(export_project(opts.chart, opts.trace, opts.out, audio=opts.audio, title=opts.title,
                         composer=opts.composer, difficulty=opts.difficulty, space=opts.space).resolve())


if __name__ == "__main__":
    main()

"""Index candidate Arcaea playfield windows in a local or partial recording."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, asdict
import json
from math import isfinite
from pathlib import Path
import sys

import av

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flyarcaea.realtime.progress import song_progress_position  # noqa: E402
from flyarcaea.realtime.scene import SceneAnchors  # noqa: E402


SECOND_NS = 1_000_000_000
MAX_PROGRESS_GAP_S = 18.0


@dataclass(frozen=True)
class Sample:
    pts_ns: int
    scene: str
    progress_px: float | None


def scan(
    source: Path, start_ns: int, through_ns: int | None, interval_ns: int, *, keyframes_only: bool
) -> tuple[list[Sample], dict]:
    samples = []
    anchors = SceneAnchors()
    before = source.stat().st_size
    stop_reason = "end_of_available_video"
    warning = None
    with av.open(str(source)) as container:
        if not container.streams.video:
            raise ValueError("Recording has no video stream")
        stream = container.streams.video[0]
        codec = stream.codec_context
        codec.thread_count = 1
        if keyframes_only:
            codec.skip_frame = "NONKEY"
        duration_ns = None if container.duration is None else container.duration * 1000
        if start_ns:
            try:
                container.seek(start_ns // 1000, backward=True)
            except av.error.FFmpegError:
                if duration_ns is not None:
                    raise
                # An unfinalized Matroska may not have seek cues.
                warning = "Partial recording has no seek cues. For a bounded scan omit --from-s."
                return samples, {
                    "initial_file_bytes": before, "final_file_bytes": source.stat().st_size,
                    "container_duration_ns": duration_ns, "stop_reason": "partial_seek_unavailable",
                    "warning": warning,
                }
        next_sample = start_ns
        try:
            for frame in container.decode(stream):
                time_base = frame.time_base or stream.time_base
                if frame.pts is None or time_base is None:
                    continue
                pts_ns = round(frame.pts * time_base * SECOND_NS)
                if through_ns is not None and pts_ns > through_ns:
                    stop_reason = "requested_time_limit"
                    break
                if pts_ns < next_sample:
                    continue
                next_sample += ((pts_ns - next_sample) // interval_ns + 1) * interval_ns
                rgb = frame.to_ndarray(format="rgb24")
                scene = anchors.analyze(rgb)
                kind = (
                    "pause" if scene.paused else "results" if scene.results
                    else "playfield" if scene.playfield else "unclassified"
                )
                progress = None if scene.results else song_progress_position(rgb, paused=scene.paused)
                samples.append(Sample(pts_ns, kind, progress))
        except av.error.FFmpegError as error:
            if duration_ns is not None:
                raise
            stop_reason = "partial_decoder_tail"
            warning = str(error)
    return samples, {
        "initial_file_bytes": before, "final_file_bytes": source.stat().st_size,
        "container_duration_ns": duration_ns, "stop_reason": stop_reason, "warning": warning,
    }


def _progress_step(first: Sample, second: Sample) -> bool:
    if (first.scene in ("pause", "results") or second.scene in ("pause", "results")
            or first.progress_px is None or second.progress_px is None):
        return False
    elapsed_s = (second.pts_ns - first.pts_ns) / SECOND_NS
    delta = second.progress_px - first.progress_px
    return 0 < elapsed_s <= MAX_PROGRESS_GAP_S and 0.9 <= delta <= max(4.0, 10.0 * elapsed_s)


def _moving_progress(samples: list[Sample]) -> set[int]:
    moves = [_progress_step(first, second) for first, second in zip(samples, samples[1:])]
    confirmed = set()
    for index, (first, second) in enumerate(zip(moves, moves[1:])):
        if first and second:
            confirmed.update((index, index + 1, index + 2))
    return confirmed


def _restart(first: Sample, second: Sample) -> bool:
    return (first.progress_px is not None and second.progress_px is not None
            and second.progress_px <= 12.0 and first.progress_px - second.progress_px >= 8.0)


def index_segments(samples: list[Sample], bridge_ns: int) -> list[dict]:
    progress = _moving_progress(samples)
    segments = []
    active: list[int] = []

    def end(reason: str) -> None:
        if not active:
            return
        first, last = active[0], active[-1]
        first_pts, last_pts = samples[first].pts_ns, samples[last].pts_ns
        before = samples[first - 1] if first else None
        after = samples[last + 1] if last + 1 < len(samples) else None
        positions = [samples[i].progress_px for i in active if samples[i].progress_px is not None]
        anchor_count = sum(samples[i].scene == "playfield" for i in active)
        progress_count = sum(i in progress for i in active)
        midpoint = (first_pts + last_pts) // 2
        review = min((samples[i].pts_ns for i in active), key=lambda pts: abs(pts - midpoint))
        segments.append({
            "id": len(segments) + 1,
            "chart_title": None, "difficulty": None, "rating": None,
            "first_playfield_pts_ns": first_pts,
            "last_playfield_pts_ns": last_pts,
            "first_playfield_s": round(first_pts / SECOND_NS, 3),
            "last_playfield_s": round(last_pts / SECOND_NS, 3),
            "previous_sample": None if before is None else asdict(before),
            "next_sample": None if after is None else asdict(after),
            "boundary_after": reason,
            "review_pts_ns": review,
            "playfield_samples": len(active),
            "scene_anchor_samples": anchor_count,
            "moving_progress_samples": progress_count,
            "bridged_samples": last - first + 1 - len(active),
            "first_progress_px": positions[0] if positions else None,
            "last_progress_px": positions[-1] if positions else None,
            "evidence": ("single_sample" if len(active) == 1 else "progress_confirmed"
                         if progress_count else "scene_anchor"),
        })
        active.clear()

    for index, sample in enumerate(samples):
        if sample.scene in ("pause", "results"):
            end(sample.scene)
            continue
        if sample.scene != "playfield" and index not in progress:
            if active and sample.pts_ns - samples[active[-1]].pts_ns > bridge_ns:
                end("playfield_evidence_lost")
            continue
        if active:
            previous = active[-1]
            elapsed = sample.pts_ns - samples[previous].pts_ns
            if index in progress and _restart(samples[previous], sample):
                end("progress_restarted")
            elif elapsed > MAX_PROGRESS_GAP_S * SECOND_NS:
                end("capture_gap")
            elif index > previous + 1 and elapsed > bridge_ns:
                end("playfield_evidence_lost")
        active.append(index)
    end("scan_boundary")
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, help="Write a JSON index. Defaults to stdout.")
    parser.add_argument("--from-s", type=float, default=0.0)
    parser.add_argument("--through-s", type=float)
    parser.add_argument("--sample-s", type=float, default=1.0)
    parser.add_argument("--bridge-s", type=float, default=3.0)
    parser.add_argument("--keyframes-only", action="store_true", help="Fast scan with GOP-scale boundaries.")
    parser.add_argument("--include-samples", action="store_true", help="Include every classified frame's evidence.")
    args = parser.parse_args()
    if not all(isfinite(v) and v >= 0 for v in (args.from_s, args.bridge_s, args.sample_s)):
        parser.error("Scan times must be finite and nonnegative")
    if args.sample_s < 0.1:
        parser.error("--sample-s must be at least 0.1 seconds")
    if args.through_s is not None and (not isfinite(args.through_s) or args.through_s <= args.from_s):
        parser.error("--through-s must follow --from-s")
    if args.out is not None and (
        args.out.suffix.lower() != ".json" or args.out.resolve() == args.recording.resolve()
        or (args.out.exists() and args.out.samefile(args.recording))
    ):
        parser.error("--out must be a separate JSON file")
    through_ns = None if args.through_s is None else round(args.through_s * SECOND_NS)
    samples, source = scan(
        args.recording, round(args.from_s * SECOND_NS), through_ns, round(args.sample_s * SECOND_NS),
        keyframes_only=args.keyframes_only,
    )
    report = {
        "source": args.recording.as_posix(),
        "source_observation": source,
        "mode": "keyframes_only_coarse" if args.keyframes_only else "sparse_classification",
        "requested_sample_s": args.sample_s,
        "requested_from_s": args.from_s,
        "requested_through_s": args.through_s,
        "bridge_s": args.bridge_s,
        "sample_count": len(samples),
        "scene_sample_counts": dict(Counter(sample.scene for sample in samples)),
        "first_sample_pts_ns": samples[0].pts_ns if samples else None,
        "last_sample_pts_ns": samples[-1].pts_ns if samples else None,
        "segments": index_segments(samples, round(args.bridge_s * SECOND_NS)),
        "notes": [
            "Times are native recording PTS; first/last positive samples give an observed interval.",
            "A scan-boundary ending may extend beyond this index. A paused interval may belong to the same chart.",
            "Chart labels are for manual review. An unknown theme can lack usable stripe and progress evidence.",
        ],
    }
    if args.include_samples:
        report["samples"] = [asdict(sample) for sample in samples]
    payload = json.dumps(report, indent=2) + "\n"
    if args.out is None:
        print(payload, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()

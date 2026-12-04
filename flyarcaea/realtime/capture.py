"""Observe the live game screen/audio without sending any Android control."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .recorder import Recorder
from .sensors import (
    AudioTap,
    REPO_ROOT,
    apply_audio_gain,
    audio_block,
    frame_pts_ns,
    frame_to_rgb,
    load_audio_perceiver,
    load_vision_perceiver,
    peak_dbfs,
    process_audio_block,
)


DEFAULT_SERVER = REPO_ROOT / "data" / "scrcpy-server-v3.3.4"
DEFAULT_ADB = REPO_ROOT / "runtime" / "sdk" / "platform-tools" / "adb.exe"
PTS_REWIND_MS = 500.0


def default_adb() -> str:
    return str(DEFAULT_ADB) if DEFAULT_ADB.exists() else "adb"


def rms_dbfs(mono: np.ndarray) -> float:
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if rms <= 1e-8:
        return -120.0
    return round(20.0 * math.log10(rms), 2)


def _session(serial: str, server: str | Path, args: Any, *, control: bool) -> Any:
    import inspect

    from flyarcaea.live.transport import ScrcpySession

    if not serial or not str(serial).strip():
        raise ValueError("an explicit ADB serial is required")
    options: dict[str, Any] = {
        "adb": args.adb or default_adb(),
        "decoder": args.decoder,
        "max_fps": args.fps,
        "pixel_format": "rgb24",
        "require_audio": not args.allow_no_audio,
        "require_landscape": True,
        # The real game is already upright landscape.  Do not force @90: a
        # hard-coded rotation can invert a correctly oriented title screen.
        "capture_orientation": getattr(args, "capture_orientation", None),
        "wait_for_first_frame": True,
        "stale_after_ms": args.stale_ms,
    }
    parameters = inspect.signature(ScrcpySession.start).parameters
    if "control" in parameters:
        options["control"] = bool(control)
    if getattr(args, "force_adb_forward", False):
        if "force_adb_forward" in parameters:
            options["force_adb_forward"] = True
        else:
            print(
                "warning: this transport does not expose force_adb_forward; "
                "using its standard explicit-serial ADB forward",
                flush=True,
            )
    return ScrcpySession.start(str(serial), server, **options)


def run_capture(args: Any) -> int:
    """Capture loop.  It never constructs a touch or calls ``session.touch``.

    Any early stream death, required-stream absence, or large media PTS rewind
    is a capture failure: telemetry is still finalized, but the process returns
    nonzero so an operator does not calibrate from a silently broken stream.
    """

    recorder = Recorder(
        args.out,
        tag="capture",
        save_pcm=args.save_pcm,
        save_screens=args.save_screens,
        screens_every=args.screens_every,
        max_screens=args.max_screens,
    )
    session = None
    tap: AudioTap | None = None
    audio_perceiver = None
    exit_code = 0
    failure: str | None = None
    interrupted = False
    frame_count = 0
    audio_count = 0
    first_size: tuple[int, int] | None = None
    captured_last_pts_ns = 0
    last_video_pts_ns: int | None = None
    last_audio_pts_ns: int | None = None
    started = time.monotonic()
    summary: dict[str, Any] | None = None

    try:
        try:
            session = _session(args.serial, args.server, args, control=False)
            tap = AudioTap(session.grabber)
            tap.install()
            audio_perceiver = None if args.no_audio_perception else load_audio_perceiver()
            vision = load_vision_perceiver(args.calibration)
            info = session.info
            recorder.merge_stats(
                mode="capture",
                serial=args.serial,
                server=str(Path(args.server)),
                capture_orientation=getattr(args, "capture_orientation", None),
                session=None if info is None else {
                    "serial": info.serial,
                    "video_size": info.video_size,
                    "audio": info.audio_codec,
                    "sample_rate": info.sample_rate,
                    "channels": info.channels,
                    "decoder": info.decoder,
                },
            )
            print(
                f"scrcpy {args.serial}: video {info.video_size[0]}x{info.video_size[1]} "
                f"({info.decoder}), audio {info.audio_codec} "
                f"{info.sample_rate} Hz x{info.channels}",
                flush=True,
            )
            print(
                "capture is observe-only; Android control is never sent. "
                f"Writing {recorder.out_dir}",
                flush=True,
            )
            if audio_perceiver is None:
                print(
                    "AudioPerceiver is not available yet; audio RMS/PCM is still recorded.",
                    flush=True,
                )

            last_frame_seq = 0
            last_status = started
            last_status_frames = 0
            last_status_audio = 0
            last_detections = 0
            last_targets = 0
            deadline = None if args.duration <= 0 else started + args.duration

            while True:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    break
                if session.closed or not session.alive:
                    gap = session.stats().video_error or session.stats().audio_error
                    failure = f"transport stopped before duration: {gap or 'session closed'}"
                    recorder.add_error(failure)
                    break
                current_stats = session.stats()
                stream_error = current_stats.video_error or (
                    None if args.allow_no_audio else current_stats.audio_error
                )
                if stream_error:
                    failure = f"required stream failed early: {stream_error}"
                    recorder.add_error(failure)
                    break

                for chunk in tap.drain():
                    pts_ns = int(getattr(chunk, "pts_us", 0)) * 1000
                    if (
                        last_audio_pts_ns is not None
                        and pts_ns < last_audio_pts_ns - int(PTS_REWIND_MS * 1e6)
                    ):
                        failure = (
                            f"audio PTS rewound {(last_audio_pts_ns - pts_ns) / 1e6:.1f} ms; "
                            "refusing to calibrate across a new media clock"
                        )
                        recorder.add_error(failure)
                        break
                    last_audio_pts_ns = pts_ns
                    try:
                        block = audio_block(chunk)
                    except (TypeError, ValueError) as error:
                        recorder.add_error(f"bad audio block: {error}")
                        continue
                    recorder.write_pcm(block.raw, block.sample_rate)
                    result = None
                    perception_block = apply_audio_gain(block, float(args.audio_gain_db))
                    if audio_perceiver is not None:
                        try:
                            result = process_audio_block(audio_perceiver, perception_block)
                        except Exception as error:  # noqa: BLE001 - isolate sensor
                            recorder.add_error(f"audio perception failed: {error}")
                            audio_perceiver = None
                    recorder.audio_snapshot(
                        block,
                        result,
                        rms_dbfs(block.pcm),
                        gain_db=float(args.audio_gain_db),
                        raw_peak_dbfs=peak_dbfs(block.raw.astype(np.float32) / 32768.0),
                        perception_peak_dbfs=peak_dbfs(
                            perception_block.raw.astype(np.float32) / 32768.0
                        ),
                    )
                    recorder.count("audio_blocks")
                    audio_count += 1
                if failure:
                    break

                frame = session.latest_video(max_age_ms=None)
                if frame is not None and frame.sequence != last_frame_seq:
                    last_frame_seq = frame.sequence
                    frame_count += 1
                    try:
                        pts_ns = frame_pts_ns(frame)
                        if (
                            last_video_pts_ns is not None
                            and pts_ns < last_video_pts_ns - int(PTS_REWIND_MS * 1e6)
                        ):
                            raise RuntimeError(
                                f"video PTS rewound {(last_video_pts_ns - pts_ns) / 1e6:.1f} ms"
                            )
                        rgb = frame_to_rgb(frame)
                        if first_size is None:
                            first_size = (int(rgb.shape[1]), int(rgb.shape[0]))
                        result = vision.process(rgb, pts_ns)
                    except Exception as error:  # noqa: BLE001 - report, then stop
                        failure = f"vision failed on frame {frame.sequence}: {error}"
                        recorder.add_error(failure)
                        break
                    last_video_pts_ns = pts_ns
                    captured_last_pts_ns = pts_ns
                    last_detections = int(getattr(result, "detections", 0))
                    last_targets = len(getattr(result, "targets", ()))
                    recorder.count("video_frames")
                    recorder.count("detections", last_detections)
                    recorder.count("targets", last_targets)
                    recorder.count("notes", len(getattr(result, "notes", ())))
                    recorder.count("arcs", len(getattr(result, "arcs", ())))
                    recorder.track_snapshot(
                        pts_ns=pts_ns,
                        time_s=float(getattr(result, "time_s", 0.0)),
                        notes=tuple(getattr(result, "notes", ())),
                        arcs=tuple(getattr(result, "arcs", ())),
                        targets=tuple(getattr(result, "targets", ())),
                        detections=last_detections,
                        dropped=int(getattr(result, "dropped_detections", 0)),
                        processing_shape=tuple(getattr(result, "processing_shape", (0, 0))),
                        vanished=tuple(getattr(result, "vanished", ())),
                    )
                    recorder.maybe_screenshot(
                        rgb,
                        pts_ns=pts_ns,
                        frame_index=frame_count,
                        detections=last_detections,
                        force=frame_count == 1,
                    )

                now = time.monotonic()
                if now - last_status >= args.status_seconds:
                    elapsed = now - last_status
                    status_fps = (frame_count - last_status_frames) / max(elapsed, 1e-6)
                    status_audio_fps = (audio_count - last_status_audio) / max(elapsed, 1e-6)
                    last_status_frames, last_status_audio = frame_count, audio_count
                    last_status = now
                    snapshot = session.clock.snapshot()
                    stats = session.stats()
                    tap_stats = tap.stats() if tap is not None else {}
                    print(
                        f"[{now - started:7.1f}s] video {status_fps:5.1f} fps "
                        f"det {last_detections:2d} targets {last_targets:2d} | "
                        f"audio {status_audio_fps:5.1f} blk/s q{tap.pending} "
                        f"gap {tap_stats.get('missing_blocks', 0)} "
                        f"| drop slot v{stats.video_dropped} a{stats.audio_dropped} "
                        f"| clock v={snapshot.video_offset_ns} a={snapshot.audio_offset_ns}",
                        flush=True,
                    )

                if frame is None or frame.sequence == last_frame_seq:
                    time.sleep(0.001)

            if not interrupted and failure is None and deadline is not None and time.monotonic() < deadline:
                failure = "capture loop ended before the requested duration"
            if failure is None and frame_count == 0:
                failure = "no video frames captured"
            if (
                failure is None
                and not args.allow_no_audio
                and audio_count == 0
            ):
                failure = "no audio blocks captured"
            if failure is None and tap is not None:
                tap_stats = tap.stats()
                if (
                    tap_stats.get("missing_blocks", 0)
                    or tap_stats.get("out_of_order", 0)
                    or tap_stats.get("queue_dropped", 0)
                ):
                    failure = (
                        f"ordered PCM loss: {tap_stats['missing_blocks']} missing, "
                        f"{tap_stats['out_of_order']} out of order, "
                        f"{tap_stats['queue_dropped']} queue drops"
                    )
            if failure is not None:
                exit_code = 1
        except KeyboardInterrupt:
            interrupted = True
            exit_code = 130
            recorder.add_error("capture interrupted by user")
        except Exception as error:  # noqa: BLE001 - preserve telemetry on failure
            failure = f"{type(error).__name__}: {error}"
            exit_code = 1
            recorder.add_error(failure)
    finally:
        if tap is not None:
            tap.uninstall()
        if session is not None:
            try:
                stats = session.stats()
                tap_stats = tap.stats() if tap is not None else {}
                recorder.merge_stats(
                    transport={
                        "video_packets": stats.video_packets,
                        "video_frames": stats.video_frames,
                        "video_dropped": stats.video_dropped,
                        "video_stale": stats.video_stale,
                        "video_decode_errors": stats.video_decode_errors,
                        "video_resyncs": stats.video_resyncs,
                        "audio_packets": stats.audio_packets,
                        "audio_chunks": stats.audio_chunks,
                        "audio_latest_slot_overwrites": stats.audio_dropped,
                        "audio_errors": stats.audio_errors,
                        "audio_error": stats.audio_error,
                        "video_error": stats.video_error,
                        "tap": tap_stats,
                    },
                    actual_frame_size=first_size,
                    captured_last_pts_ns=captured_last_pts_ns,
                    declared_video_size=None if session.info is None else session.info.video_size,
                    clock=_clock_summary(session),
                    failure=failure,
                    interrupted=interrupted,
                    exit_code=exit_code,
                )
            except Exception as error:  # noqa: BLE001
                recorder.add_error(f"final telemetry failed: {error}")
            try:
                if session.touch is not None:
                    session.touch.release_all()
            except Exception:
                pass
            session.close()
        summary = recorder.close()
        print(f"Capture summary: {recorder.summary_path}")
        if summary is not None:
            print(
                f"frames={summary['counts'].get('video_frames', 0)} "
                f"audio_blocks={summary['counts'].get('audio_blocks', 0)} "
                f"detections={summary['counts'].get('detections', 0)}"
            )
        if failure:
            print(f"CAPTURE FAILED: {failure}")
    return exit_code


def _clock_summary(session: Any) -> dict[str, Any]:
    try:
        snap = session.clock.snapshot()
    except Exception:
        return {}
    return {
        "offset_ns": snap.offset_ns,
        "video_offset_ns": snap.video_offset_ns,
        "audio_offset_ns": snap.audio_offset_ns,
        "observations": snap.observations,
        "pts_resets": snap.pts_resets,
        "last_video_pts_us": snap.last_video_pts_us,
        "last_audio_pts_us": snap.last_audio_pts_us,
        "av_origin_skew_ns": None
        if snap.video_offset_ns is None or snap.audio_offset_ns is None
        else snap.audio_offset_ns - snap.video_offset_ns,
    }

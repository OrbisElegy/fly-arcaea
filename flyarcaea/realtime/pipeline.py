"""Live closed-loop orchestration: media -> perception -> FlyWire -> touch.

The pipeline keeps the injection loop separate from full-resolution vision work.
Audio blocks are consumed in order, the shared media clock maps both streams to
host time, and only gate-confirmed contacts are sent.  ``--inject`` is enforced
by the CLI; without it this module runs the same loop with a shadow injector.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from .arc_releases import ArcReleaseEvidence
from .blank_taps import BlankTapEvidence
from .capture import _session, default_adb
from .clock import MediaClock
from .control import ContactController
from .fusion import AudioFusion
from .gameplay import GameplayArm
from .gate import NeuralGate, TouchInjector, arc_move_limit
from .judgement import FrameFeed, load_judgement_hook
from .network_guard import NetworkGuardError, NetworkGuardWorker, assert_guest_offline
from .recorder import Recorder
from .retry import RetryHandoff
from .scene import SceneAnchors, SceneState
from .sensors import (
    AudioTap,
    REPO_ROOT,
    apply_audio_gain,
    audio_block,
    frame_pts_ns,
    frame_recv_ns,
    frame_to_rgb,
    load_audio_perceiver,
    load_vision_perceiver,
    peak_dbfs,
    process_audio_block,
)
from .vision_worker import VisionWorker


DEFAULT_DATA = REPO_ROOT / "data" / "flywire"
PTS_REWIND_MS = 500.0


class MediaRewind(RuntimeError):
    """Device media PTS jumped backwards beyond the safe threshold."""


class _CapturedScene(NamedTuple):
    pts_ns: int
    recv_ns: int
    state: SceneState
    evaluated_host_ns: int

    def telemetry(self) -> dict[str, Any]:
        return {
            "capture_pts_ns": self.pts_ns,
            "capture_recv_ns": self.recv_ns,
            "capture_evaluated_host_ns": self.evaluated_host_ns,
            "capture_scene_ok": self.state.playfield,
            "capture_paused": bool(getattr(self.state, "paused", False)),
        }


class RealtimeRunner:
    def __init__(self, args: Any) -> None:
        self.args = args
        self.recorder = Recorder(
            args.out,
            tag="run",
            save_pcm=args.save_pcm,
            save_screens=args.save_screens,
            screens_every=args.screens_every,
            max_screens=getattr(args, "max_screens", 240),
        )
        self.session: Any = None
        self.tap: AudioTap | None = None
        self.worker: VisionWorker | None = None
        self._replay_pending_vision: deque[tuple[int, int]] | None = None
        self.gate: NeuralGate | None = None
        self.controller: ContactController | None = None
        self.injector: TouchInjector | None = None
        self.clock = MediaClock()
        self.fusion = AudioFusion(
            max_audio_age_ms=float(getattr(args, "max_audio_age_ms", 260.0))
        )
        self.vision: Any = None
        self.ground_readout: Any = None
        self.arc_preview: Any = None
        self.arctap_replay: Any = None
        self.hold_tail_replay: Any = None
        self.audio: Any = None
        self.runtime: Any = None
        self.latencies: tuple[float, ...] = ()
        self.arm: GameplayArm | None = None
        self.judgement = load_judgement_hook()
        self.floor_timing_policy = False
        self.judgement_feed = FrameFeed(self.judgement.on_frame)
        self.blank_taps: BlankTapEvidence | None = None
        self.arc_releases = ArcReleaseEvidence() if args.inject and not args.dry_run else None
        self.scene: SceneAnchors | None = None
        self.retry_handoff = RetryHandoff() if getattr(args, "handoff_after_retry", False) else None
        self._last_scene_ok: bool | None = None
        self._captured_scene: _CapturedScene | None = None
        self._suspended_capture: _CapturedScene | None = None
        self._negative_scene_pts_ns: int | None = None
        self.network_guard: Any = None
        self.network_worker: NetworkGuardWorker | None = None
        self._hook_frame_allowed = False
        self._screenshots_allowed = False
        self._stopping = False
        self.failure: str | None = None
        self.interrupted = False
        self.exit_code = 0
        self.frames = 0
        self.audio_blocks = 0
        self.deadline = 0
        self.started_host_ns = 0
        self.last_status_host_ns = 0
        self.last_status_frames = 0
        self.last_status_audio = 0
        self.last_pts_ns = 0
        self.last_vision_age_ms = None
        self.sent_seen = 0
        self.safety_seen = 0
        self.scene_end_ns = None

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        args = self.args
        seed = getattr(args, "timing_state_in", None)
        frozen = getattr(args, "freeze_timing", False)
        if seed is not None or getattr(args, "timing_state_out", None) is not None or frozen:
            state = json.loads(seed.read_text(encoding="utf-8")) if seed is not None else None
            if seed is not None and not isinstance(state, dict):
                raise ValueError("timing checkpoint must contain a JSON object")
            self.judgement.configure_floor_timing(state, frozen=frozen)
            self.floor_timing_policy = True
        replay_video = getattr(args, "replay_video", None)
        if replay_video is not None and (not args.dry_run or args.inject):
            raise ValueError("recorded replay requires --dry-run without device injection")
        hold_tail_forecast = getattr(args, "hold_tail_forecast", False)
        if hold_tail_forecast and (replay_video is None or not args.dry_run or args.inject):
            raise ValueError("hold-tail forecasting requires a device-free recording replay")
        arctap_width = getattr(args, "arctap_contact_width_px", None)
        arctap_reference = getattr(args, "arctap_shadow_reference_s", None)
        arctap_bridge = getattr(args, "arctap_bridge_edge_rejections", False)
        arctap_projection = arctap_width is not None or arctap_reference is not None
        if (arctap_projection or arctap_bridge) and (
            replay_video is None or not args.dry_run or args.inject
        ):
            raise ValueError("sky-tap projection requires a device-free recording replay")
        if arctap_bridge and not arctap_projection:
            raise ValueError("sky-tap continuity requires a width or a shadow reference")
        preview_profile = getattr(args, "arc_preview_profile", None)
        preview_background = getattr(args, "arc_preview_background", None)
        if preview_profile is not None or preview_background is not None:
            if not args.dry_run or args.inject:
                raise ValueError("arc preview requires --dry-run without device injection")
            if preview_profile is None:
                raise ValueError("arc preview requires a profile when using a background")
            from flyarcaea.perception.arc_preview import ArcPreview

            self.arc_preview = ArcPreview.from_files(preview_profile, preview_background)
            self.recorder.merge_stats(arc_preview={
                "mode": "shadow",
                "profile": str(preview_profile),
                "background": None if preview_background is None else str(preview_background),
            })
        from flyarcaea.neural_runtime import open_runtime

        if args.inject and not args.dry_run:
            # Read-only, explicit -s guard.  This runs before the scrcpy session
            # so a live touch cannot start while the guest still has a network.
            guard = assert_guest_offline(
                args.adb or default_adb(),
                args.serial,
                timeout=float(getattr(args, "network_guard_timeout", 8.0)),
            )
            self.network_guard = guard.summary()
            print(
                "guest offline guard PASS: airplane on, wifi/cellular off, "
                "no default route/default network",
                flush=True,
            )
        print(
            f"loading FlyWire runtime mode={args.mode} from {args.data_dir} ...",
            flush=True,
        )
        self.runtime = open_runtime(Path(args.data_dir), mode=args.mode)
        # ContactGate always owns all eight readout channels; the controller
        # chooses how many of them it exposes to simultaneous contacts.
        self.latencies = self.runtime.calibrate(channels=8)
        arctap_observe_lead = None
        if arctap_projection:
            from .arctap_replay import ArcTapReplayFeed

            min_lead_ms = float(args.gate_ahead_ms) + max(self.latencies) + 2.0
            shadow_tracker = None
            reference_pts = None
            if arctap_reference is not None:
                from contextlib import closing
                from ..direct_vision.video import iter_rgb_frames
                from ..perception.arctap_shadow import ArcTapShadowTracker

                replay_start = float(args.replay_start)
                if not 0 <= arctap_reference < replay_start:
                    raise ValueError("Sky-tap shadow reference must precede replay start")
                with closing(iter_rgb_frames(replay_video, start_s=arctap_reference,
                                             end_s=min(arctap_reference + 0.2, replay_start))) as frames:
                    reference = next(frames, None)
                if reference is None or reference[1] >= round(replay_start * 1e9):
                    raise ValueError("No eligible recorded sky-tap shadow reference frame")
                reference_rgb, reference_pts = reference
                shadow_tracker = ArcTapShadowTracker(reference_rgb)
                arctap_observe_lead = min_lead_ms + 6.0
            self.arctap_replay = ArcTapReplayFeed(arctap_width, min_lead_ms, shadow_tracker=shadow_tracker,
                                                bridge_edge_rejections=arctap_bridge)
            self.recorder.merge_stats(arctap_replay={"contact_width_at_1280_px": arctap_width,
                                                    "shadow_reference_pts_ns": reference_pts,
                                                    "bridge_edge_rejections": arctap_bridge,
                                                    "min_gate_lead_ms": min_lead_ms,
                                                    "shadow_observe_lead_ms": arctap_observe_lead})
        print(
            "runtime ready: "
            f"{self.runtime.n_neurons} neurons, {self.runtime.n_edges} edges, "
            f"latencies {', '.join(f'{value:.1f}' for value in self.latencies)} ms",
            flush=True,
        )
        config = None
        if getattr(args, "vision_width", None):
            config = {"detector": {"processing_max_width": int(args.vision_width)}}
        self.vision = load_vision_perceiver(args.calibration, config)
        if getattr(args, "ground_readout_dir", None) is not None:
            from .ground_readout import GroundReadout

            self.ground_readout = GroundReadout(args.ground_readout_dir, args.ground_readout_mapping,
                                                args.data_dir, self.vision.calibration)
            self.recorder.merge_stats(ground_readout=self.ground_readout.status())
        detector = getattr(getattr(self.vision, "calibration", None), "detector", {})
        hold_tail_lead = None
        if hold_tail_forecast:
            from .control import HOLD_TAIL_MARGIN_MS
            from .hold_tail_replay import HoldTailReplay

            self.hold_tail_replay = HoldTailReplay(self.vision.calibration)
            hold_tail_lead = float(args.gate_ahead_ms) + max(self.latencies) + 4.0
            self.recorder.merge_stats(hold_tail_forecast={"observe_lead_ms": hold_tail_lead,
                                                        "geometry_margin_ms": HOLD_TAIL_MARGIN_MS})
        if args.inject and not args.dry_run and detector.get("floor_mode") == "lanes":
            self.blank_taps = BlankTapEvidence(detector["lane_edges_at_line"])
        self.audio = load_audio_perceiver()
        if self.audio is None:
            raise RuntimeError(
                "AudioPerceiver is not available; live run requires audio timing"
            )
        if args.inject and not args.dry_run and getattr(args, "scene_anchors", True):
            self.scene = SceneAnchors()
            print(
                "scene anchors enabled: pink judgement stripe (x0.05-0.95, y0.79-0.94); "
                "physical control requires it before/while armed",
                flush=True,
            )
        observe_lead = max(
            float(getattr(args, "observe_lead_ms", 90.0)),
            float(args.gate_ahead_ms) + max(self.latencies) + 18.0,
        )
        self.gate = NeuralGate(
            self.runtime,
            self.latencies,
            tolerance_ms=float(args.gate_tolerance_ms),
            late_policy="immediate",
            channels=int(args.channels),
        )
        self.controller = ContactController(
            self.clock,
            channels=int(args.channels),
            max_contacts=int(args.max_contacts),
            tap_hold_ms=float(args.tap_hold_ms),
            schedule_lead_ms=float(args.schedule_lead_ms),
            observe_lead_ms=observe_lead,
            arctap_observe_lead_ms=arctap_observe_lead,
            hold_tail_observe_lead_ms=hold_tail_lead,
            start_horizon_s=float(args.start_horizon_s),
            max_late_ms=float(args.max_late_ms),
            lost_grace_ms=float(args.lost_grace_ms),
            move_interval_ms=1000.0 / max(float(args.move_hz), 1.0),
            # A move cue must be observed before the runtime passes
            # target-latency.  The runtime is already gate_ahead_ms into the
            # future, so a tiny move lead would always be late.
            move_lead_ms=max(
                float(args.move_lead_ms),
                float(args.gate_ahead_ms) + max(self.latencies) + 15.0,
            ),
            bias_provider=self.judgement.bias_ms,
            floor_tap_bias_only=self.floor_timing_policy,
        )
        self.injector = TouchInjector(
            None,
            self.controller,
            enabled=bool(args.inject),
            lead_ms=float(args.schedule_lead_ms),
            max_lateness_ms=max(120.0, float(args.max_late_ms)),
            dispatch_on_readout=args.dispatch_on_readout,
        )
        self.arm = GameplayArm(
            mode=args.arm_mode,
            lost_after_ms=float(args.arm_lost_ms),
            evidence_frames=int(args.arm_evidence_frames),
            handoff_file=args.handoff_file,
            handoff_ttl_ms=float(getattr(args, "handoff_ttl_ms", 8000.0)),
        )
        if replay_video is not None:
            from .replay_transport import RecordedSession

            self._replay_pending_vision = deque()
            replay_start = float(getattr(args, "replay_start", 0.0))
            replay_end = getattr(args, "replay_end", None)
            replay_lag_ms = float(getattr(args, "replay_video_lag_ms", 80.0))
            self.session = RecordedSession(
                replay_video,
                start_s=replay_start,
                end_s=replay_end,
                speed=args.synthetic_speed,
                video_lag_ms=replay_lag_ms,
            )
            self.scene_end_ns = self.session.deadline_ns
            self.recorder.merge_stats(replay={
                "video": str(replay_video),
                "start_s": replay_start,
                "end_s": replay_end,
                "speed": args.synthetic_speed,
                "video_lag_ms": replay_lag_ms,
                "shadow_arc_down_order": "video_receipt",
            })
            print(
                f"dry-run replay {replay_video} at {args.synthetic_speed:g}x "
                f"with {replay_lag_ms:g} ms video lag",
                flush=True,
            )
        elif args.dry_run:
            from .synthetic_transport import SyntheticSession

            self.session = SyntheticSession(
                width=args.synthetic_width,
                height=args.synthetic_height,
                fps=args.fps,
                duration_s=args.synthetic_duration,
                bpm=args.synthetic_bpm,
                speed=args.synthetic_speed,
            )
            self.scene_end_ns = (
                self.session._start_wall_ns
                + int(round((args.synthetic_duration + 0.55) * 1e9 / args.synthetic_speed))
            )
            print(
                f"dry-run synthetic session {args.synthetic_width}x{args.synthetic_height} "
                f"@ {args.fps:g} fps, {args.synthetic_duration:g}s media, "
                f"speed {args.synthetic_speed:g}x; no device access",
                flush=True,
            )
        else:
            self.session = _session(
                args.serial, args.server, args, control=bool(args.inject)
            )
            info = self.session.info
            print(
                f"live scrcpy {args.serial}: {info.video_size[0]}x{info.video_size[1]} "
                f"({info.decoder}), audio {info.audio_codec} "
                f"{info.sample_rate} Hz x{info.channels}",
                flush=True,
            )
        self.injector.session = self.session
        self.tap = AudioTap(self.session.grabber)
        self.tap.install()
        if args.inject and not args.dry_run:
            # Startup check was strict/synchronous.  Refresh it in a bounded
            # worker so the injection loop never waits on ADB.
            self.network_worker = NetworkGuardWorker(
                args.adb or default_adb(),
                args.serial,
                interval_s=float(args.network_recheck_s),
                timeout=float(getattr(args, "network_guard_timeout", 8.0)),
            )
            self.network_worker.note_external_pass(time.monotonic_ns(), self.network_guard)
            training = getattr(args, "training_episode", None)
            if training is None:
                self.arm.start()
            else:
                training.ready.set()
        if self.judgement.external_gap:
            print(f"judgement: {self.judgement.external_gap}", flush=True)
        if args.vision_thread:
            self.worker = VisionWorker(self.vision)
            self.worker.start()
        self.judgement_feed.start()
        self.recorder.merge_stats(
            mode="run",
            dry_run=bool(args.dry_run),
            serial=None if args.dry_run else args.serial,
            server=None if args.dry_run else str(Path(args.server)),
            flywire_mode=args.mode,
            inject=bool(args.inject),
            dry_run_inject=False,
            audio_ablation=bool(args.audio_ablation),
            calibration=None if args.calibration is None else str(args.calibration),
            vision_width=getattr(args, "vision_width", None),
            vision_thread=bool(args.vision_thread),
            schedule_lead_ms=float(args.schedule_lead_ms),
            gate_ahead_ms=float(args.gate_ahead_ms),
            observe_lead_ms=observe_lead,
            latencies_ms=[float(value) for value in self.latencies],
            network_guard=self.network_guard,
            network_guard_worker=None
            if self.network_worker is None
            else self.network_worker.status(),
            judgement=self.judgement.summary(),
            arm_mode=args.arm_mode,
            scene_anchors=None if self.scene is None else self.scene.status(),
            session=None
            if self.session.info is None
            else {
                "video_size": self.session.info.video_size,
                "sample_rate": self.session.info.sample_rate,
                "channels": self.session.info.channels,
                "decoder": getattr(self.session.info, "decoder", None),
            },
        )

    # -------------------------------------------------------------------- loop
    def run(self) -> int:
        try:
            self.setup()
            self.exit_code = self._loop()
        except KeyboardInterrupt:
            self.interrupted = True
            self.exit_code = 130
            self.recorder.add_error("interrupted by user")
        except Exception as error:  # noqa: BLE001 - always preserve telemetry
            self.failure = f"{type(error).__name__}: {error}"
            self.exit_code = 1
            self.recorder.add_error(self.failure)
        finally:
            self._shutdown()
        return self.exit_code

    def _loop(self) -> int:
        args = self.args
        first_now = self._now()
        self.started_host_ns = first_now
        self.last_status_host_ns = first_now
        duration_s = float(args.duration)
        if duration_s <= 0 and args.dry_run and getattr(args, "replay_video", None) is None:
            duration_s = float(args.synthetic_duration) + 0.5
        self.deadline = (
            first_now + int(round(duration_s * 1e9)) if duration_s > 0 else 0
        )
        last_frame_seq = 0
        last_detections = 0
        last_targets = 0
        pending_failure = None
        while True:
            now = self._now()
            training = getattr(args, "training_episode", None)
            if training is not None and training.cancel.is_set():
                pending_failure = "training episode cancelled"
                break
            if self.deadline and now >= self.deadline:
                if training is not None and self.scene_end_ns is None:
                    pending_failure = "training round timed out before the results screen"
                break
            if self.scene_end_ns is not None and now >= self.scene_end_ns:
                break
            if not args.dry_run and (self.session.closed or not self.session.alive):
                pending_failure = "live transport stopped before duration"
                break

            try:
                self._drain_audio(now)
                frame = self.session.latest_video(max_age_ms=None if args.dry_run else args.stale_ms)
                if frame is not None and frame.sequence != last_frame_seq:
                    last_frame_seq = frame.sequence
                    self._submit_frame(frame, now)
                for result in self._vision_results():
                    self._handle_vision(result, self._send_now(now))
                    last_detections = int(getattr(result.frame, "detections", 0))
                    last_targets = len(getattr(result.frame, "targets", ()))
                if args.inject and not args.dry_run and self.arm is not None:
                    timeout_state = self.arm.check_timeout(now)
                    if timeout_state is not None:
                        self._apply_arm_state(timeout_state, now)
                # A confirmed contact can become due while handling this frame.
                # Dispatch it before another potentially long graph integration.
                if args.inject and self.injector.armed and self.injector.due(self._send_now(now)):
                    self._assert_flush_safe()
                    self._flush_gate_queue(now, last_frame_seq)
                events = []
                if not self._physical_disarmed():
                    self._schedule_observations(now)
                    events = self.gate.advance(
                        self.clock,
                        now,
                        self.controller,
                        ahead_ms=float(args.gate_ahead_ms),
                    )
                    self._assert_gate_advance_ok()
                    for event in events:
                        self.recorder.event(
                            "gate_event",
                            contact_id=event.contact_id,
                            phase=event.phase,
                            event_sim_ms=event.event_sim_ms,
                            event_host_ns=event.event_host_ns,
                            action_id=None if event.action is None else event.action.action_id,
                            audio_used=bool(event.action.audio_used) if event.action else False,
                            loop_start_host_ns=event.queued_host_ns,
                            advance_started_host_ns=event.advance_started_host_ns,
                            advance_finished_host_ns=event.advance_finished_host_ns,
                            advance_sim_from_ms=event.advance_sim_from_ms,
                            advance_sim_target_ms=event.advance_sim_target_ms,
                            integrated_steps=event.integrated_steps,
                        )
                        self.judgement.on_gated(event)
                # Hard vision/graph failures must fence a physical flush.
                self._assert_flush_safe()
                self.injector.enqueue(events, now)
                send_now = self._flush_gate_queue(now, last_frame_seq)
                if not self._physical_disarmed():
                    self.injector.enforce_release_deadline(send_now, self.controller)
                self._record_safety_events()
            except MediaRewind as error:
                pending_failure = str(error)
                break
            except Exception as error:  # noqa: BLE001 - clean up and report
                pending_failure = f"{type(error).__name__}: {error}"
                self.recorder.add_error(pending_failure)
                break

            now = self._now()
            if now - self.last_status_host_ns >= int(args.status_seconds * 1e9):
                self._status(now, last_detections, last_targets)
            if frame is None or frame.sequence == last_frame_seq:
                time.sleep(0.001)

        if pending_failure is None:
            if self.frames == 0:
                pending_failure = "no video frames processed"
            elif self.audio_blocks == 0 and not args.allow_no_audio:
                pending_failure = "no audio blocks processed"
            elif self.tap is not None:
                tap_stats = self.tap.stats()
                if (
                    tap_stats.get("missing_blocks", 0)
                    or tap_stats.get("out_of_order", 0)
                    or tap_stats.get("queue_dropped", 0)
                ):
                    pending_failure = (
                        f"ordered PCM loss: {tap_stats['missing_blocks']} missing, "
                        f"{tap_stats['out_of_order']} out of order, "
                        f"{tap_stats['queue_dropped']} queue drops"
                    )
        self.failure = pending_failure
        self.exit_code = 1 if pending_failure else 0
        return self.exit_code

    # ----------------------------------------------------------------- helpers
    def _now(self) -> int:
        if self.args.dry_run and hasattr(self.session, "now_ns"):
            return int(self.session.now_ns())
        return time.monotonic_ns()

    def _drain_audio(self, now: int) -> None:
        assert self.tap is not None and self.gate is not None
        for chunk in self.tap.drain():
            block = audio_block(chunk)
            if self.clock.rewind_detected(block.pts_ns, "audio", PTS_REWIND_MS):
                raise MediaRewind(
                    "audio media PTS rewound beyond 500 ms; terminating instead of "
                    "freezing the pre-reset brain clock"
                )
            self.clock.observe(block.pts_ns, block.recv_ns, "audio")
            perception_block = apply_audio_gain(block, float(self.args.audio_gain_db))
            try:
                result = process_audio_block(self.audio, perception_block)
            except Exception as error:  # noqa: BLE001
                self.recorder.add_error(f"audio perception failed: {error}")
                result = None
            # Freshness is measured from host receipt of the actual block, not
            # from how late the loop got around to processing a backlog.
            self.fusion.observe(result, block.pts_ns, block.recv_ns or now)
            # Saved PCM and raw energy always come from the un-gained block.
            self.recorder.write_pcm(block.raw, block.sample_rate)
            self.recorder.audio_snapshot(
                block,
                result,
                _rms_dbfs(block.pcm),
                gain_db=float(self.args.audio_gain_db),
                raw_peak_dbfs=peak_dbfs(block.raw.astype(np.float32) / 32768.0),
                perception_peak_dbfs=peak_dbfs(
                    perception_block.raw.astype(np.float32) / 32768.0
                ),
            )
            if self.args.audio_ablation and result is not None:
                self.recorder.event(
                    "audio_fusion_state",
                    pts_ns=block.pts_ns,
                    **self.fusion.latest_status(),
                )
            self.recorder.count("audio_blocks")
            self.audio_blocks += 1

    def _submit_frame(self, frame: Any, now: int) -> None:
        pts_ns = frame_pts_ns(frame)
        if self.clock.rewind_detected(pts_ns, "video", PTS_REWIND_MS):
            raise MediaRewind(
                "video media PTS rewound beyond 500 ms; terminating instead of "
                "freezing the pre-reset brain clock"
            )
        self.clock.observe(pts_ns, frame_recv_ns(frame), "video")
        recv_ns = frame_recv_ns(frame)
        rgb = frame_to_rgb(frame)
        self._inspect_capture_scene(rgb, pts_ns, recv_ns, self._send_now(now))
        ground = getattr(self, "ground_readout", None)
        if ground is not None:
            ground.set_enabled(not self._physical_disarmed())
            ground.submit(rgb, pts_ns, recv_ns)
        self.last_pts_ns = pts_ns
        self.frames += 1
        if self.worker is not None:
            submitted = self.worker.submit(rgb, pts_ns, recv_ns, frame.sequence)
            if submitted and self._replay_pending_vision is not None:
                self._replay_pending_vision.append((int(frame.sequence), recv_ns))
            return
        started = time.monotonic_ns()
        result = self.vision.process(rgb, pts_ns)
        completed = time.monotonic_ns()
        duration_ms = (completed - started) / 1e6
        self._handle_vision(
            type(
                "InlineVision",
                (),
                {
                    "job": type(
                        "Job",
                        (),
                        {
                            "rgb": rgb,
                            "pts_ns": pts_ns,
                            "recv_ns": recv_ns,
                            "sequence": frame.sequence,
                            "submitted_host_ns": started,
                        },
                    )(),
                    "frame": result,
                    "process_ms": duration_ms,
                    "completed_host_ns": completed,
                },
            )(),
            self._send_now(now),
        )

    def _inspect_capture_scene(self, rgb: Any, pts_ns: int, recv_ns: int, now: int) -> None:
        """Fence writes from the latest image, before note tracking can lag."""
        if self.scene is None or self.arm is None:
            return
        if self._captured_scene is not None and (pts_ns, recv_ns) == self._captured_scene[:2]:
            return
        scene_state = self.scene.analyze(rgb)
        capture = _CapturedScene(pts_ns, recv_ns, scene_state, time.monotonic_ns())
        self._captured_scene = capture
        if scene_state.playfield:
            return
        if self._negative_scene_pts_ns is None or pts_ns > self._negative_scene_pts_ns:
            self._negative_scene_pts_ns = pts_ns
        was_suspended = self.arm.anchor_suspended
        paused = getattr(scene_state, "paused", False)
        results = getattr(scene_state, "results", False)
        if paused or results:
            retry = getattr(self, "retry_handoff", None)
            if retry is not None:
                ready = retry.note_pause(rgb, pts_ns) if paused else retry.note_results(pts_ns)
                if ready:
                    source = "pause" if paused else "results"
                    self.recorder.event(
                        "retry_waiting", **capture.telemetry(), progress=retry.paused_position,
                        source=source,
                    )
                    print(f"Attached to {source}, waiting for manual Retry. No touch output.", flush=True)
            self.arm.note_scene(False, scene_state.pink_fraction)
            state = self.arm.veto_scene(now, "pause_overlay" if paused else "result_overlay")
        else:
            state = self.arm.update(
                SimpleNamespace(pts_ns=pts_ns), now, recv_ns, False,
                rgb=rgb, scene_state=scene_state,
            )
        self._last_scene_ok = False
        self._set_protected_frame_flags(now, recv_ns)
        if state is not None and self.injector.armed:
            self._apply_arm_state(state, now, capture=capture)
        elif self.arm.anchor_suspended and not was_suspended:
            self._suspended_capture = capture
            self.judgement_feed.clear()
            self._clear_playfield_rewards()
            self.recorder.event("scene_suspended", host_ns=now, pts_ns=pts_ns, **capture.telemetry())
        if (
            results and ((retry is not None and retry.consumed)
                         or getattr(self.args, "training_episode", None) is not None)
            and self.arm.arm_count and self.scene_end_ns is None and not self.injector.armed
        ):
            self.scene_end_ns = now + 300_000_000

    def _feed_judgement_frame(
        self, rgb: Any, pts_ns: int, recv_ns: int, now: int | None = None
    ) -> None:
        """Optional sibling frame hook, only after armed handoff gameplay.

        Called from the injection loop's cheap enqueue path; the actual callback
        runs on a bounded thread.  The guard is intentionally conservative.
        """

        if not self._hook_frame_allowed:
            return
        if now is not None and self.arm is not None and not self.arm.result_fresh(
            recv_ns, now
        ):
            return
        # Queueing is cheap; the actual hook runs on its own bounded thread.
        self.judgement_feed.submit(rgb, pts_ns, recv_ns)

    def _vision_results(self) -> list[Any]:
        if self.worker is not None:
            return self.worker.drain()
        return []

    def _handle_vision(self, result: Any, now: int) -> None:
        if self._replay_pending_vision is not None:
            now = max(now, result.job.recv_ns)
            self._order_replay_arc_downs(result.job, now)
        arctap_replay = getattr(self, "arctap_replay", None)
        if arctap_replay is not None:
            result.frame = arctap_replay.update(result.frame, result.job.rgb, self.clock.to_media_ns(now))
            if arctap_replay.latest_projections:
                self.recorder.event("arctap_projection", pts_ns=int(result.frame.pts_ns),
                                    projections=arctap_replay.latest_projections)
        self._update_arm_from_frame(
            result.frame, now, result.job.recv_ns, result.job.rgb
        )
        actions = []
        if not self._physical_disarmed():
            options = {}
            controller_frame = result.frame
            ground = getattr(self, "ground_readout", None)
            if ground is not None:
                controller_frame = ground.merge(controller_frame, self.clock.to_media_ns(now),
                                                self.recorder.event)
            hold_tail_replay = getattr(self, "hold_tail_replay", None)
            if hold_tail_replay is not None:
                lanes = {}
                for note in result.frame.notes:
                    track = self.controller.tracks.get(("note", note.track_id))
                    contact = None if track is None else track.contact
                    if (note.hold_active and not note.misses and note.lane is not None
                            and contact is not None and contact.active and not contact.released
                            and contact.is_hold and contact.up is None and contact.lane == note.lane):
                        lanes[note.track_id] = note.lane
                crossings = hold_tail_replay.update(result.job.rgb, result.frame.pts_ns, lanes)
                if crossings:
                    options["hold_tail_crossings"] = crossings
                    self.recorder.event("hold_tail_forecast", pts_ns=result.frame.pts_ns, crossings=crossings,
                                        controller_media_ns=self.clock.to_media_ns(now))
            if self.arc_preview is None:
                actions = self.controller.update(controller_frame, self.fusion, now, use_audio=True, **options)
            else:
                from .arc_preview import make_arc_preview_frame

                preview_frame = make_arc_preview_frame(
                    self.arc_preview, result.job.rgb, result.job.pts_ns
                )
                self.recorder.count("arc_preview_frames")
                self.recorder.count("arc_preview_candidates", len(preview_frame.candidates))
                actions = self.controller.update(
                    controller_frame, self.fusion, now, use_audio=True, arc_preview=preview_frame, **options
                )
        self._observe_blank_taps(result.frame)
        self._observe_arc_releases(result.frame)
        self._record_vision(result, actions)
        self._maybe_screenshot(result)
        self._feed_judgement_frame(
            result.job.rgb, result.job.pts_ns, result.job.recv_ns, now
        )

    def _order_replay_arc_downs(self, job: Any, now: int) -> None:
        """Apply archived vision in receipt order relative to queued arc DOWNs."""

        pending = self._replay_pending_vision
        assert pending is not None
        # The worker can coalesce frames. If an earlier submitted frame is still
        # unresolved, keep it as the fence until this newer result is applied.
        before_ns = min(job.recv_ns, pending[0][1]) if pending else job.recv_ns
        self._assert_flush_safe()
        if not self._physical_disarmed():
            self._record_sent(self.injector.flush(
                now, shadow_arc_down_before_ns=before_ns, shadow_arc_downs_only=True,
            ))
        while pending and pending[0][0] <= job.sequence:
            pending.popleft()

    def _clear_playfield_rewards(self) -> None:
        if self.arc_releases is not None:
            self.arc_releases.clear()
        if self.blank_taps is not None:
            self.blank_taps.clear()
            self.judgement.cancel_blank_tap_candidates()

    def _observe_blank_taps(self, frame: Any) -> None:
        if self.blank_taps is None:
            return
        if not self._hook_frame_allowed:
            self.blank_taps.clear()
            return
        for tap in self.blank_taps.observe(frame):
            if self.judgement.mark_blank_tap_candidate(tap.contact_id, tap.sent_host_ns):
                self.recorder.event(
                    "blank_tap_candidate", contact_id=tap.contact_id,
                    sent_host_ns=tap.sent_host_ns, pts_ns=tap.pts_ns, lane=tap.lane,
                )

    def _observe_arc_releases(self, frame: Any) -> None:
        if self.arc_releases is None:
            return
        if not self._hook_frame_allowed:
            self.arc_releases.clear()
            return
        for release in self.arc_releases.observe(frame):
            if self.judgement.mark_early_arc_release(release.contact_id, release.sent_host_ns):
                self.recorder.event(
                    "early_arc_release", contact_id=release.contact_id,
                    sent_host_ns=release.sent_host_ns, pts_ns=release.pts_ns,
                    track_id=release.track_id, arc_color=release.color,
                )

    def _update_arm_from_frame(
        self,
        frame: Any,
        now: int,
        recv_ns: int | None = None,
        rgb: Any = None,
    ) -> None:
        if not self.args.inject or self.args.dry_run or self.arm is None:
            self._hook_frame_allowed = False
            self._screenshots_allowed = bool(self.args.dry_run)
            return
        scene_ok = None
        scene_state = None
        pts_ns = int(frame.pts_ns)
        if self.arm.explicit_scene_veto(frame):
            self._last_scene_ok = False
            self.arm.note_scene(False)
            state = self.arm.veto_scene(now, "scene_anchor_lost")
            self._set_protected_frame_flags(now, recv_ns)
            if self.injector.armed:
                self._apply_arm_state(state, now)
            return
        captured = self._captured_scene
        if (
            (captured is not None and not captured[2].playfield)
            or (self._negative_scene_pts_ns is not None and pts_ns <= self._negative_scene_pts_ns)
        ):
            # A delayed pre-occlusion result cannot resume control or expose
            # its image after newer capture evidence fenced output.
            self._hook_frame_allowed = self._screenshots_allowed = False
            return
        if self.scene is not None and rgb is not None:
            scene_state = captured[2] if captured and captured[0] == pts_ns else self.scene.analyze(rgb)
            scene_ok = scene_state.playfield
        self._last_scene_ok = scene_ok
        training = getattr(self.args, "training_episode", None)
        if (training is not None and scene_ok and self.arm.result_fresh(recv_ns, now)
                and training.take_start()):
            self.arm.request_handoff("training_chart_start", now)
            self.recorder.event("training_handoff", host_ns=now, pts_ns=pts_ns)
        retry = getattr(self, "retry_handoff", None)
        if (
            retry is not None and scene_ok is True and not self.arm.armed
            and not self.arm.handoff_granted and self.arm.result_fresh(recv_ns, now)
            and retry.take_if_restarted(rgb, pts_ns)
        ):
            self.arm.request_handoff("manual_retry", now)
            self.recorder.event("retry_handoff", host_ns=now, pts_ns=pts_ns)
        was_suspended = self.arm.anchor_suspended
        state = self.arm.update(
            frame, now, recv_ns, scene_ok, rgb=rgb, scene_state=scene_state
        )
        if state is not None:
            if state.armed or self.arm.armed or self.injector.armed:
                self._apply_arm_state(state, now)
            elif state.reason == "authorization_expired":
                self.recorder.event("authorization_expired", host_ns=int(now))
        if was_suspended and self.arm.touch_ready:
            self._resume_after_anchor_gap(now, frame)
        self._set_protected_frame_flags(now, recv_ns)

    def _resume_after_anchor_gap(self, now: int, frame: Any) -> None:
        self._poll_network_guard(now)
        previous_contacts = len(self.injector.active)
        keep = self._compatible_scene_contacts(frame, now)
        recovery = self.injector.recover_scene_contacts(keep)
        if recovery.fallback:
            state = self.arm.veto_scene(now, "scene_recovery_transport")
            self._apply_arm_state(state, now, capture=self._captured_scene)
            return
        self.controller.recover_scene_lifecycle(recovery.kept_ids)
        self.gate.reset_at(self.clock, now)
        self._suspended_capture = None
        self.recorder.event(
            "scene_resumed", host_ns=now, pts_ns=int(frame.pts_ns),
            previous_contacts=previous_contacts, recovery="retain_confirmed_contacts",
            kept_contact_ids=recovery.kept_ids, released_contact_ids=recovery.released_ids,
            released_contact_count=recovery.released_count, release_fallback=recovery.fallback,
        )

    def _compatible_scene_contacts(self, frame: Any, now: int) -> set[int]:
        if not self.injector.active:
            return set()
        notes = {note.track_id: note for note in getattr(frame, "notes", ())}
        arcs = {arc.track_id: arc for arc in getattr(frame, "arcs", ())}
        playable = {
            target.track_id: target for target in getattr(frame, "targets", ())
            if target.kind == "arc" and target.eta_s is not None and 0.0 <= target.eta_s <= 0.060
        }
        kept: set[int] = set()
        for contact_id in self.injector.active:
            contact = self.controller.contacts.get(contact_id)
            point = self.injector.last_physical_point(contact_id)
            track_key = getattr(contact, "track_key", None)
            if track_key is None or point is None or contact.up is not None:
                continue
            family, track_id = track_key
            if family == "note" and contact.is_hold:
                note = notes.get(track_id)
                if (
                    note is not None and note.hold_active and note.misses == 0
                    and note.lane == contact.lane and note.contact_xy is not None
                    and math.dist(point[:2], note.contact_xy) <= 0.045
                ):
                    kept.add(contact_id)
            elif family == "arc":
                arc, target = arcs.get(track_id), playable.get(track_id)
                track = self.controller.tracks.get(track_key)
                if arc is not None and target is not None and track is not None and arc.misses == 0:
                    limit = arc_move_limit(now - point[2], recovering=True)
                    if track.color == target.color and math.dist(point[:2], target.target_xy) <= limit:
                        kept.add(contact_id)
        return kept

    def _set_protected_frame_flags(self, now: int, recv_ns: int | None = None) -> None:
        # Frames and screenshots are only exposed after manual handoff AND
        # visible, fresh gameplay.  This prevents pregame/account/selection
        # capture and prevents delayed results from renewing authorization.
        allowed = bool(
            self.args.inject
            and not self.args.dry_run
            and self.arm is not None
            and self.arm.touch_ready
            and self.arm.handoff_count > 0
            and self.arm.gameplay_visible(now)
            and self.arm.result_fresh(recv_ns, now)
            and self._last_scene_ok is True
            and not self._physical_disarmed()
        )
        self._hook_frame_allowed = allowed
        self._screenshots_allowed = bool(self.args.dry_run) or allowed

    def _record_vision(self, result: Any, actions: list[Any]) -> None:
        frame = result.frame
        self.recorder.vision_process_ms.append(float(result.process_ms))
        self.recorder.track_snapshot(
            pts_ns=int(frame.pts_ns),
            time_s=float(getattr(frame, "time_s", 0.0)),
            notes=tuple(getattr(frame, "notes", ())),
            arcs=tuple(getattr(frame, "arcs", ())),
            targets=tuple(getattr(frame, "targets", ())),
            detections=int(getattr(frame, "detections", 0)),
            dropped=int(getattr(frame, "dropped_detections", 0)),
            processing_shape=tuple(getattr(frame, "processing_shape", (0, 0))),
            vanished=tuple(getattr(frame, "vanished", ())),
        )
        self.recorder.event(
            "vision_timing",
            pts_ns=int(frame.pts_ns),
            sequence=int(result.job.sequence),
            process_ms=round(float(result.process_ms), 2),
            recv_ns=int(result.job.recv_ns),
            submitted_host_ns=int(result.job.submitted_host_ns),
            completed_host_ns=int(result.completed_host_ns),
            frame_age_ms=round((time.monotonic_ns() - result.job.submitted_host_ns) / 1e6, 2)
            if not self.args.dry_run
            else None,
        )
        self.recorder.count("video_frames")
        self.recorder.count("detections", int(getattr(frame, "detections", 0)))
        self.recorder.count("targets", len(getattr(frame, "targets", ())))
        self.recorder.event(
            "scene",
            pts_ns=int(frame.pts_ns),
            scene_ok=self._last_scene_ok,
        )
        for action in actions:
            forecast = getattr(action, "arc_preview", None)
            if forecast is not None:
                self.recorder.count("arc_preview_action_observations")
                if forecast.get("predicted_xy") is not None:
                    self.recorder.count("arc_preview_forecasts")
            self.recorder.event(
                "action",
                action_id=action.action_id,
                contact_id=action.contact_id,
                channel=action.channel,
                phase=action.phase,
                target_kind=action.kind,
                track_key=action.track_key,
                arc_color=action.arc_color,
                x=action.x,
                y=action.y,
                target_media_ns=action.target_media_ns,
                target_host_ns=action.target_host_ns,
                send_host_ns=action.send_host_ns,
                reason=action.reason,
                **(self.ground_readout.provenance(action.track_key)
                   if getattr(self, "ground_readout", None) is not None else {}),
                audio_used=action.audio_used,
                audio_delta_ms=round(action.audio_delta_ms, 3),
                audio_age_ms=action.audio_age_ms,
                fusion_source=action.fusion_source,
                fusion_reason=action.fusion_reason,
                vision_media_ns=action.vision_media_ns,
                vision_minus_audio_ms=round(
                    (action.vision_media_ns - action.target_media_ns) / 1e6, 3
                )
                if action.vision_media_ns is not None
                else None,
                **({"arc_preview": forecast} if forecast is not None else {}),
            )
            if self.args.audio_ablation and action.audio_used:
                self.recorder.audio_ablation_ms.append(action.audio_delta_ms)
            self.judgement.on_action(action)

    def _apply_arm_state(
        self, state: Any, now: int, *, capture: _CapturedScene | None = None
    ) -> None:
        if self.injector is None or self.gate is None or self.controller is None:
            return
        if state.armed:
            if self.injector.armed:
                return
            # Re-assert the offline guest at the exact moment control is armed;
            # a network that returned during setup must not receive touches.
            self._strict_network_guard(now)
            if self.network_worker is not None:
                self.network_worker.start()
            # Start a fresh lifecycle at the moment the moving field is
            # confirmed.  Stale pre-arm targets cannot become touches, and the
            # incremental runtime is reset/fast-forwarded so carry-over cues
            # from a previous arm cannot reproduce under this one.
            self.controller.reset_lifecycle("gameplay_arm")
            self.gate.reset_at(self.clock, now)
            self.injector.set_armed(True, now, state.reason)
            self.recorder.event(
                "arm",
                reason=state.reason,
                host_ns=int(now),
                evidence_frames=int(state.evidence_frames),
                scene_ok=getattr(state, "scene_ok", None),
                pink_fraction=getattr(state, "pink_fraction", None),
                motion_mean_abs=getattr(state, "motion_mean_abs", None),
                motion_changed_fraction=getattr(state, "motion_changed_fraction", None),
                decline_reason=getattr(state, "decline_reason", None),
            )
            print(f"ARMED for gameplay injection ({state.reason})", flush=True)
        else:
            # For a timeout during a fenced gap, retain the frame that first
            # suspended touches even if more frames have arrived since then.
            if state.reason == "scene_anchor_timeout":
                capture = getattr(self, "_suspended_capture", None) or capture
            self._suspended_capture = None
            touch = getattr(getattr(self.injector, "session", None), "touch", None)
            active = getattr(touch, "active", None)
            active_before = None if active is None else set(active)
            released_before = self.injector.counts.get("released", 0)
            self.injector.set_armed(False, now, state.reason)
            if getattr(self, "ground_readout", None) is not None:
                self.ground_readout.set_enabled(False)
            release_completed_host_ns = time.monotonic_ns()
            active_after = getattr(touch, "active", None)
            released_ids = (
                None if active_before is None or active_after is None
                else sorted(active_before.difference(active_after))
            )
            released_count = self.injector.counts.get("released", 0) - released_before
            self.gate.reset()
            self.controller.reset_lifecycle("gameplay_lost")
            self._hook_frame_allowed = False
            self._screenshots_allowed = bool(self.args.dry_run)
            self.judgement_feed.clear()
            self._clear_playfield_rewards()
            self.recorder.event(
                "disarm",
                reason=state.reason,
                host_ns=int(now),
                scene_ok=getattr(state, "scene_ok", None),
                pink_fraction=getattr(state, "pink_fraction", None),
                motion_mean_abs=getattr(state, "motion_mean_abs", None),
                motion_changed_fraction=getattr(state, "motion_changed_fraction", None),
                decline_reason=getattr(state, "decline_reason", None),
                released_contact_ids=released_ids,
                released_contact_count=released_count,
                release_completed_host_ns=release_completed_host_ns,
                **(capture.telemetry() if capture is not None else {}),
            )
            print(
                f"DISARMED ({state.reason}); active contacts released",
                flush=True,
            )

    def _strict_network_guard(self, now: int) -> None:
        if not self.args.inject or self.args.dry_run:
            return
        guard = assert_guest_offline(
            self.args.adb or default_adb(),
            self.args.serial,
            timeout=float(getattr(self.args, "network_guard_timeout", 8.0)),
        )
        self.network_guard = guard.summary()
        self.recorder.count("network_guard_strict_pass")
        self.recorder.event("network_guard", **guard.summary())
        if self.network_worker is not None:
            self.network_worker.note_external_pass(now, guard.summary())

    def _poll_network_guard(self, now: int) -> None:
        if self.network_worker is None:
            return
        state = self.network_worker.poll(now)
        if state == "failure":
            raise NetworkGuardError(
                f"periodic offline guard failed: {self.network_worker.status().get('failure')}"
            )
        if state == "expired":
            raise NetworkGuardError(
                "periodic offline guard state expired; refusing further live injection"
            )
        if state == "ok":
            status = self.network_worker.status()
            if status.get("last_result") is not None:
                self.network_guard = status["last_result"]

    def _maybe_screenshot(self, result: Any) -> None:
        if not self._screenshots_allowed:
            return
        self.recorder.maybe_screenshot(
            result.job.rgb,
            pts_ns=int(result.frame.pts_ns),
            frame_index=int(result.job.sequence),
            detections=int(getattr(result.frame, "detections", 0)),
            force=self.recorder.counts.get("video_frames", 0) == 0,
        )

    def _schedule_observations(self, now: int) -> None:
        for action in self.controller.observe_due(now):
            ok = self.gate.observe_action(action, self.clock)
            if not ok:
                self.controller.mark_action_missed(action, "observation_failed")
                self.recorder.event(
                    "observation_failed",
                    action_id=action.action_id,
                    contact_id=action.contact_id,
                    phase=action.phase,
                )
                continue
            self.recorder.event(
                "observation",
                action_id=action.action_id,
                contact_id=action.contact_id,
                channel=action.channel,
                phase=action.phase,
                sim_ms=action.gate_t_ms,
                target_host_ns=action.target_host_ns,
                observed_late_ms=action.observed_late_ms,
                x=action.x,
                y=action.y,
                **({"hold_tail_source_pts_ns": action.hold_tail_source_pts_ns,
                    "target_media_ns": action.target_media_ns,
                    "hold_tail_crossing_ns": action.vision_media_ns}
                   if action.hold_tail_source_pts_ns is not None else {}),
            )

    def _record_sent(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            ground = getattr(self, "ground_readout", None)
            if ground is not None:
                record.update(ground.provenance(record.get("track_key")))
            self.recorder.deadline_errors_ms.append(float(record["event_error_ms"]))
            if float(record["event_error_ms"]) > 0:
                if record.get("shadow"):
                    self.recorder.shadow_deadline_misses += 1
                else:
                    self.recorder.deadline_misses += 1
            self.recorder.gate_to_injection_ms.append(float(record["event_error_ms"]))
            if not record.get("shadow"):
                self.recorder.injection_calls_ms.append(float(record["call_ms"]))
                if record["phase"] == "down" and "readout_to_send_ms" in record:
                    self.recorder.down_readout_to_send_ms.append(record["readout_to_send_ms"])
            self.recorder.schedule_errors_ms.append(float(record["scheduled_error_ms"]))
            self.recorder.event(
                "shadow_injection" if record.get("shadow") else "injection", **record
            )
            if not record.get("shadow"):
                # Rewards/judgement must use emitted touch PTS/coords, never a
                # shadow prediction or scheduled timing.
                self.judgement.on_injected(record)
                if self.blank_taps is not None and self._hook_frame_allowed:
                    self.blank_taps.consider(record, self.clock)
                self._consider_arc_release(record)

    def _consider_arc_release(self, record: dict[str, Any]) -> None:
        if (self.arc_releases is None or not self._hook_frame_allowed
                or record.get("phase") != "up" or record.get("target_kind") != "arc"):
            return
        decision = self.arc_releases.consider(record, self.clock)
        self.recorder.event(
            "arc_release_evidence", decision=decision, contact_id=record.get("contact_id"),
            action_id=record.get("action_id"), sent_host_ns=record.get("sent_host_ns"),
            track_key=record.get("track_key"), arc_color=record.get("arc_color"),
        )

    def _record_safety_events(self) -> None:
        events = self.injector.safety_events
        for event in events[self.safety_seen :]:
            self.recorder.event("safety_release", **event)
            if (
                self.arc_releases is not None and self._hook_frame_allowed
                and event.get("release_mode") == "pointer"
                and event.get("target_kind") == "arc"
            ):
                self.judgement.on_injected(event)
                self._consider_arc_release(event)
        self.safety_seen = len(events)

    def _physical_disarmed(self) -> bool:
        return bool(
            self.args.inject
            and not self.args.dry_run
            and (
                self.injector is None
                or not self.injector.armed
                or self.arm is None
                or not self.arm.touch_ready
                or self._captured_scene is None
                or not self._captured_scene[2].playfield
            )
        )

    def _check_physical_scene_at_send(self, now: int, *, has_video: bool) -> None:
        state = self.arm.check_timeout(now)
        captured = self._captured_scene
        if state is None and (
            not has_video or captured is None or not self.arm.result_fresh(captured[1], now)
        ):
            state = self.arm.veto_scene(now, "capture_scene_stale")
        if state is not None:
            evidence = captured if state.reason == "capture_scene_stale" else None
            self._apply_arm_state(state, now, capture=evidence)

    def _send_now(self, loop_now: int) -> int:
        # Synthetic timing must stay on the virtual session clock; physical
        # writes use a fresh real monotonic deadline after graph/vision work.
        return int(loop_now) if self.args.dry_run else time.monotonic_ns()

    def _assert_gate_advance_ok(self) -> None:
        self._maybe_fail_gate()

    def _flush_gate_queue(self, now: int, last_frame_seq: int) -> int:
        send_now = self._send_now(now)
        if (
            self.args.inject
            and not self.args.dry_run
            and self.injector.armed
        ):
            # Fail closed before any physical write: zero I/O with ADB
            # in this check (worker cache/expiry only).
            self._poll_network_guard(send_now)
            # A decoded frame can arrive during graph advance. Inspect
            # it before flushing timings derived from older frames.
            latest = self.session.latest_video(max_age_ms=self.args.stale_ms)
            if latest is not None and latest.sequence != last_frame_seq:
                self._inspect_capture_scene(
                    frame_to_rgb(latest), frame_pts_ns(latest), frame_recv_ns(latest),
                    self._send_now(now),
                )
            send_now = self._send_now(now)
            self._check_physical_scene_at_send(send_now, has_video=latest is not None)
        if not self._physical_disarmed():
            pending_vision = self._replay_pending_vision
            if pending_vision:
                self._record_sent(self.injector.flush(
                    send_now, shadow_arc_down_before_ns=pending_vision[0][1],
                ))
            else:
                self._record_sent(self.injector.flush(send_now))
        return send_now

    def _assert_flush_safe(self) -> None:
        if self.worker is not None and self.worker.errors:
            raise RuntimeError(f"vision worker failed: {self.worker.errors[-1]}")
        if getattr(self, "ground_readout", None) is not None:
            self.ground_readout.poll()
        # Re-check after graph advance and before any physical flush.
        self._maybe_fail_gate()

    def _fence_and_release(self) -> str | None:
        """Release/fence physical touches before any worker joins."""

        self._stopping = True
        if self.injector is not None:
            self.injector.set_armed(False, time.monotonic_ns(), "shutdown")
            self.injector.release_all("shutdown")
            # Fence after release so no later flush can write.
            self.injector.enabled = False
        if self.arm is not None:
            self.arm.force_disarm(time.monotonic_ns(), "shutdown")
        if self.session is not None:
            try:
                if self.session.touch is not None:
                    self.session.touch.release_all()
            except Exception as error:
                return f"final UP batch: {error}"
        return None

    def _maybe_fail_gate(self) -> None:
        if self.gate is None:
            return
        hard = [error for error in self.gate.errors if "runtime advance failed" in error]
        if hard:
            raise RuntimeError(hard[-1])

    def _status(self, now: int, detections: int, targets: int) -> None:
        elapsed = (now - self.last_status_host_ns) / 1e9
        fps = (self.frames - self.last_status_frames) / max(elapsed, 1e-6)
        audio_fps = (self.audio_blocks - self.last_status_audio) / max(elapsed, 1e-6)
        self.last_status_host_ns = now
        self.last_status_frames = self.frames
        self.last_status_audio = self.audio_blocks
        snap = self.clock.snapshot()
        controller = self.controller.status()
        gate = self.gate.status()
        injector = self.injector.status()
        training = getattr(self.args, "training_episode", None)
        if training is not None:
            training.progress = {
                "sampled_host_ns": now, "frames": self.frames, "armed": self.arm.armed,
                "arm_count": self.arm.arm_count,
                "injected": injector["counts"].get("injected", 0),
                "active_contacts": len(self.injector.active),
                "deadline_misses": self.recorder.deadline_misses,
                "timing_state": self.judgement.floor_timing_state() if self.floor_timing_policy else None,
            }
        worker = self.worker.status() if self.worker is not None else None
        arm = "n/a" if self.arm is None or not self.args.inject else ("ARMED" if self.arm.armed else "waiting")
        print(
            f"[{(now - self.started_host_ns) / 1e9:7.1f}s] "
            f"video {fps:5.1f} fps det {detections:2d} targets {targets:2d} "
            f"| audio {audio_fps:4.1f} blk/s {self.fusion.latest_status()['rms_dbfs']:6.1f} dB "
            f"| arm {arm} contacts {controller['open_contacts']}/{self.args.max_contacts} "
            f"pending {gate['pending']} queue {injector['queue']} "
            f"| inject {injector['counts'].get('injected', 0)} "
            f"late {self.recorder.deadline_misses} "
            f"| clock v={snap.video_offset_ns} a={snap.audio_offset_ns} "
            f"| vision {None if worker is None else worker['process_ms_mean']} ms",
            flush=True,
        )

    def _shutdown(self) -> None:
        # Fence and release first: never wait on worker joins with a physical
        # touch still down.
        final_release_error = self._fence_and_release()
        if getattr(self, "ground_readout", None) is not None:
            try:
                self.ground_readout.stop()
            except Exception as error:
                self.recorder.add_error(f"ground readout stopped with error: {error}")
                self.failure = self.failure or str(error)
                self.exit_code = self.exit_code or 1
            self.recorder.merge_stats(ground_readout=self.ground_readout.status())
        if self.network_worker is not None:
            self.network_worker.stop()
        if self.judgement_feed is not None:
            self.judgement_feed.stop()
        if self.worker is not None:
            self.worker.stop()
        if self.tap is not None:
            self.tap.uninstall()
        if self.arm is not None:
            self.arm.stop()
        if self.session is not None:
            try:
                self.session.close()
            except Exception as error:  # noqa: BLE001
                self.recorder.add_error(f"session close failed: {error}")
        stats = None
        if self.session is not None:
            try:
                stats = self.session.stats()
            except Exception:
                stats = None
        release_write_error = (final_release_error
                               or getattr(self.injector, "release_write_error", None)
                               or getattr(self.session, "release_write_error", None))
        if release_write_error:
            message = f"scrcpy UP write failed: {release_write_error}"
            self.failure = f"{self.failure}. {message}" if self.failure else message
            self.exit_code = self.exit_code or 1
            self.recorder.add_error(message)
        self.recorder.merge_stats(release_write_error=release_write_error)
        if self.floor_timing_policy:
            state = self.judgement.floor_timing_state()
            self.recorder.merge_stats(timing_state=state)
            out = getattr(self.args, "timing_state_out", None)
            if out is not None and self.exit_code == 0:
                try:
                    _save_timing_state(out, state)
                except OSError as error:
                    self.failure = f"could not save timing checkpoint: {error}"
                    self.exit_code = 1
                    self.recorder.add_error(self.failure)
        controller_status = None if self.controller is None else self.controller.status()
        gate_status = None if self.gate is None else self.gate.status()
        injector_status = None if self.injector is None else self.injector.status()
        stage_counts: dict[str, int] = {}
        for source in (
            {} if controller_status is None else controller_status.get("counts", {}),
            {} if gate_status is None else gate_status.get("counts", {}),
            {} if injector_status is None else injector_status.get("counts", {}),
        ):
            for key, value in source.items():
                if isinstance(value, int):
                    stage_counts[str(key)] = int(value)
        self.recorder.merge_stats(
            network_guard=self.network_guard,
            network_guard_worker=(
                None if self.network_worker is None else self.network_worker.status()
            ),
            transport=None
            if stats is None
            else {
                "video_frames": getattr(stats, "video_frames", None),
                "video_dropped": getattr(stats, "video_dropped", None),
                "video_stale": getattr(stats, "video_stale", None),
                "video_decode_errors": getattr(stats, "video_decode_errors", None),
                "audio_chunks": getattr(stats, "audio_chunks", None),
                "audio_latest_slot_overwrites": getattr(stats, "audio_dropped", None),
                "audio_errors": getattr(stats, "audio_errors", None),
                "audio_error": getattr(stats, "audio_error", None),
                "video_error": getattr(stats, "video_error", None),
            },
            audio_tap=None if self.tap is None else self.tap.stats(),
            controller=controller_status,
            gate=gate_status,
            injector=injector_status,
            stage_counts=stage_counts,
            gameplay_arm=None if self.arm is None else self.arm.status(),
            judgement=self.judgement.summary(),
            judgement_frame_feed=self.judgement_feed.status(),
            vision_worker=None if self.worker is None else self.worker.status(),
            fusion=self.fusion.latest_status(),
            clock=_clock_summary(self.clock),
            failure=self.failure,
            interrupted=self.interrupted,
            exit_code=self.exit_code,
            frames=self.frames,
            audio_blocks=self.audio_blocks,
            last_pts_ns=self.last_pts_ns,
        )
        summary = self.recorder.close()
        controller_counts = (
            {} if self.controller is None else self.controller.status()["counts"]
        )
        gate_counts = {} if self.gate is None else self.gate.status()["counts"]
        injector_counts = (
            {} if self.injector is None else self.injector.status()["counts"]
        )
        print(f"Run summary: {self.recorder.summary_path}")
        print(
            f"frames={summary['counts'].get('video_frames', 0)} "
            f"audio_blocks={summary['counts'].get('audio_blocks', 0)} "
            f"actions={controller_counts.get('actions_scheduled', 0)} "
            f"down={controller_counts.get('actions_down', 0)} "
            f"moves={controller_counts.get('actions_move', 0)} "
            f"up={controller_counts.get('actions_up', 0)} "
            f"gated={gate_counts.get('gated', 0)} "
            f"injected={injector_counts.get('injected', 0)} "
            f"would_inject={injector_counts.get('would_inject', 0)} "
            f"deadline_misses={summary.get('deadline_misses')} "
            f"shadow_late={summary.get('shadow_deadline_misses')}"
        )
        if self.failure:
            print(f"RUN FAILED: {self.failure}")
        elif not self.args.inject:
            print("observe-only run: no Android control was sent (use --inject to enable)")
        elif self.args.dry_run:
            print("dry-run: synthetic source, no device control")


def _save_timing_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            json.dump(state, stream, allow_nan=False, indent=2)
            stream.write("\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _rms_dbfs(mono: np.ndarray) -> float:
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return round(20.0 * math.log10(max(rms, 1e-8)), 2)


def _clock_summary(clock: MediaClock) -> dict[str, Any]:
    snap = clock.snapshot()
    return {
        "offset_ns": snap.offset_ns,
        "media_epoch_ns": snap.media_epoch_ns,
        "epoch_host_ns": snap.epoch_host_ns,
        "observations": snap.observations,
        "video_anchors": snap.video_anchors,
        "audio_anchors": snap.audio_anchors,
        "av_offset_skew_ns": snap.av_offset_skew_ns,
        "pts_resets": snap.pts_resets,
        "jitter_ns": snap.jitter_ns,
        "rewinds": clock.rewinds,
    }


def run_realtime(args: Any) -> int:
    return RealtimeRunner(args).run()

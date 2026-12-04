"""Gameplay-only arming for live injection.

For physical ``--inject`` the mode is always ``both``: one consumed explicit
human handoff (Enter or a newer handoff marker) **and** fresh sustained in-play
field evidence.  Neither alone can arm.  Loss, pause/results, authorization
expiry, or any disarm clears authorization and requires a new handoff.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from .progress import SongProgress, song_progress_position


ARM_MODES = ("evidence", "handoff", "both")
PROGRESS_RETENTION_NS = 1_150_000_000
ANCHOR_GAP_NS = 180_000_000


@dataclass(frozen=True, slots=True)
class ArmState:
    armed: bool
    reason: str
    host_ns: int
    evidence_frames: int
    scene_ok: bool | None = None
    pink_fraction: float | None = None
    motion_mean_abs: float | None = None
    motion_changed_fraction: float | None = None
    decline_reason: str | None = None


class HandoffListener:
    """Read one-shot Enter handoffs on a TTY in a daemon thread."""

    def __init__(self) -> None:
        self._events: queue.Queue[str] = queue.Queue(maxsize=8)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started = False

    def start(self) -> bool:
        if self._started:
            return True
        try:
            is_tty = bool(sys.stdin and sys.stdin.isatty())
        except Exception:
            is_tty = False
        if not is_tty:
            return False
        self._started = True
        self._thread = threading.Thread(target=self._run, name="realtime-handoff", daemon=True)
        self._thread.start()
        return True

    def consume(self) -> bool:
        try:
            self._events.get_nowait()
            return True
        except queue.Empty:
            return False

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                line = sys.stdin.readline()
                if not line:
                    return
                if line.strip() == "":
                    try:
                        self._events.put_nowait("enter")
                    except queue.Full:
                        # Keep only a bounded number of unconsumed handoffs.
                        pass
        except Exception:
            return


class GameplayArm:
    """Arm injection only on consumed handoff plus sustained moving play."""

    def __init__(
        self,
        mode: str = "both",
        *,
        lost_after_ms: float = 650.0,
        evidence_frames: int = 4,
        rearm_hold_ms: float = 900.0,
        handoff_file: str | Path | None = None,
        handoff_ttl_ms: float = 8000.0,
        max_result_age_ms: float = 250.0,
        scene_veto_frames: int = 8,
        motion_min_mean_abs: float = 0.8,
        motion_min_changed_fraction: float = 0.004,
        motion_max_gap_ms: float = 250.0,
        motion_max_age_ms: float = 350.0,
    ) -> None:
        if mode not in ARM_MODES:
            raise ValueError(f"arm mode must be one of {ARM_MODES}")
        self.mode = mode
        self.lost_after_ns = int(lost_after_ms * 1e6)
        self.evidence_frames = max(1, int(evidence_frames))
        self.rearm_hold_ns = int(rearm_hold_ms * 1e6)
        self.handoff_ttl_ns = int(handoff_ttl_ms * 1e6)
        self.max_result_age_ns = int(max_result_age_ms * 1e6)
        self.scene_veto_frames = max(1, int(scene_veto_frames))
        self.motion_min_mean_abs = float(motion_min_mean_abs)
        self.motion_min_changed_fraction = float(motion_min_changed_fraction)
        self.motion_max_gap_ns = int(motion_max_gap_ms * 1e6)
        self.motion_max_age_ns = int(motion_max_age_ms * 1e6)
        self.handoff_file = None if handoff_file is None else Path(handoff_file)
        self.listener = HandoffListener()
        self.listener_available = False
        self.armed = False
        self.reason = "waiting"
        self.handoff_granted = False
        self.handoff_host_ns = 0
        self._evidence_count = 0
        self._no_evidence_frames = 0
        self._track_positions: dict[tuple[str, int], tuple[float, float, int]] = {}
        self._floor_matches: dict[int, tuple[float, float, int, int]] = {}
        self._song_progress = SongProgress()
        self._last_progress_advance_ns: int | None = None
        self._anchor_gap_since_ns: int | None = None
        self._last_evidence_ns = 0
        self._last_retention_ns = 0
        self._last_frame_ns = 0
        self._last_scene_ok: bool | None = None
        self._last_pink_fraction: float | None = None
        self._last_motion: dict[str, Any] = {}
        self._motion_previous: tuple[int, int, np.ndarray] | None = None
        self._disarmed_host_ns = 0
        self._last_marker_mtime_ns: int | None = None
        if self.handoff_file is not None:
            try:
                # A file that already existed at process start is stale; only a
                # newer marker (created/touched after start) is a handoff.
                self._last_marker_mtime_ns = (
                    self.handoff_file.stat().st_mtime_ns
                    if self.handoff_file.exists()
                    else None
                )
            except OSError:
                self._last_marker_mtime_ns = None
        self.arm_count = 0
        self.loss_count = 0
        self.handoff_count = 0
        self.handoff_ignored_count = 0
        self.handoff_discarded_count = 0
        self.auto_arm_count = 0
        self.expired_count = 0
        self.evidence_observations = 0
        self.loss_events: list[dict[str, Any]] = []

    def start(self) -> None:
        if self.mode in ("handoff", "both"):
            self.listener_available = self.listener.start()
            if self.listener_available:
                print(
                    "gameplay arm: after the two real Start taps and once the note field is "
                    "moving, press Enter. Injection needs BOTH that handoff and sustained "
                    "field evidence; a pause/loss requires a new handoff.",
                    flush=True,
                )
            elif self.handoff_file is not None:
                print(
                    f"gameplay arm: create/touch {self.handoff_file} after the two real Start "
                    "taps; injection still also requires sustained field evidence",
                    flush=True,
                )
            else:
                print(
                    "gameplay arm: no TTY and no handoff file; physical injection cannot arm",
                    flush=True,
                )

    def stop(self) -> None:
        self.listener.stop()

    def discard_handoffs(self) -> None:
        """Consume/drop queued or existing handoff tokens after a veto/loss."""

        while self.listener.consume():
            self.handoff_discarded_count += 1
        if self.handoff_file is not None:
            try:
                self._last_marker_mtime_ns = (
                    self.handoff_file.stat().st_mtime_ns
                    if self.handoff_file.exists()
                    else None
                )
            except OSError:
                self._last_marker_mtime_ns = None
        self._clear_authorization()

    def request_handoff(self, reason: str = "user_handoff", now_ns: int | None = None) -> None:
        """Grant one consumed handoff; never arms by itself in ``both`` mode."""

        if self.armed:
            self.handoff_ignored_count += 1
            return
        self.handoff_granted = True
        self.handoff_host_ns = int(time.monotonic_ns() if now_ns is None else now_ns)
        self.handoff_count += 1
        self._evidence_count = 0
        self._no_evidence_frames = 0
        if not self.armed:
            self.reason = "handoff_waiting_for_field"

    def update(
        self,
        frame: Any,
        now_ns: int,
        recv_ns: int | None = None,
        scene_ok: bool | None = None,
        *,
        rgb: Any = None,
        scene_state: Any = None,
    ) -> ArmState | None:
        previous_frame_ns = self._last_frame_ns
        self._last_frame_ns = int(now_ns)
        self._last_scene_ok = scene_ok
        self._last_pink_fraction = None if scene_state is None else float(
            getattr(scene_state, "pink_fraction", None) or 0.0
        )
        # A scene veto is explicit and precedes token consumption: a handoff
        # pressed on a non-playfield frame is discarded, not held for later.
        if self.explicit_scene_veto(frame):
            return self.veto_scene(now_ns, "scene_anchor_lost")
        if scene_ok is False:
            if self._retain_anchor_gap(frame, now_ns, recv_ns, rgb):
                return None
            return self.veto_scene(now_ns, "scene_anchor_lost")
        if self.anchor_suspended:
            if self._anchor_gap_expired(now_ns):
                return self.veto_scene(now_ns, "scene_anchor_timeout")
            if scene_ok is not True:
                return None
            if recv_ns is None or not self.result_fresh(recv_ns, now_ns):
                return self.veto_scene(now_ns, "scene_anchor_lost")
            self._anchor_gap_since_ns = None
        if self._handoff_requested():
            if self.armed:
                # A duplicate handoff is consumed but cannot change an armed
                # state; the next rearm requires a fresh token after a loss.
                self.handoff_ignored_count += 1
                return None
            self.request_handoff("user_handoff", int(now_ns))
            return ArmState(False, "handoff_waiting_for_field", now_ns, 0)
        if (
            not self.armed
            and self.handoff_granted
            and now_ns - self.handoff_host_ns > self.handoff_ttl_ns
        ):
            self.discard_handoffs()
            self.expired_count += 1
            return ArmState(False, "authorization_expired", now_ns, 0)

        fresh = True
        if recv_ns is not None and now_ns - int(recv_ns) > self.max_result_age_ns:
            # A delayed worker result cannot renew or create authorization.
            fresh = False
        motion = self._playfield_motion(frame, now_ns, recv_ns, fresh, scene_ok, rgb)
        self._last_motion = motion
        evidence = (
            fresh
            and scene_ok is not False
            and self._frame_is_gameplay(frame, now_ns)
        )
        if evidence:
            self._evidence_count += 1
            self._no_evidence_frames = 0
            self._last_evidence_ns = int(now_ns)
            self.evidence_observations += 1
        else:
            self._evidence_count = 0
            self._no_evidence_frames += 1

        # Continuing floor-note movement and confirmed song progress can keep
        # an active handoff through a gap in actionable targets.
        matched_motion = False
        if self.armed and self.mode == "both" and self.handoff_count and fresh and scene_ok is True:
            matched_motion = self._matched_floor_motion(frame)
            pts_ns = getattr(frame, "pts_ns", None)
            if rgb is not None and isinstance(pts_ns, (int, np.integer)) and recv_ns is not None:
                self._last_progress_advance_ns = self._song_progress.observe(
                    rgb, int(pts_ns), int(recv_ns)
                )
            else:
                self._reset_song_progress()
        else:
            self._floor_matches.clear()
            self._reset_song_progress()
        progress_recent = self._has_recent_song_progress(now_ns)
        motion["matched_floor_motion"] = matched_motion
        motion["progress_advance_recv_ns"] = self._last_progress_advance_ns
        motion["progress_recent"] = progress_recent
        last_live_ns = max(self._last_evidence_ns, self._last_retention_ns)
        if (
            matched_motion
            and not getattr(frame, "targets", ())
            and now_ns - last_live_ns <= self.lost_after_ns
        ):
            self._last_retention_ns = int(now_ns)
            self._no_evidence_frames = 0
        if progress_recent:
            # Repeated positions can use an existing confirmation until it
            # expires. They never move the confirmation timestamp forward.
            self._no_evidence_frames = 0

        if not self.armed:
            if self._can_arm(now_ns):
                self._arm("handoff_and_evidence" if self.mode == "both" else self.reason)
                return ArmState(
                    True,
                    self.reason,
                    now_ns,
                    self._evidence_count,
                    scene_ok=self._last_scene_ok,
                    pink_fraction=self._last_pink_fraction,
                    motion_mean_abs=motion.get("mean_abs"),
                    motion_changed_fraction=motion.get("changed_fraction"),
                    decline_reason=None,
                )
            return None

        # Armed: an explicit scene veto, pause/results, or a lost video stream
        # releases immediately (the scene veto path already returned above).
        if self._no_evidence_frames >= self.scene_veto_frames:
            return self._lose(now_ns, False, True, reason="scene_veto")
        lost_video = bool(
            previous_frame_ns and now_ns - previous_frame_ns > self.lost_after_ns
        )
        live_ns = max(self._last_evidence_ns, self._last_retention_ns)
        lost_field = now_ns - live_ns > self.lost_after_ns and not progress_recent
        if lost_video or lost_field:
            return self._lose(now_ns, lost_video, lost_field)
        return None

    def check_timeout(self, now_ns: int) -> ArmState | None:
        """Called every loop so a stalled vision worker still disarms live touch."""

        if self.anchor_suspended and self._anchor_gap_expired(now_ns):
            return self.veto_scene(now_ns, "scene_anchor_timeout")
        if not self.armed:
            if (
                self.handoff_granted
                and now_ns - self.handoff_host_ns > self.handoff_ttl_ns
            ):
                self.discard_handoffs()
                self.expired_count += 1
                return ArmState(False, "authorization_expired", now_ns, 0)
            return None
        lost_video = bool(
            self._last_frame_ns and now_ns - self._last_frame_ns > self.lost_after_ns
        )
        live_ns = max(self._last_evidence_ns, self._last_retention_ns)
        lost_field = (
            now_ns - live_ns > self.lost_after_ns
            and not self._has_recent_song_progress(now_ns)
        )
        if lost_video or lost_field:
            return self._lose(now_ns, lost_video, lost_field)
        return None

    def result_fresh(self, recv_ns: int | None, now_ns: int) -> bool:
        if recv_ns is None:
            return True
        return now_ns - int(recv_ns) <= self.max_result_age_ns

    @property
    def anchor_suspended(self) -> bool:
        return self._anchor_gap_since_ns is not None

    @property
    def touch_ready(self) -> bool:
        return self.armed and not self.anchor_suspended

    def _anchor_gap_expired(self, now_ns: int) -> bool:
        since = self._anchor_gap_since_ns
        return since is not None and (
            now_ns - since >= ANCHOR_GAP_NS or not self._has_recent_song_progress(now_ns)
        )

    def _retain_anchor_gap(
        self, frame: Any, now_ns: int, recv_ns: int | None, rgb: Any
    ) -> bool:
        """Keep the handoff briefly, with output suspended, on stripe dropout."""
        pts_ns = getattr(frame, "pts_ns", None)
        if (
            not self.armed
            or self.mode != "both"
            or not self.handoff_count
            or recv_ns is None
            or not 0 <= now_ns - recv_ns < ANCHOR_GAP_NS
            or not isinstance(pts_ns, (int, np.integer))
            or not self._has_recent_song_progress(now_ns)
            or song_progress_position(rgb) is None
        ):
            return False
        if self._anchor_gap_since_ns is None:
            self._anchor_gap_since_ns = int(recv_ns)
            self._floor_matches.clear()
        if self._anchor_gap_expired(now_ns):
            return False
        self._last_progress_advance_ns = self._song_progress.observe(rgb, int(pts_ns), int(recv_ns))
        return self._has_recent_song_progress(now_ns)

    def note_scene(self, scene_ok: bool | None, pink_fraction: float | None = None) -> None:
        """Record the current same-frame scene evidence for veto telemetry."""

        self._last_scene_ok = scene_ok
        self._last_pink_fraction = None if pink_fraction is None else float(pink_fraction)

    def veto_scene(self, now_ns: int, reason: str = "scene_veto") -> ArmState:
        """Explicit pause/results/selection veto; clears authorization and arming."""

        was_armed = self.armed
        self.armed = False
        self.discard_handoffs()
        self._no_evidence_frames = 0
        self._last_retention_ns = 0
        self._disarmed_host_ns = int(now_ns)
        self.reason = reason
        if was_armed:
            self.loss_count += 1
        return ArmState(
            False,
            reason,
            int(now_ns),
            0,
            scene_ok=self._last_scene_ok,
            pink_fraction=self._last_pink_fraction,
            motion_mean_abs=self._last_motion.get("mean_abs"),
            motion_changed_fraction=self._last_motion.get("changed_fraction"),
            decline_reason=reason,
        )

    def _has_recent_song_progress(self, now_ns: int) -> bool:
        advanced_ns = self._last_progress_advance_ns
        return advanced_ns is not None and 0 <= now_ns - advanced_ns <= PROGRESS_RETENTION_NS

    def _reset_song_progress(self) -> None:
        self._song_progress.reset()
        self._last_progress_advance_ns = None

    def _matched_floor_motion(self, frame: Any) -> bool:
        """Accept current detections, excluding extrapolated or repeated tracks."""
        previous = self._floor_matches
        current: dict[int, tuple[float, float, int, int]] = {}
        self._floor_matches = current
        pts_ns = getattr(frame, "pts_ns", None)
        if not isinstance(pts_ns, (int, np.integer)) or pts_ns <= 0:
            return False
        moving = False
        for track in getattr(frame, "notes", ()) or ():
            if getattr(track, "zone", None) != "floor" or getattr(track, "kind", None) not in ("note", "hold"):
                continue
            if getattr(track, "misses", None) != 0:
                continue
            try:
                track_id, hits = int(track.track_id), int(track.hits)
                x, y = map(float, track.xy)
            except (AttributeError, TypeError, ValueError):
                continue
            if hits < 1 or not isfinite(x) or not isfinite(y):
                continue
            current[track_id] = (x, y, hits, int(pts_ns))
            if track_id in previous:
                old_x, old_y, old_hits, old_pts_ns = previous[track_id]
                if (
                    0 < pts_ns - old_pts_ns <= self.max_result_age_ns
                    and hits > old_hits
                    and hypot(x - old_x, y - old_y) >= 0.003
                ):
                    moving = True
        return moving

    def _playfield_motion(
        self,
        frame: Any,
        now_ns: int,
        recv_ns: int | None,
        fresh: bool,
        scene_ok: bool | None,
        rgb: Any,
    ) -> dict[str, Any]:
        """Cheap causal central-playfield pixel motion diagnostics."""

        stats: dict[str, Any] = {
            "valid": False,
            "reason": "unavailable",
            "mean_abs": None,
            "changed_fraction": None,
            "pts_gap_ms": None,
            "recv_age_ms": None,
        }
        if not fresh:
            stats["reason"] = "stale_result"
            self._motion_previous = None
            return stats
        if scene_ok is not True:
            stats["reason"] = "scene_not_anchored"
            self._motion_previous = None
            return stats
        if rgb is None:
            stats["reason"] = "no_rgb"
            self._motion_previous = None
            return stats
        try:
            pts_ns = int(getattr(frame, "pts_ns", 0))
        except (TypeError, ValueError):
            pts_ns = 0
        if pts_ns <= 0:
            stats["reason"] = "no_pts"
            self._motion_previous = None
            return stats
        effective_recv = int(now_ns if recv_ns is None else recv_ns)
        recv_age_ns = int(now_ns) - effective_recv
        stats["recv_age_ms"] = round(recv_age_ns / 1e6, 2)
        if recv_age_ns > self.max_result_age_ns:
            stats["reason"] = "stale_result"
            self._motion_previous = None
            return stats
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] < 3 or image.shape[0] < 24 or image.shape[1] < 24:
            stats["reason"] = "bad_rgb"
            self._motion_previous = None
            return stats
        height, width = image.shape[:2]
        # Central playfield only: excludes fixed HUD corners/edges and the
        # lower judgement stripe; no account/screens are accessed.
        x0, x1 = int(0.16 * width), int(0.84 * width)
        y0, y1 = int(0.26 * height), int(0.70 * height)
        patch = image[y0:y1:4, x0:x1:4, :3].astype(np.int16)
        if patch.size == 0:
            stats["reason"] = "empty_patch"
            self._motion_previous = None
            return stats
        previous = self._motion_previous
        self._motion_previous = (pts_ns, effective_recv, patch)
        if previous is None:
            stats["reason"] = "first_sample"
            return stats
        previous_pts, previous_recv, previous_patch = previous
        pts_gap = pts_ns - previous_pts
        stats["pts_gap_ms"] = round(pts_gap / 1e6, 2)
        if pts_gap <= 0:
            stats["reason"] = "same_or_old_pts"
            return stats
        if pts_gap > self.motion_max_gap_ns:
            stats["reason"] = "pts_gap"
            return stats
        if now_ns - previous_recv > self.motion_max_age_ns:
            stats["reason"] = "previous_stale"
            return stats
        if previous_patch.shape != patch.shape:
            stats["reason"] = "shape_changed"
            return stats
        difference = np.abs(patch - previous_patch)
        mean_abs = float(difference.mean())
        changed_fraction = float((difference.max(axis=2) > 8).mean())
        stats["mean_abs"] = round(mean_abs, 4)
        stats["changed_fraction"] = round(changed_fraction, 5)
        stats["valid"] = bool(
            mean_abs >= self.motion_min_mean_abs
            or changed_fraction >= self.motion_min_changed_fraction
        )
        stats["reason"] = "motion" if stats["valid"] else "static"
        return stats

    def explicit_scene_veto(self, frame: Any) -> bool:
        for name in ("paused", "pause", "results", "result_screen", "selection"):
            try:
                if bool(getattr(frame, name, False)):
                    return True
            except Exception:
                pass
        scene = getattr(frame, "scene", None)
        if isinstance(scene, str):
            value = scene.lower()
            if any(token in value for token in ("pause", "result", "select", "title")):
                return True
        target_state = str(getattr(frame, "target_state", "")).lower()
        return target_state in ("paused", "results", "selection", "title")

    def _can_arm(self, now_ns: int) -> bool:
        if self._evidence_count < self.evidence_frames:
            return False
        if now_ns - self._disarmed_host_ns < self.rearm_hold_ns:
            return False
        if self.mode == "evidence":
            return True
        if self.mode == "handoff":
            return self.handoff_granted
        return bool(
            self.handoff_granted
            and now_ns - self.handoff_host_ns <= self.handoff_ttl_ns
        )

    def _lose(
        self,
        now_ns: int,
        lost_video: bool,
        lost_field: bool,
        *,
        reason: str = "gameplay_lost",
    ) -> ArmState:
        self.loss_count += 1
        self.armed = False
        self.reason = reason
        self._disarmed_host_ns = int(now_ns)
        self._evidence_count = 0
        self._no_evidence_frames = 0
        self._last_retention_ns = 0
        self.discard_handoffs()
        self.loss_events.append(
            {
                "host_ns": int(now_ns),
                "lost_video": bool(lost_video),
                "lost_field": bool(lost_field),
                "reason": reason,
                "age_ms": round((now_ns - self._last_evidence_ns) / 1e6, 2),
                "scene_ok": self._last_scene_ok,
                "pink_fraction": self._last_pink_fraction,
                "motion_mean_abs": self._last_motion.get("mean_abs"),
                "motion_changed_fraction": self._last_motion.get("changed_fraction"),
                "decline_reason": self._last_motion.get("reason"),
            }
        )
        if len(self.loss_events) > 100:
            del self.loss_events[:-100]
        return ArmState(
            False,
            reason,
            now_ns,
            0,
            scene_ok=self._last_scene_ok,
            pink_fraction=self._last_pink_fraction,
            motion_mean_abs=self._last_motion.get("mean_abs"),
            motion_changed_fraction=self._last_motion.get("changed_fraction"),
            decline_reason=self._last_motion.get("reason"),
        )

    def force_disarm(self, now_ns: int, reason: str) -> ArmState:
        self.armed = False
        self.discard_handoffs()
        self._disarmed_host_ns = int(now_ns)
        self._last_retention_ns = 0
        self.reason = reason
        if reason != "shutdown":
            self.loss_count += 1
        return ArmState(
            False,
            reason,
            int(now_ns),
            0,
            scene_ok=self._last_scene_ok,
            pink_fraction=self._last_pink_fraction,
            motion_mean_abs=self._last_motion.get("mean_abs"),
            motion_changed_fraction=self._last_motion.get("changed_fraction"),
            decline_reason=reason,
        )

    def gameplay_visible(self, now_ns: int) -> bool:
        """True while armed with recent track motion or confirmed song progress."""

        live_ns = max(self._last_evidence_ns, self._last_retention_ns)
        return bool(
            self.touch_ready
            and (
                (live_ns and now_ns - live_ns <= self.lost_after_ns)
                or self._has_recent_song_progress(now_ns)
            )
        )

    def _arm(self, reason: str) -> None:
        if self.armed:
            return
        self.armed = True
        self.reason = reason
        self.arm_count += 1
        self._no_evidence_frames = 0
        self._last_retention_ns = 0
        if self.mode == "evidence":
            self.auto_arm_count += 1

    def _clear_authorization(self) -> None:
        self.handoff_granted = False
        self.handoff_host_ns = 0
        self._evidence_count = 0
        self._no_evidence_frames = 0
        self._last_retention_ns = 0
        self._anchor_gap_since_ns = None
        self._track_positions.clear()
        self._floor_matches.clear()
        self._reset_song_progress()

    def _handoff_requested(self) -> bool:
        if self.listener.consume():
            return True
        if self.handoff_file is None:
            return False
        try:
            mtime = (
                self.handoff_file.stat().st_mtime_ns
                if self.handoff_file.exists()
                else None
            )
        except OSError:
            mtime = None
        if mtime is None:
            # A removed marker can be recreated as a fresh handoff later.
            self._last_marker_mtime_ns = None
            return False
        previous = self._last_marker_mtime_ns
        if previous is not None and mtime <= previous:
            return False
        self._last_marker_mtime_ns = mtime
        return True

    def _frame_is_gameplay(self, frame: Any, now_ns: int) -> bool:
        targets = tuple(getattr(frame, "targets", ()) or ())
        notes = tuple(getattr(frame, "notes", ()) or ())
        arcs = tuple(getattr(frame, "arcs", ()) or ())
        if not targets and not notes and not arcs:
            return False
        target_evidence = any(
            getattr(target, "eta_s", None) is not None
            and -0.25 <= float(target.eta_s) <= 2.8
            and float(getattr(target, "confidence", 0.0) or 0.0) >= 0.15
            for target in targets
        )
        moving = False
        observed: set[tuple[str, int]] = set()
        for kind, tracks in (("note", notes), ("arc", arcs)):
            for track in tracks:
                try:
                    key = (kind, int(getattr(track, "track_id")))
                except (TypeError, ValueError):
                    continue
                observed.add(key)
                xy = getattr(track, "xy", None)
                if xy is None:
                    continue
                try:
                    x, y = float(xy[0]), float(xy[1])
                except (TypeError, ValueError, IndexError):
                    continue
                previous = self._track_positions.get(key)
                if previous is not None:
                    px, py, previous_ns = previous
                    if (
                        0 <= now_ns - previous_ns <= 500_000_000
                        and np.hypot(x - px, y - py) >= 0.003
                    ):
                        moving = True
                self._track_positions[key] = (x, y, int(now_ns))
        # A static arc's point count is not fresh motion; only a measured
        # position change (or a fresh approach target) counts.
        for key in list(self._track_positions):
            if key not in observed:
                del self._track_positions[key]
        if target_evidence and moving:
            return True
        # Dense simultaneous gameplay evidence can arm only when at least one
        # track actually changed position; static title/pause/results UI must
        # not arm.
        if len(targets) >= 2 and moving:
            return True
        return False

    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "armed": self.armed,
            "reason": self.reason,
            "handoff_granted": bool(self.handoff_granted),
            "handoff_age_ms": None
            if not self.handoff_granted
            else round((time.monotonic_ns() - self.handoff_host_ns) / 1e6, 2),
            "handoff_ttl_ms": round(self.handoff_ttl_ns / 1e6, 2),
            "evidence_frames": self._evidence_count,
            "no_evidence_frames": self._no_evidence_frames,
            "scene_veto_frames": self.scene_veto_frames,
            "max_result_age_ms": round(self.max_result_age_ns / 1e6, 2),
            "arm_count": self.arm_count,
            "auto_arm_count": self.auto_arm_count,
            "handoff_count": self.handoff_count,
            "handoff_ignored_count": self.handoff_ignored_count,
            "handoff_discarded_count": self.handoff_discarded_count,
            "loss_count": self.loss_count,
            "expired_count": self.expired_count,
            "handoff_listener": self.listener_available,
            "last_scene_ok": self._last_scene_ok,
            "last_pink_fraction": self._last_pink_fraction,
            "last_progress_advance_recv_ns": self._last_progress_advance_ns,
            "anchor_suspended": self.anchor_suspended,
            "last_motion": dict(self._last_motion),
            "loss_events": list(self.loss_events),
        }

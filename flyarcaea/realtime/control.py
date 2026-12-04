"""Persistent target tracks, contact lifecycle, and the live action scheduler.

Perception already maintains causal track IDs.  This layer adds what a live
controller needs on top: a single contact per moving arc, independent contacts
for simultaneous taps, advance scheduling from visual ETA, gating observations
before the FlyWire cue step, and a bounded contact/channel pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..controller import REARM_MS
from .arc_preview import ArcPreviewFrame, ArcPreviewMatch, associate_arc_preview
from .clock import MediaClock
from .fusion import AudioFusion, FusionResult


PHASES = ("down", "move", "up")
HOLD_TAIL_MARGIN_MS = 25.0
_HOLD_TAIL_PLAN_MAX_AGE_NS = 70_000_000


def canonical_key(kind: str, track_id: int) -> tuple[str, int]:
    """Give each contact family a stable key across recognition updates.

    Perception keeps the same track_id through note -> hold.  The controller
    must not allocate a second contact for the same physical floor target just
    because ``Target.kind`` changed from ``note`` to ``hold``. Arc taps keep
    a distinct family even when a floor or arc track uses the same number.
    """

    if kind in ("note", "hold"):
        return "note", int(track_id)
    return ("arctap" if kind == "arctap" else "arc"), int(track_id)


@dataclass(slots=True)
class ScheduledAction:
    action_id: int
    contact_id: int
    channel: int
    phase: str
    x: float
    y: float
    kind: str
    target_media_ns: int
    target_host_ns: int
    send_host_ns: int
    created_host_ns: int
    track_key: tuple[str, int] | None = None
    reason: str = "scheduled"
    audio_used: bool = False
    audio_delta_ms: float = 0.0
    fusion_source: str = "vision"
    fusion_reason: str = ""
    audio_age_ms: float | None = None
    bias_ms: float = 0.0
    vision_media_ns: int | None = None
    frozen_host_ns: int | None = None
    observed: bool = False
    gate_t_ms: float | None = None
    event_host_ns: int | None = None
    injected_host_ns: int | None = None
    status: str = "pending"
    arc_color: str | None = None
    arc_preview: dict[str, Any] | None = None
    hold_tail_source_pts_ns: int | None = None

    @property
    def late_ms(self) -> float:
        return (self.target_host_ns - self.created_host_ns) / 1e6

    @property
    def observed_late_ms(self) -> float | None:
        if self.frozen_host_ns is None:
            return None
        return (self.target_host_ns - self.frozen_host_ns) / 1e6


@dataclass(frozen=True, slots=True)
class HoldTailPlan:
    crossing_ns: int
    source_pts_ns: int
    received_host_ns: int
    target_ns: int


@dataclass(slots=True)
class Contact:
    contact_id: int
    channel: int
    kind: str
    track_key: tuple[str, int] | None
    created_host_ns: int
    down: ScheduledAction | None = None
    up: ScheduledAction | None = None
    pending_move: ScheduledAction | None = None
    down_sent_host_ns: int | None = None
    up_sent_host_ns: int | None = None
    last_move_host_ns: int = 0
    moves_scheduled: int = 0
    bias_ms: float = 0.0
    state: str = "scheduled"
    reason: str = ""
    is_hold: bool = False
    fixed_xy: tuple[float, float] | None = None
    lane: int | None = None
    arc_recovery_since_ns: int | None = None
    hold_tail_plan: HoldTailPlan | None = None

    @property
    def active(self) -> bool:
        return self.down_sent_host_ns is not None and self.up_sent_host_ns is None

    @property
    def released(self) -> bool:
        return self.state in ("closed", "lost")


@dataclass(slots=True)
class TrackState:
    key: tuple[str, int]
    track_id: int
    kind: str
    first_seen_host_ns: int
    last_seen_host_ns: int
    last_seen_media_ns: int
    target_xy: tuple[float, float] | None = None
    eta_s: float | None = None
    confidence: float = 0.0
    hits: int = 0
    misses: int = 0
    approaching: bool = True
    color: str = ""
    contact: Contact | None = None
    negative_eta_frames: int = 0
    vanished: bool = False
    hold_active: bool = False
    hold_start_s: float | None = None
    hold_duration_s: float | None = None
    hold_xy: tuple[float, float] | None = None
    hold_after_release: bool = False
    lane: int | None = None
    overlap_blocked: bool = False


class ContactController:
    """Turn causal vision targets into scheduled, gated contact phases."""

    def __init__(
        self,
        clock: MediaClock,
        *,
        channels: int = 8,
        max_contacts: int = 8,
        tap_hold_ms: float = 32.0,
        schedule_lead_ms: float = 20.0,
        observe_lead_ms: float = 80.0,
        arctap_observe_lead_ms: float | None = None,
        hold_tail_observe_lead_ms: float | None = None,
        start_horizon_s: float = 1.25,
        max_late_ms: float = 110.0,
        lost_grace_ms: float = 320.0,
        move_interval_ms: float = 33.0,
        move_lead_ms: float = 24.0,
        arc_release_after_s: float = 0.18,
        contact_expire_ms: float = 900.0,
        min_eta_s: float = -0.30,
        bias_provider: Callable[[Contact], float] | None = None,
        floor_tap_bias_only: bool = False,
    ) -> None:
        if channels < 1:
            raise ValueError("channels must be positive")
        self.clock = clock
        self.channels = int(channels)
        self.max_contacts = max(1, min(int(max_contacts), self.channels, 10))
        self.tap_hold_ms = float(tap_hold_ms)
        self.schedule_lead_ms = float(schedule_lead_ms)
        self.observe_lead_ms = float(observe_lead_ms)
        self.arctap_observe_lead_ms = float(arctap_observe_lead_ms) if arctap_observe_lead_ms is not None else None
        if self.arctap_observe_lead_ms is not None and (
            not math.isfinite(self.arctap_observe_lead_ms) or self.arctap_observe_lead_ms <= 0
        ):
            raise ValueError("arctap observation lead must be finite and positive")
        self.hold_tail_observe_lead_ms = hold_tail_observe_lead_ms
        if hold_tail_observe_lead_ms is not None and (
            not math.isfinite(hold_tail_observe_lead_ms) or hold_tail_observe_lead_ms <= 0
        ):
            raise ValueError("hold-tail observation lead must be finite and positive")
        self.start_horizon_s = float(start_horizon_s)
        self.max_late_ms = float(max_late_ms)
        self.lost_grace_ms = float(lost_grace_ms)
        self.move_interval_ms = float(move_interval_ms)
        self.move_lead_ms = float(move_lead_ms)
        self.arc_release_after_s = float(arc_release_after_s)
        self.contact_expire_ms = float(contact_expire_ms)
        self.min_eta_s = float(min_eta_s)
        self.bias_provider = bias_provider
        self.floor_tap_bias_only = floor_tap_bias_only
        self.tracks: dict[tuple[str, int], TrackState] = {}
        self.contacts: dict[int, Contact] = {}
        self.actions: list[ScheduledAction] = []
        self._free_channels = list(range(self.channels))
        self._next_action = 1
        self._next_contact = 1
        self._pressed_arctap_ids: set[int] = set()
        self.counts: dict[str, int] = {}
        self.dropped: list[dict[str, Any]] = []
        self._last_frame_pts_ns = 0

    # --------------------------------------------------------------- public API
    def count(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def drop(self, reason: str, **fields: Any) -> None:
        self.counts[f"drop_{reason}"] = self.counts.get(f"drop_{reason}", 0) + 1
        if len(self.dropped) < 200:
            self.dropped.append({"reason": reason, **fields})

    def update(
        self,
        frame: Any,
        fusion: AudioFusion,
        now_host_ns: int,
        *,
        use_audio: bool = True,
        arc_preview: ArcPreviewFrame | None = None,
        hold_tail_crossings: dict[int, int] | None = None,
    ) -> list[ScheduledAction]:
        """Consume one VisionFrame and return newly created/updated actions."""

        pts_ns = int(getattr(frame, "pts_ns", 0))
        if pts_ns < self._last_frame_pts_ns:
            self.drop("backwards_pts", pts_ns=pts_ns, previous=self._last_frame_pts_ns)
            return []
        self._last_frame_pts_ns = pts_ns
        self._expire_old_tracks(now_host_ns)
        self._expire_contacts(now_host_ns)
        actions: list[ScheduledAction] = []
        seen: set[tuple[str, int]] = set()
        details: dict[tuple[str, int], Any] = {}
        for track_object in tuple(getattr(frame, "notes", ()) or ()):
            kind = str(getattr(track_object, "kind", "note"))
            details[canonical_key(kind, int(getattr(track_object, "track_id", -1)))] = track_object
        arcs = tuple(getattr(frame, "arcs", ()) or ())
        for track_object in arcs:
            details[canonical_key("arc", int(getattr(track_object, "track_id", -1)))] = track_object
        if arc_preview is not None and arc_preview.source_pts_ns != pts_ns:
            self.count("arc_preview_stale_source")
            arc_preview = None
        preview_matches = associate_arc_preview(arc_preview, arcs) if arc_preview is not None else {}

        arc_grace_ns = int(self.lost_grace_ms * 1e6)
        for track in self.tracks.values():
            if track.kind != "arc" or track.contact is None:
                continue
            contact = track.contact
            recovery_since = contact.arc_recovery_since_ns
            # Enforce the bound even if the very next frame after a long gap
            # already contains the old ID again.
            age_ns = max(now_host_ns - track.last_seen_host_ns, pts_ns - track.last_seen_media_ns)
            if age_ns >= arc_grace_ns:
                reason = "lost_arc"
            elif recovery_since is not None and now_host_ns - recovery_since >= arc_grace_ns:
                reason = "arc_recovery_timeout"
                self._cancel_arc_moves(contact, reason)
            else:
                continue
            action = self._release_contact(contact, now_host_ns, reason)
            if action is not None:
                actions.append(action)

        for van in tuple(getattr(frame, "vanished", ()) or ()):
            key = canonical_key(str(getattr(van, "kind", "note")), int(getattr(van, "track_id", -1)))
            track = self.tracks.get(key)
            if track is None:
                continue
            was_hold = track.hold_active
            track.vanished = True
            track.hold_active = False
            if track.contact is not None:
                if track.kind == "arc" and track.contact.active:
                    self._note_arc_visibility(track, max(1, track.misses), now_host_ns, pts_ns)
                    continue
                reason = str(getattr(van, "reason", "vanished")) or "vanished"
                if reason == "hold_released" or was_hold:
                    reason = "hold_released"
                action = self._release_contact(track.contact, now_host_ns, reason)
                if action is not None:
                    actions.append(action)

        target_keys: set[tuple[str, int]] = set()
        for target in tuple(getattr(frame, "targets", ()) or ()):
            raw_kind = str(getattr(target, "kind", "note"))
            try:
                track_id = int(getattr(target, "track_id"))
            except (TypeError, ValueError):
                self.drop("bad_track_id")
                continue
            key = canonical_key(raw_kind, track_id)
            family = key[0]
            if family == "arctap" and track_id in self._pressed_arctap_ids:
                continue
            target_keys.add(key)
            detail = details.get(key)
            misses = getattr(detail, "misses", 0)
            if family == "arc" and misses > 0:
                track = self.tracks.get(key)
                if track is not None:
                    self._note_arc_visibility(track, misses, now_host_ns, pts_ns)
                continue
            if family == "arctap" and misses > 0:
                continue
            seen.add(key)
            eta_s = getattr(target, "eta_s", None)
            target_xy = getattr(target, "target_xy", None)
            try:
                eta = float(eta_s)
                x, y = float(target_xy[0]), float(target_xy[1])
            except (TypeError, ValueError, IndexError):
                self.drop("bad_target", track_id=track_id)
                continue
            if family == "arctap" and not (math.isfinite(eta) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                self.drop("bad_target", track_id=track_id, kind=raw_kind)
                continue
            confidence = float(getattr(target, "confidence", 0.0) or 0.0)
            track = self.tracks.get(key)
            if track is None:
                track = TrackState(
                    key=key,
                    track_id=track_id,
                    kind=family,
                    first_seen_host_ns=now_host_ns,
                    last_seen_host_ns=now_host_ns,
                    last_seen_media_ns=pts_ns,
                )
                self.tracks[key] = track
            color = getattr(target, "color", None) or getattr(detail, "color", None)
            if not self._update_track_color(track, color):
                seen.discard(key)
                continue
            if family == "arc":
                self._note_arc_visibility(track, 0, now_host_ns, pts_ns)
            hold_active = family == "note" and bool(
                raw_kind == "hold"
                or getattr(target, "hold_active", False)
                or getattr(detail, "hold_active", False)
            )
            hold_xy = getattr(detail, "contact_xy", None)
            if hold_xy is None and hold_active:
                hold_xy = (x, y)
            track.last_seen_host_ns = now_host_ns
            track.last_seen_media_ns = pts_ns
            track.target_xy = (x, y)
            track.eta_s = eta
            track.confidence = confidence
            track.hits = int(getattr(detail, "hits", 0) or 0)
            track.approaching = bool(getattr(target, "approaching", getattr(detail, "approaching", True)))
            track.lane = getattr(target, "lane", getattr(detail, "lane", None)) if family == "note" else None
            if track.contact is not None and track.lane is not None:
                track.contact.lane = track.lane
            track.vanished = False
            track.hold_active = hold_active
            track.hold_start_s = getattr(target, "hold_start_s", getattr(detail, "hold_start_s", None))
            track.hold_duration_s = getattr(
                target, "hold_duration_s", getattr(detail, "hold_duration_s", None)
            )
            if hold_xy is not None:
                track.hold_xy = (float(hold_xy[0]), float(hold_xy[1]))
            if eta < 0:
                track.negative_eta_frames += 1
            else:
                track.negative_eta_frames = 0

            if track.contact is not None:
                if track.hold_after_release:
                    continue
                if track.hold_active and not track.contact.is_hold:
                    if not self._promote_to_hold(track, now_host_ns):
                        continue
                action = self._update_contact(
                    track, frame, fusion, now_host_ns, use_audio,
                    arc_preview=arc_preview, preview_match=preview_matches.get(track.track_id) if family == "arc" else None,
                )
                if action is not None:
                    actions.append(action)
                continue

            if track.hold_after_release:
                continue
            if (
                family == "note"
                and raw_kind == "note"
                and self._lane_owned_by_active_hold(track.lane)
            ):
                # A confirmed, still-active hold owns this calibrated floor
                # lane.  Carry the candidate track but do not admit a distinct
                # ordinary tap DOWN from the overlapping hold body.
                if not track.overlap_blocked:
                    track.overlap_blocked = True
                    self.count("overlap_floor_tap_blocked")
                continue
            if eta < self.min_eta_s or eta > self.start_horizon_s:
                continue
            contact = self._allocate_contact(track, now_host_ns)
            if contact is None:
                self.drop("no_channel", track_id=track_id, kind=raw_kind)
                continue
            track.contact = contact
            first = self._schedule_contact_start(track, frame, fusion, now_host_ns, use_audio)
            actions.extend(first)

        # A moving arc may stop producing an actionable Target while it remains
        # on screen.  A hold can likewise remain as a NoteTrack after its target
        # stops being actionable.  Keep the existing contact alive until the
        # explicit vanish/release rather than dropping it early.
        for key, detail in details.items():
            if key in target_keys:
                continue
            track = self.tracks.get(key)
            if track is None:
                continue
            if key[0] == "arc":
                misses = getattr(detail, "misses", 0)
                if misses > 0:
                    self._note_arc_visibility(track, misses, now_host_ns, pts_ns)
                    continue
                target_xy = getattr(detail, "target_xy", None)
                touch_path = tuple(getattr(detail, "touch_path", ()) or ())
                if target_xy is None and touch_path:
                    target_xy = touch_path[-1]
                if target_xy is None:
                    continue
                if not self._update_track_color(track, getattr(detail, "color", None)):
                    continue
                self._note_arc_visibility(track, 0, now_host_ns, pts_ns)
                track.last_seen_host_ns = now_host_ns
                track.last_seen_media_ns = pts_ns
                track.target_xy = (float(target_xy[0]), float(target_xy[1]))
                track.eta_s = getattr(detail, "eta_s", track.eta_s)
                track.confidence = float(getattr(detail, "confidence", track.confidence) or 0.0)
                track.hits = int(getattr(detail, "hits", track.hits) or 0)
                track.approaching = bool(getattr(detail, "approaching", track.approaching))
                track.vanished = False
                seen.add(key)
                if track.contact is not None:
                    action = self._update_contact(
                        track, frame, fusion, now_host_ns, use_audio,
                        arc_preview=arc_preview, preview_match=preview_matches.get(track.track_id),
                    )
                    if action is not None:
                        actions.append(action)
                continue
            if key[0] != "note" or not bool(getattr(detail, "hold_active", False)):
                continue
            track.last_seen_host_ns = now_host_ns
            track.last_seen_media_ns = pts_ns
            track.hold_active = True
            track.hold_start_s = getattr(detail, "hold_start_s", track.hold_start_s)
            track.hold_duration_s = getattr(detail, "hold_duration_s", track.hold_duration_s)
            contact_xy = getattr(detail, "contact_xy", None) or getattr(detail, "target_xy", None)
            if contact_xy is not None:
                track.hold_xy = (float(contact_xy[0]), float(contact_xy[1]))
            track.confidence = float(getattr(detail, "confidence", track.confidence) or 0.0)
            track.hits = int(getattr(detail, "hits", track.hits) or 0)
            track.color = str(getattr(detail, "color", track.color))
            track.lane = getattr(detail, "lane", track.lane)
            if track.contact is not None and track.lane is not None:
                track.contact.lane = track.lane
            track.vanished = False
            seen.add(key)
            if track.contact is None and not track.hold_after_release:
                track.target_xy = track.hold_xy or track.target_xy
                track.eta_s = getattr(detail, "eta_s", 0.0)
                if track.eta_s is not None and self.min_eta_s <= track.eta_s <= self.start_horizon_s:
                    contact = self._allocate_contact(track, now_host_ns)
                    if contact is not None:
                        track.contact = contact
                        actions.extend(
                            self._schedule_contact_start(
                                track, frame, fusion, now_host_ns, use_audio
                            )
                        )
            if track.contact is not None:
                if track.hold_after_release:
                    continue
                if track.hold_active and not track.contact.is_hold:
                    self._promote_to_hold(track, now_host_ns)
                action = self._update_contact(
                    track, frame, fusion, now_host_ns, use_audio, retime=False
                )
                if action is not None:
                    actions.append(action)


        # Taps and floor holds retain their independent missed-track timeout.
        for track in list(self.tracks.values()):
            if track.kind == "arc" or track.key in seen or track.contact is None:
                continue
            contact = track.contact
            age_ms = (now_host_ns - track.last_seen_host_ns) / 1e6
            if contact.up is not None and contact.up.observed:
                continue
            elif age_ms >= self.contact_expire_ms:
                action = self._release_contact(contact, now_host_ns, "track_expired")
                if action is not None:
                    actions.append(action)
        if self.hold_tail_observe_lead_ms is not None and hold_tail_crossings:
            self._plan_hold_tails(hold_tail_crossings, pts_ns, now_host_ns)
        return actions

    def _hold_tail_goal_ns(self, crossing_ns: int) -> int:
        # The virtual send leads the gated event. Keep it beyond the forecast
        # plus the uncertainty observed in the first raw-image experiment.
        return crossing_ns + round((HOLD_TAIL_MARGIN_MS + self.schedule_lead_ms) * 1e6)

    def _plan_hold_tails(self, crossings: dict[int, int], pts_ns: int, now_host_ns: int) -> None:
        assert self.hold_tail_observe_lead_ms is not None
        earliest_host_ns = now_host_ns + round(self.hold_tail_observe_lead_ms * 1e6)
        for track_id, crossing_ns in crossings.items():
            track = self.tracks.get(("note", track_id))
            if track is None or not track.hold_active or track.last_seen_media_ns != pts_ns:
                continue
            contact = track.contact
            if (contact is None or not contact.active or not contact.is_hold
                    or contact.released or contact.up is not None):
                continue
            if not 0 < crossing_ns - pts_ns <= 250_000_000:
                continue
            target_ns = self._hold_tail_goal_ns(crossing_ns)
            target_host = self.clock.to_host_ns(target_ns)
            if target_host is None:
                continue
            if target_host < earliest_host_ns:
                previous = contact.hold_tail_plan
                earliest_media_ns = self.clock.to_media_ns(earliest_host_ns)
                if (previous is None or now_host_ns - previous.received_host_ns > _HOLD_TAIL_PLAN_MAX_AGE_NS
                        or pts_ns <= previous.source_pts_ns or crossing_ns >= previous.crossing_ns
                        or earliest_media_ns is None or earliest_media_ns >= previous.target_ns):
                    continue
                # A fresh measurement can bring an existing plan forward up
                # to the next time the neural gate can still observe it.
                target_ns = earliest_media_ns
                self.count("hold_tail_plan_advanced_to_gate")
            contact.hold_tail_plan = HoldTailPlan(crossing_ns, pts_ns, now_host_ns, target_ns)
            self.count("hold_tail_plan_updates")

    def _commit_hold_tail_plans(self, now_host_ns: int) -> None:
        if self.hold_tail_observe_lead_ms is None:
            return
        lead_ns = round(self.hold_tail_observe_lead_ms * 1e6)
        for contact in self.contacts.values():
            plan = contact.hold_tail_plan
            if plan is None:
                continue
            target_ns = plan.target_ns
            target_host = self.clock.to_host_ns(target_ns)
            stale = now_host_ns - plan.received_host_ns > _HOLD_TAIL_PLAN_MAX_AGE_NS
            if (not contact.active or contact.released or contact.up is not None
                    or contact.fixed_xy is None
                    or stale
                    or target_host is None or target_host <= now_host_ns):
                contact.hold_tail_plan = None
                if stale:
                    self.count("hold_tail_plan_expired")
                continue
            if target_host - now_host_ns > lead_ns:
                continue
            contact.hold_tail_plan = None
            up = self._new_action(contact, "up", contact.fixed_xy, target_ns, now_host_ns, True,
                                  reason="hold_tail_forecast")
            if up is not None:
                up.vision_media_ns = plan.crossing_ns
                up.hold_tail_source_pts_ns = plan.source_pts_ns
                contact.up = up
                self.count("hold_tail_forecast_committed")

    def _note_arc_visibility(self, track: TrackState, misses: int, now_host_ns: int, pts_ns: int) -> None:
        contact = track.contact
        previous_misses = track.misses
        track.misses = misses
        if contact is None:
            return
        # A capture gap can skip all missing-frame observations of this track.
        capture_gap = misses == 0 and pts_ns - track.last_seen_media_ns > 60_000_000
        first_miss = misses > 0 and previous_misses == 0
        if misses == 0 and previous_misses and contact.active and contact.up is None:
            self.count("arc_pointer_continued_after_gap")
        if not first_miss and not capture_gap:
            return
        if not contact.active or contact.released:
            if first_miss and not contact.released:
                self._release_contact(contact, now_host_ns, "arc_temporarily_unseen")
                track.contact = None
            return
        if contact.up is None and contact.arc_recovery_since_ns is None:
            contact.arc_recovery_since_ns = track.last_seen_host_ns
            self.count("arc_recovery_started")
        self._cancel_arc_moves(contact, "arc_temporarily_unseen")

    def _cancel_arc_moves(self, contact: Contact, reason: str) -> None:
        for action in self.actions:
            if (
                action.contact_id == contact.contact_id and action.phase == "move"
                and action.status in ("pending", "scheduled", "frozen", "gated")
            ):
                action.status = "canceled"
                action.reason = reason
        contact.pending_move = None

    def observe_due(self, now_host_ns: int) -> list[ScheduledAction]:
        """Freeze actions whose target is close enough to cue the runtime."""

        self._commit_hold_tail_plans(now_host_ns)
        due = []
        observe_lead_ns = int(self.observe_lead_ms * 1e6)
        arctap_lead_ns = (int(self.arctap_observe_lead_ms * 1e6)
                          if self.arctap_observe_lead_ms is not None else observe_lead_ns)
        for action in self._iter_actions():
            if action.observed or action.status not in ("pending", "scheduled"):
                continue
            lead_ns = arctap_lead_ns if action.kind == "arctap" else observe_lead_ns
            if action.reason == "hold_tail_forecast" and self.hold_tail_observe_lead_ms is not None:
                lead_ns = round(self.hold_tail_observe_lead_ms * 1e6)
            if action.target_host_ns - now_host_ns <= lead_ns:
                action.observed = True
                action.frozen_host_ns = now_host_ns
                action.status = "frozen"
                due.append(action)
        due.sort(key=lambda item: (item.target_media_ns, item.action_id))
        return due

    def mark_observed(self, action: ScheduledAction, sim_t_ms: float) -> None:
        action.gate_t_ms = float(sim_t_ms)

    def mark_action_missed(self, action: ScheduledAction, reason: str = "gate_error") -> None:
        action.status = "dropped"
        self.drop(reason, contact_id=action.contact_id, phase=action.phase)
        self._maybe_close_contact(action.contact_id)

    def confirm_down(self, contact_id: int, host_ns: int) -> None:
        contact = self.contacts.get(contact_id)
        if contact is None:
            return
        contact.down_sent_host_ns = int(host_ns)
        contact.state = "active"
        if contact.kind == "arctap" and contact.track_key is not None:
            self._pressed_arctap_ids.add(contact.track_key[1])
        if contact.is_hold:
            self._cancel_overlapping_floor_taps(contact)

    def confirm_up(self, contact_id: int, host_ns: int) -> None:
        contact = self.contacts.get(contact_id)
        if contact is None:
            return
        contact.up_sent_host_ns = int(host_ns)
        contact.state = "closed"
        contact.arc_recovery_since_ns = None
        self._release_channel(contact)

    def note_gate_event(self, contact_id: int, phase: str, event_host_ns: int, action: ScheduledAction | None) -> None:
        if action is not None:
            action.event_host_ns = int(event_host_ns)
            if action.status == "canceled":
                # A promotion canceled this UP while the gate already had it.
                # Keep it canceled so the injector drops the later event.
                return
            action.status = "gated"

    def force_close_active(self, reason: str = "safety_release") -> None:
        """Mark physical contacts closed after an out-of-band safety release."""

        for contact in self.contacts.values():
            if contact.released:
                continue
            if contact.down_sent_host_ns is not None and contact.up_sent_host_ns is None:
                contact.state = "lost"
                contact.reason = reason
                self._release_channel(contact)
                self.count("safety_closed")

    def reset_lifecycle(self, reason: str = "gameplay_arm") -> None:
        """Drop peripheral tracks/contacts when arming or losing gameplay.

        The FlyWire runtime clock is continuous; only observation/lifecycle state
        is reset, so stale pre-arm tracks cannot claim a channel after arming.
        """

        for contact in self.contacts.values():
            if not contact.released:
                contact.state = "lost"
                contact.reason = reason
        self.tracks.clear()
        self.contacts.clear()
        self.actions.clear()
        self._pressed_arctap_ids.clear()
        self._free_channels = list(range(self.channels))
        self._next_contact = 1
        self._next_action = 1
        self._last_frame_pts_ns = 0
        self.count("lifecycle_reset")

    def recover_scene_lifecycle(self, keep_ids: tuple[int, ...]) -> None:
        """Forget queued actions while keeping confirmed physical ownership."""

        for contact in self.contacts.values():
            if contact.contact_id not in keep_ids and not contact.released:
                contact.state = "lost"
                contact.reason = "scene_recovered"
        self.contacts = {key: contact for key, contact in self.contacts.items() if key in keep_ids}
        self.tracks = {
            key: track for key, track in self.tracks.items()
            if track.contact is not None and track.contact.contact_id in keep_ids
        }
        self.actions.clear()
        for contact in self.contacts.values():
            contact.pending_move = None
        occupied_channels = {contact.channel for contact in self.contacts.values()}
        self._free_channels = [channel for channel in range(self.channels) if channel not in occupied_channels]
        self.count("lifecycle_recovery")

    def match_action(self, contact_id: int, phase: str, event_t_ms: float) -> ScheduledAction | None:
        """Match a gate Contact to the frozen action that produced it."""

        candidates = [
            action
            for action in self.actions
            if action.contact_id == contact_id
            and action.phase == phase
            and action.observed
            and action.status in ("frozen", "gated", "canceled")
        ]
        if not candidates:
            return None
        # The gate may emit several frozen moves for one contact.  Match the
        # closest intended time, then the oldest action.
        return min(
            candidates,
            key=lambda action: (
                abs((action.gate_t_ms or 0.0) - event_t_ms),
                action.action_id,
            ),
        )

    def pending_actions(self) -> list[ScheduledAction]:
        return [a for a in self._iter_actions() if a.status in ("pending", "frozen", "gated")]

    def release_all_scheduled(self, now_host_ns: int, reason: str = "shutdown") -> list[ScheduledAction]:
        actions = []
        for contact in list(self.contacts.values()):
            if contact.released:
                continue
            action = self._release_contact(contact, now_host_ns, reason)
            if action is not None:
                actions.append(action)
        return actions

    # ----------------------------------------------------------------- internals
    def _iter_actions(self) -> Iterable[ScheduledAction]:
        yield from self.actions

    def _update_track_color(self, track: TrackState, color: str | None) -> bool:
        color = color or ""
        if track.kind == "arc" and track.color and color != track.color:
            self.drop("arc_color_conflict", track_id=track.track_id, expected=track.color, seen=color)
            return False
        track.color = color
        return True

    def _lane_owned_by_active_hold(self, lane: int | None) -> bool:
        if lane is None:
            return False
        return any(
            contact.lane == lane
            and contact.is_hold
            and contact.active
            for contact in self.contacts.values()
        )

    def _cancel_overlapping_floor_taps(self, hold: Contact) -> None:
        """Cancel earlier, not-yet-injected ordinary taps in the hold's lane."""

        if hold.lane is None:
            return
        for other in self.contacts.values():
            if other is hold or other.kind != "note" or other.lane != hold.lane:
                continue
            if other.released or other.down is None:
                continue
            if other.down_sent_host_ns is not None or other.down.injected_host_ns is not None:
                continue
            other.down.status = "canceled"
            other.down.reason = "overlap_hold_lane"
            if other.up is not None and other.up.injected_host_ns is None:
                other.up.status = "canceled"
                other.up.reason = "overlap_hold_lane"
            other.state = "lost"
            other.reason = "overlap_hold_lane"
            self._release_channel(other)
            if other.track_key is not None:
                track = self.tracks.get(other.track_key)
                if track is not None and track.contact is other:
                    track.contact = None
            self.count("overlap_tap_canceled")

    def _allocate_contact(self, track: TrackState, now_host_ns: int) -> Contact | None:
        if len([c for c in self.contacts.values() if not c.released]) >= self.max_contacts:
            return None
        if not self._free_channels:
            return None
        channel = self._free_channels.pop(0)
        contact = Contact(
            contact_id=self._next_contact,
            channel=channel,
            kind=track.kind,
            track_key=track.key,
            created_host_ns=now_host_ns,
            lane=track.lane,
        )
        use_bias = track.kind != "arctap"
        if self.floor_tap_bias_only:
            use_bias = track.kind == "note" and not track.hold_active
        if self.bias_provider is not None and use_bias:
            try:
                bias = float(self.bias_provider(contact))
            except Exception:
                bias = 0.0
            if math.isfinite(bias):
                contact.bias_ms = max(-120.0, min(120.0, bias))
        self._next_contact += 1
        self.contacts[contact.contact_id] = contact
        self.count("contacts")
        return contact

    def _release_channel(self, contact: Contact) -> None:
        if contact.channel not in self._free_channels:
            self._free_channels.append(contact.channel)
            self._free_channels.sort()

    def _new_action(
        self,
        contact: Contact,
        phase: str,
        point: tuple[float, float],
        target_media_ns: int,
        now_host_ns: int,
        start: int,
        *,
        reason: str,
        fusion_result: FusionResult | None = None,
    ) -> ScheduledAction | None:
        target_host = self.clock.to_host_ns(target_media_ns)
        if target_host is None:
            self.drop("clock_not_ready", phase=phase, contact_id=contact.contact_id)
            return None
        if target_host < now_host_ns:
            # Late by a small amount: inject at the earliest feasible time, and
            # let the gate apply its immediate late policy.  Very late targets
            # are dropped instead of producing a visibly wrong touch.
            late_ms = (now_host_ns - target_host) / 1e6
            if late_ms > self.max_late_ms:
                self.drop("too_late", contact_id=contact.contact_id, phase=phase, late_ms=round(late_ms, 2))
                return None
            target_host = now_host_ns + int(self.schedule_lead_ms * 1e6)
            target_media = self.clock.to_media_ns(target_host)
            if target_media is None:
                return None
            target_media_ns = target_media
            self.count("late_scheduled")
        send_host = target_host - int(self.schedule_lead_ms * 1e6)
        track = self.tracks.get(contact.track_key) if contact.track_key is not None else None
        action = ScheduledAction(
            action_id=self._next_action,
            contact_id=contact.contact_id,
            channel=contact.channel,
            phase=phase,
            x=float(point[0]),
            y=float(point[1]),
            kind=contact.kind,
            target_media_ns=int(target_media_ns),
            target_host_ns=int(target_host),
            send_host_ns=int(send_host),
            created_host_ns=int(now_host_ns),
            track_key=contact.track_key,
            reason=reason,
            audio_used=bool(fusion_result.used) if fusion_result else False,
            audio_delta_ms=float(fusion_result.delta_ms) if fusion_result else 0.0,
            fusion_source=fusion_result.source if fusion_result else "vision",
            fusion_reason=fusion_result.reason if fusion_result else "",
            audio_age_ms=fusion_result.audio_age_ms if fusion_result else None,
            bias_ms=contact.bias_ms,
            vision_media_ns=fusion_result.vision_media_ns if fusion_result else None,
            status="scheduled" if start else "pending",
            arc_color=(track.color or None) if track is not None and track.kind == "arc" else None,
        )
        self._next_action += 1
        self.actions.append(action)
        self.count("actions_scheduled")
        self.count(f"actions_{phase}")
        return action

    def _schedule_contact_start(
        self,
        track: TrackState,
        frame: Any,
        fusion: AudioFusion,
        now_host_ns: int,
        use_audio: bool,
    ) -> list[ScheduledAction]:
        contact = track.contact
        assert contact is not None
        target_xy = track.target_xy or (0.5, 0.9)
        if track.hold_active:
            target_xy = track.hold_xy or target_xy
            contact.is_hold = True
            contact.kind = "hold"
            contact.fixed_xy = target_xy
        eta = track.eta_s if track.eta_s is not None else 0.0
        fused = fusion.refine(
            frame_pts_ns=int(getattr(frame, "pts_ns", 0)),
            eta_s=eta,
            confidence=track.confidence,
            kind=contact.kind if contact.is_hold else track.kind,
            track_id=track.track_id,
            hits=track.hits,
            use_audio=use_audio,
            now_host_ns=now_host_ns,
        )
        down = self._new_action(
            contact,
            "down",
            target_xy,
            fused.fused_media_ns + int(round(contact.bias_ms * 1e6)),
            now_host_ns,
            True,
            reason=("hold_eta" if track.hold_active else "eta")
            if eta > 0
            else "late_detection",
            fusion_result=fused,
        )
        if down is None:
            contact.state = "lost"
            self._release_channel(contact)
            return []
        down.x, down.y = target_xy
        contact.down = down
        actions = [down]
        if track.kind in ("note", "arctap") and not track.hold_active:
            # Derive the tap UP from the *effective* DOWN after late clamping
            # and bias, not from the pre-clamp fused prediction.
            up_media = down.target_media_ns + self._tap_hold_ns()
            up = self._new_action(contact, "up", target_xy, up_media, now_host_ns, True, reason="tap_hold")
            if up is not None:
                contact.up = up
                actions.append(up)
        return actions

    def _tap_hold_ns(self) -> int:
        return max(0, int(round(self.tap_hold_ms * 1e6)))

    def _sync_tap_up(self, contact: Contact, target_xy: tuple[float, float]) -> None:
        """Keep a not-yet-frozen tap UP on the effective DOWN + configured hold."""

        if contact.is_hold or contact.up is None:
            return
        if contact.down is None or contact.up.observed or contact.up_sent_host_ns is not None:
            return
        up_media = contact.down.target_media_ns + self._tap_hold_ns()
        up_host = self.clock.to_host_ns(up_media)
        if up_host is None:
            return
        contact.up.target_media_ns = up_media
        contact.up.target_host_ns = up_host
        contact.up.send_host_ns = up_host - int(self.schedule_lead_ms * 1e6)
        contact.up.x, contact.up.y = target_xy

    def _promote_to_hold(self, track: TrackState, now_host_ns: int) -> bool:
        """Promote an existing tap contact without allocating a duplicate.

        If the tap UP has not been injected yet it is canceled (including a
        frozen/gated action via its status, which the injector honors).  If the
        UP was already emitted, the same family is deliberately not re-downed;
        the promotion is logged as ``hold_after_release`` instead.
        """

        contact = track.contact
        if contact is None:
            return False
        if track.hold_after_release:
            return False
        if contact.is_hold:
            if track.hold_xy is not None:
                contact.fixed_xy = track.hold_xy
            return True
        fixed = track.hold_xy or track.target_xy or contact.fixed_xy
        if contact.up_sent_host_ns is not None or contact.released:
            track.hold_after_release = True
            self.drop(
                "hold_after_release",
                contact_id=contact.contact_id,
                track_id=track.track_id,
            )
            return False
        contact.is_hold = True
        contact.kind = "hold"
        contact.fixed_xy = fixed
        if self.floor_tap_bias_only:
            # A later classification cannot retime an already observed DOWN.
            # Future retiming and actions on this hold use the unbiased target.
            contact.bias_ms = 0.0
        if contact.down is not None:
            # The DOWN may already be observed/frozen by the gate but not sent
            # yet.  Its public classification still follows the successful
            # promotion; frozen time/coordinates and any emitted record remain
            # untouched.
            if (
                contact.down.injected_host_ns is None
                and contact.down_sent_host_ns is None
            ):
                contact.down.kind = "hold"
            if not contact.down.observed:
                contact.down.x, contact.down.y = fixed
                contact.down.reason = "hold_promoted"
        if contact.up is not None:
            if contact.up.injected_host_ns is not None or contact.up_sent_host_ns is not None:
                track.hold_after_release = True
                self.drop(
                    "hold_after_release",
                    contact_id=contact.contact_id,
                    track_id=track.track_id,
                )
                return False
            contact.up.status = "canceled"
            contact.up.reason = "canceled_hold_promotion"
            self.count("tap_up_canceled")
            if not contact.up.observed:
                # Not yet sent to the gate: remove it from history so there is
                # exactly one UP lifecycle for this hold.
                try:
                    self.actions.remove(contact.up)
                except ValueError:
                    pass
            contact.up = None
        self.count("hold_promoted")
        return True

    def _retime_pending_down(
        self,
        track: TrackState,
        contact: Contact,
        frame: Any,
        fusion: AudioFusion,
        now_host_ns: int,
        use_audio: bool,
        point: tuple[float, float],
    ) -> ScheduledAction | None:
        """Reuse the causal DOWN retime for taps and approaching holds."""

        down = contact.down
        if down is None or down.observed or down.status not in ("pending", "scheduled"):
            return None
        if track.target_xy is None and not contact.is_hold:
            return None
        eta = track.eta_s if track.eta_s is not None else 0.0
        if track.kind == "arc" and eta > self.start_horizon_s:
            # A revised, distant arc estimate no longer justifies reserving a
            # contact. Reconsider it when the same track approaches again.
            self._release_contact(contact, now_host_ns, "arc_beyond_start_horizon")
            track.contact = None
            return None
        fused = fusion.refine(
            frame_pts_ns=int(getattr(frame, "pts_ns", 0)),
            eta_s=eta,
            confidence=track.confidence,
            kind=contact.kind if contact.is_hold else track.kind,
            track_id=track.track_id,
            hits=track.hits,
            use_audio=use_audio,
            now_host_ns=now_host_ns,
        )
        new_host = self.clock.to_host_ns(fused.fused_media_ns)
        if new_host is None or new_host < now_host_ns:
            return None
        biased_media = fused.fused_media_ns + int(round(contact.bias_ms * 1e6))
        new_host = self.clock.to_host_ns(biased_media)
        if new_host is None or new_host < now_host_ns:
            return None
        if track.kind == "arctap" and self.arctap_observe_lead_ms is not None:
            # A moving estimate cannot extend a channel reservation forever.
            # Preserve an already accepted deadline when rejecting a retreat.
            latest_host = contact.created_host_ns + int(self.contact_expire_ms * 1e6)
            if new_host > max(down.target_host_ns, latest_host):
                return None
        if contact.up is not None and contact.up.observed:
            # A frozen/gated UP must stay after the DOWN.
            if biased_media + self._tap_hold_ns() > contact.up.target_media_ns:
                self.count("tap_order_guard")
                return None
        down.target_media_ns = biased_media
        down.bias_ms = contact.bias_ms
        down.target_host_ns = new_host
        down.send_host_ns = new_host - int(self.schedule_lead_ms * 1e6)
        down.x, down.y = point
        down.audio_used = fused.used
        down.audio_delta_ms = fused.delta_ms
        down.fusion_source = fused.source
        down.fusion_reason = fused.reason
        down.audio_age_ms = fused.audio_age_ms
        down.vision_media_ns = fused.vision_media_ns
        if contact.is_hold:
            contact.fixed_xy = point
        else:
            self._sync_tap_up(contact, point)
        return down

    def _update_contact(
        self,
        track: TrackState,
        frame: Any,
        fusion: AudioFusion,
        now_host_ns: int,
        use_audio: bool,
        *,
        retime: bool = True,
        arc_preview: ArcPreviewFrame | None = None,
        preview_match: ArcPreviewMatch | None = None,
    ) -> ScheduledAction | None:
        contact = track.contact
        assert contact is not None
        if contact.released:
            return None
        target_xy = track.target_xy or (0.5, 0.9)
        if contact.is_hold:
            if track.hold_xy is not None:
                contact.fixed_xy = track.hold_xy
            elif contact.fixed_xy is None:
                contact.fixed_xy = target_xy
            point = contact.fixed_xy or target_xy
            if (
                retime
                and contact.down is not None
                and not contact.down.observed
            ):
                contact.down.x, contact.down.y = point
                self._retime_pending_down(
                    track, contact, frame, fusion, now_host_ns, use_audio, point
                )
            return None
        if (
            contact.down is not None
            and not contact.down.observed
            and contact.down.status in ("pending", "scheduled")
        ):
            action = self._retime_pending_down(
                track, contact, frame, fusion, now_host_ns, use_audio, target_xy
            )
            if contact.released:
                return None
            return action if action is not None else contact.down

        if track.kind == "arc":
            if contact.up is not None or contact.down_sent_host_ns is None:
                return None
            if (
                track.eta_s is not None
                and track.eta_s <= -self.arc_release_after_s
                and not track.approaching
                and track.negative_eta_frames >= 4
            ):
                return self._release_contact(contact, now_host_ns, "arc_complete")
            if now_host_ns - contact.last_move_host_ns < int(self.move_interval_ms * 1e6):
                return None
            move_media = now_host_ns + int(self.move_lead_ms * 1e6)
            move_media = self.clock.to_media_ns(move_media)
            if move_media is None:
                return None
            move = self._new_action(contact, "move", target_xy, move_media, now_host_ns, False, reason="arc_follow")
            if move is None:
                return None
            if arc_preview is not None:
                move.arc_preview = arc_preview.describe(preview_match, track.track_id, track.color,
                                                        target_xy, move.target_media_ns)
            contact.pending_move = move
            contact.last_move_host_ns = now_host_ns
            contact.moves_scheduled += 1
            return move

        return None

    def _release_contact(self, contact: Contact, now_host_ns: int, reason: str) -> ScheduledAction | None:
        if contact.hold_tail_plan is not None:
            self.count("hold_tail_plan_superseded")
        contact.hold_tail_plan = None
        if contact.released:
            return None
        if contact.down_sent_host_ns is None:
            # No physical DOWN exists.  Cancel any pending/gated down so the
            # injector cannot start a touch after vanish, and do not fabricate
            # an UP (one DOWN/UP lifecycle only).
            for action in (contact.down, contact.up, contact.pending_move):
                if action is not None and action.injected_host_ns is None:
                    action.status = "canceled"
                    action.reason = f"canceled_{reason}"
            contact.state = "lost"
            contact.reason = reason
            self._release_channel(contact)
            return None
        if contact.up is not None:
            if contact.kind in ("arc", "arctap"):
                return None
            if contact.up.reason == "hold_tail_forecast":
                return None
            if not contact.up.observed:
                # Keep the existing scheduled up; it already covers release.
                return None
            contact.state = "lost"
            return None
        point = contact.fixed_xy if contact.is_hold and contact.fixed_xy is not None else (0.5, 0.9)
        if contact.track_key is not None:
            track = self.tracks.get(contact.track_key)
            if track is not None and track.target_xy is not None and not contact.is_hold:
                point = track.target_xy
        target_host = now_host_ns + int(self.schedule_lead_ms * 1e6)
        last_move = contact.pending_move
        if contact.kind == "arc" and last_move is not None and last_move.observed:
            move_time = max(last_move.target_host_ns, last_move.event_host_ns or 0)
            target_host = max(target_host, move_time + int(REARM_MS * 1e6))
        target_media = self.clock.to_media_ns(target_host)
        if target_media is None:
            contact.state = "lost"
            self._release_channel(contact)
            return None
        up = self._new_action(contact, "up", point, target_media, now_host_ns, True, reason=reason)
        if up is None:
            contact.state = "lost"
            self._release_channel(contact)
            return None
        if contact.pending_move is not None and contact.pending_move.injected_host_ns is None:
            contact.pending_move.status = "canceled"
            contact.pending_move.reason = f"canceled_{reason}"
        contact.up = up
        return up

    def _maybe_close_contact(self, contact_id: int) -> None:
        contact = self.contacts.get(contact_id)
        if contact is None:
            return
        if contact.down is not None and contact.down.status == "dropped" and contact.down_sent_host_ns is None:
            contact.state = "lost"
            self._release_channel(contact)
            if contact.track_key is not None:
                track = self.tracks.get(contact.track_key)
                if track is not None and track.contact is contact:
                    track.contact = None

    def _expire_old_tracks(self, now_host_ns: int) -> None:
        for key, track in list(self.tracks.items()):
            age_ms = (now_host_ns - track.last_seen_host_ns) / 1e6
            if track.contact is None and age_ms > self.contact_expire_ms:
                del self.tracks[key]

    def _expire_contacts(self, now_host_ns: int) -> None:
        """Free channels only when no physical touch can still be down.

        If the gate missed a down before it was ever injected, the contact never
        touched Android and its channel is safe to reuse.  If a down was
        injected but the matching up was missed, the channel remains reserved
        until the final ``release_all``; reusing it could collide on the wire.
        """

        for contact in self.contacts.values():
            if contact.released:
                continue
            age_ms = (now_host_ns - contact.created_host_ns) / 1e6
            if age_ms < self.contact_expire_ms:
                continue
            if contact.down_sent_host_ns is None:
                if (
                    contact.down is not None
                    and now_host_ns <= contact.down.target_host_ns + int(self.max_late_ms * 1e6)
                ):
                    continue
                self._release_contact(contact, now_host_ns, "no_gated_down")
                if contact.track_key is not None:
                    track = self.tracks.get(contact.track_key)
                    if track is not None and track.contact is contact:
                        track.contact = None
            elif contact.up_sent_host_ns is not None:
                contact.state = "closed"
                self._release_channel(contact)

    def status(self) -> dict[str, Any]:
        return {
            "tracks": len(self.tracks),
            "contacts": len(self.contacts),
            "open_contacts": sum(1 for c in self.contacts.values() if not c.released),
            "free_channels": self._free_channels,
            "counts": dict(self.counts),
            "dropped": list(self.dropped),
            "pending": [
                {
                    "action_id": action.action_id,
                    "contact_id": action.contact_id,
                    "phase": action.phase,
                    "target_host_ns": action.target_host_ns,
                    "status": action.status,
                    "audio_used": action.audio_used,
                }
                for action in self.pending_actions()
            ],
        }

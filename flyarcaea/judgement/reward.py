"""Reward and bounded timing bias built from *actual visible* judgements.

The model never derives a grade from a chart, a schedule, or a neural readout.
It consumes :class:`~flyarcaea.judgement.types.JudgementEvent` objects that came
from frames, matches them one-to-one against recently emitted touches, and only
then may adjust the touch-timing bias:

* EARLY -> next touch is delayed (positive bias);
* LATE  -> next touch is advanced (negative bias);
* FAR/LOST -> penalty, never a fabricated direction;
* confirmed blank floor taps -> separate penalty after HUD attribution;
* physical arc releases followed by verified continuation -> separate penalty;
* unassigned/missed or arc/ambiguous judgements -> logged, no timing training;
* `target_kind` (then legacy `kind`) decides timing capability: hold matches the
  scalar grade only; arc/sustain-in-sky/sky-lane inputs are never consumed by a
  floor judgement and never train tap timing.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
from math import isfinite
from typing import Any, Iterable

from .config import DEFAULT_LANES, RewardConfig
from .types import Direction, Grade, JudgementEvent, Position, RewardResult, TapRecord

# `_action_provenance` emits target_kind; older callers used kind.  Unknown
# kinds remain note-compatible so note_tap(...) tests and third-party records do
# not silently lose timing ability.
_SKY_KINDS = frozenset(
    {
        "arc",
        "arctap",
        "sky",
        "sky-lane",
        "sky_lane",
        "sky lane",
        "sustain",
        "sustain-arc",
        "sustain_arc",
        "sustain-in-sky",
        "sustain_in_sky",
        "sustain in sky",
    }
)
_HOLD_KINDS = frozenset({"hold", "long-hold", "long_hold"})
_TAP_KINDS = frozenset({"note", "tap"})


def _normalise_kind(value: Any) -> str:
    return str(value or "").strip().lower()


def _record_kind(record: dict[str, Any]) -> str:
    target = record.get("target_kind")
    if target is not None and str(target).strip():
        return _normalise_kind(target)
    return _normalise_kind(record.get("kind"))


def _action_kind(action: Any) -> str:
    target = getattr(action, "target_kind", None)
    if target is not None and str(target).strip():
        return _normalise_kind(target)
    return _normalise_kind(getattr(action, "kind", ""))


def _is_sky_kind(kind: Any) -> bool:
    return _normalise_kind(kind) in _SKY_KINDS


def _is_hold_kind(kind: Any) -> bool:
    return _normalise_kind(kind) in _HOLD_KINDS


def _timing_capable_kind(kind: Any) -> bool:
    normalised = _normalise_kind(kind)
    return normalised not in _SKY_KINDS and normalised not in _HOLD_KINDS


class RewardModel:
    """Deterministic reward + independently bounded touch-timing bias."""

    name = "flyarcaea.judgement.reward"

    def __init__(
        self,
        config: RewardConfig | None = None,
        *,
        lane_centres: Iterable[int] | None = None,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> None:
        self.config = config or RewardConfig()
        self._lane_centres = tuple(int(v) for v in (lane_centres or DEFAULT_LANES))
        self._frame_width = max(1, int(frame_width))
        self._frame_height = max(1, int(frame_height))
        self._taps: list[TapRecord] = []
        self._consumed: set[tuple[int, int]] = set()
        self._event_taps: dict[int, TapRecord] = {}
        self._seen_results: set[tuple[int, int]] = set()
        self._base_applied: set[int] = set()
        self._timing_applied: set[int] = set()
        self._bias_ms = 0.0
        self._floor_policy = False
        self._initial_bias_ms = 0.0
        self._timing_frozen = False
        self._counts: Counter[str] = Counter()
        self._results: deque[RewardResult] = deque(maxlen=max(1, self.config.max_log))
        self._reward_sum = 0.0
        self._blank_tap_penalty_sum = 0.0
        self._blank_taps: deque[dict[str, Any]] = deque(maxlen=max(1, self.config.max_log))
        self._arc_releases: dict[tuple[int, int], dict[str, Any]] = {}
        self._charged_arc_releases: set[tuple[int, int]] = set()
        self._early_arc_release_penalty_sum = 0.0
        self._early_arc_releases: deque[dict[str, Any]] = deque(maxlen=max(1, self.config.max_log))
        self._unassigned_misses: deque[dict[str, Any]] = deque(maxlen=max(1, self.config.max_log))
        self._unmatched_taps: deque[dict[str, Any]] = deque(maxlen=max(1, self.config.max_log))
        self._ambiguous: deque[dict[str, Any]] = deque(maxlen=max(1, self.config.max_log))
        self._last_judge_host_ns: int | None = None

    # ------------------------------------------------------------------- taps
    def note_action(self, action: Any) -> None:
        """Remember a scheduled down as a fallback until the actual send arrives."""

        try:
            phase = str(getattr(action, "phase", ""))
            if phase != "down":
                return
            contact_id = int(getattr(action, "contact_id", -1))
            if contact_id < 0:
                return
            sent_host_ns = int(getattr(action, "send_host_ns", 0) or 0)
            if sent_host_ns <= 0:
                return
            x = float(getattr(action, "x", 0.5))
            y = float(getattr(action, "y", 0.9))
            self._store_tap(
                TapRecord(
                    contact_id=contact_id,
                    sent_host_ns=sent_host_ns,
                    x_norm=x,
                    y_norm=y,
                    lane=self.lane_for_x(x),
                    phase="scheduled-down",
                    kind=_action_kind(action),
                    action_id=int(getattr(action, "action_id", -1)),
                    bias_ms=float(getattr(action, "bias_ms", 0.0) or 0.0),
                )
            )
        except Exception:  # noqa: BLE001 - reward must never stop the touch loop
            return

    def note_injected(self, record: dict[str, Any]) -> None:
        """Remember an actual injected DOWN or an eligible arc UP."""

        try:
            phase = str(record.get("phase", ""))
            if bool(record.get("shadow", False)):
                return
            if phase == "up":
                self._remember_arc_release(record)
                return
            if phase != "down":
                return
            contact_id = int(record.get("contact_id", -1))
            sent_host_ns = int(record.get("sent_host_ns", 0) or 0)
            if contact_id < 0 or sent_host_ns <= 0:
                return
            x = float(record.get("x", 0.5))
            y = float(record.get("y", 0.9))
            lane = self.lane_for_x(x)
            kind = _record_kind(record)
            action_id = record.get("action_id")
            track_key = record.get("track_key")
            eligible = (
                kind in _TAP_KINDS
                and type(record.get("contact_id")) is int
                and type(record.get("sent_host_ns")) is int
                and type(action_id) is int
                and action_id > 0
                and isinstance(track_key, (tuple, list))
                and len(track_key) == 2
                and track_key[0] in ("note", "tap")
                and type(track_key[1]) is int
                and track_key[1] > 0
                and isinstance(record.get("x"), (int, float))
                and not isinstance(record["x"], bool)
                and isinstance(record.get("y"), (int, float))
                and not isinstance(record["y"], bool)
                and lane is not None
                and 0.0 <= y <= 1.0
            )
            self._remove_scheduled(contact_id)
            self._store_tap(
                TapRecord(
                    contact_id=contact_id,
                    sent_host_ns=sent_host_ns,
                    x_norm=x,
                    y_norm=y,
                    lane=lane,
                    phase="injected-down",
                    kind=kind,
                    action_id=action_id,
                    bias_ms=float(record.get("bias_ms", 0.0) or 0.0),
                    event_error_ms=(
                        None
                        if record.get("event_error_ms") is None
                        else float(record["event_error_ms"])
                    ),
                    blank_tap_eligible=eligible,
                )
            )
            if eligible and record.get("blank_tap_candidate") is True:
                self.mark_blank_tap_candidate(contact_id, sent_host_ns)
        except Exception:  # noqa: BLE001
            return

    def _remember_arc_release(self, record: dict[str, Any]) -> None:
        contact_id = record.get("contact_id")
        sent_host_ns = record.get("sent_host_ns")
        track_key = record.get("track_key")
        arc_color = record.get("arc_color")
        action_id = record.get("action_id")
        release_mode = record.get("release_mode")
        if (
            _record_kind(record) != "arc"
            or type(contact_id) is not int
            or contact_id < 0
            or type(sent_host_ns) is not int
            or sent_host_ns <= 0
            or not isinstance(track_key, (tuple, list))
            or len(track_key) != 2
            or track_key[0] != "arc"
            or type(track_key[1]) is not int
            or track_key[1] <= 0
            or not isinstance(arc_color, str)
            or not arc_color.strip()
        ):
            return
        if release_mode == "pointer":
            affected = record.get("affected_contacts", (contact_id,))
            if not isinstance(affected, (tuple, list)) or tuple(affected) != (contact_id,):
                return
        elif release_mode is not None or type(action_id) is not int or action_id <= 0:
            return

        key = (contact_id, sent_host_ns)
        if key in self._charged_arc_releases or key in self._arc_releases:
            return
        self._arc_releases[key] = {
            "contact_id": contact_id,
            "sent_host_ns": sent_host_ns,
            "track_key": tuple(track_key),
            "arc_color": arc_color,
            "release_mode": release_mode,
            "action_id": action_id,
        }
        if len(self._arc_releases) > max(1, self.config.max_taps):
            del self._arc_releases[next(iter(self._arc_releases))]

    def mark_early_arc_release(self, contact_id: int, sent_host_ns: int) -> bool:
        """Charge a retained physical UP once after verified arc continuation."""

        if type(contact_id) is not int or type(sent_host_ns) is not int:
            return False
        key = (contact_id, sent_host_ns)
        release = self._arc_releases.pop(key, None)
        if release is None:
            return False
        self._charged_arc_releases.add(key)
        scalar = float(self.config.early_arc_release_penalty)
        self._early_arc_release_penalty_sum += scalar
        self._reward_sum += scalar
        self._counts["early_arc_releases"] += 1
        self._early_arc_releases.append({**release, "scalar": scalar, "reason": "early_arc_release"})
        return True

    def mark_blank_tap_candidate(self, contact_id: int, sent_host_ns: int) -> bool:
        """Mark a retained physical DOWN after gameplay vision confirms blank."""

        key = (contact_id, sent_host_ns)
        if key in self._consumed:
            return False
        for index, tap in enumerate(self._taps):
            if (tap.contact_id, tap.sent_host_ns) == key:
                if not tap.blank_tap_eligible or tap.blank_tap_candidate:
                    return False
                self._taps[index] = replace(tap, blank_tap_candidate=True)
                return True
        return False

    def cancel_blank_tap_candidates(self) -> None:
        """End blank-tap evidence at a scene boundary."""

        self._taps = [
            replace(tap, blank_tap_eligible=False, blank_tap_candidate=False)
            if tap.blank_tap_eligible
            else tap
            for tap in self._taps
        ]

    def note_tap(
        self,
        *,
        contact_id: int,
        sent_host_ns: int,
        x_norm: float,
        y_norm: float = 0.9,
        kind: str = "",
        phase: str = "injected-down",
        action_id: int | None = None,
        bias_ms: float = 0.0,
    ) -> TapRecord:
        """Public test/debug entry point for a real emitted touch."""

        tap = TapRecord(
            contact_id=int(contact_id),
            sent_host_ns=int(sent_host_ns),
            x_norm=float(x_norm),
            y_norm=float(y_norm),
            lane=self.lane_for_x(float(x_norm)),
            phase=phase,
            kind=_normalise_kind(kind),
            action_id=action_id,
            bias_ms=float(bias_ms),
        )
        self._store_tap(tap)
        return tap

    def _store_tap(self, tap: TapRecord) -> None:
        key = (tap.contact_id, tap.sent_host_ns)
        if any((item.contact_id, item.sent_host_ns) == key for item in self._taps):
            return
        self._taps.append(tap)
        if len(self._taps) > self.config.max_taps:
            del self._taps[: len(self._taps) - self.config.max_taps]

    def _remove_scheduled(self, contact_id: int) -> None:
        self._taps = [
            tap
            for tap in self._taps
            if not (tap.contact_id == contact_id and tap.phase == "scheduled-down")
        ]

    def lane_for_x(self, x_norm: float) -> int | None:
        if not (0.0 <= x_norm <= 1.0):
            return None
        true_x = x_norm * self._frame_width
        best_lane = None
        best_distance = float("inf")
        for index, centre in enumerate(self._lane_centres, start=1):
            distance = abs(true_x - centre)
            if distance < best_distance:
                best_lane = index
                best_distance = distance
        if best_distance <= max(40.0, self._frame_width * 0.07):
            return best_lane
        return None

    # ----------------------------------------------------------------- events
    def observe_events(
        self,
        events: Iterable[JudgementEvent],
        *,
        judge_host_ns: int | None = None,
    ) -> list[RewardResult]:
        """Consume a frame's events as one batch (so chords are one-to-one)."""

        batch = sorted(list(events), key=lambda item: (item.start_pts_ns, item.event_id, item.revision))
        if not batch:
            return []
        host_now = int(judge_host_ns if judge_host_ns is not None else batch[-1].last_seen_pts_ns)
        self._last_judge_host_ns = host_now

        directional = [
            event
            for event in batch
            if event.position is Position.FLOOR
            and event.grade is not Grade.LOST
            and event.direction is not None
        ]
        chord_ambiguous = len(directional) > 1

        consumed: set[tuple[int, int]] = set()
        results: list[RewardResult] = []
        for event in batch:
            key = (event.event_id, event.revision)
            if key in self._seen_results:
                continue
            self._seen_results.add(key)

            first_reward = event.event_id not in self._base_applied
            base = 0.0
            if first_reward:
                base = float(self.config.grade_reward.get(event.grade.value, 0.0))
                if event.position is Position.ARC:
                    base *= float(self.config.arc_reward_scale)
                self._base_applied.add(event.event_id)
            confidence = max(0.0, min(1.0, float(event.confidence)))
            scalar = base * (0.5 + 0.5 * confidence)

            tap = self._match_tap(event, host_now, consumed)
            attributed = tap is not None
            tap_age_ms = None
            if tap is not None:
                consumed.add((tap.contact_id, tap.sent_host_ns))
                self._consumed.add((tap.contact_id, tap.sent_host_ns))
                self._event_taps[event.event_id] = tap
                tap_age_ms = (host_now - tap.sent_host_ns) / 1e6

            timing_delta = 0.0
            timing_updated = False
            reason = ""
            unassigned = not attributed

            timing_eligible = (
                event.grade in (Grade.PURE, Grade.FAR)
                and event.direction is not None
                and event.position is Position.FLOOR
                and event.lane is not None
                and attributed
                and tap is not None
                and tap.phase == "injected-down"
                and _timing_capable_kind(tap.kind)
                and (not self._floor_policy or (tap.kind in _TAP_KINDS and tap.lane == event.lane))
                and event.confidence >= self.config.min_event_confidence
                and event.direction_confidence >= self.config.min_direction_confidence
                and not chord_ambiguous
                and event.event_id not in self._timing_applied
            )
            if timing_eligible and self._timing_frozen:
                reason = "timing_frozen"
            elif timing_eligible:
                step = (
                    self.config.pure_step_ms
                    if event.grade is Grade.PURE
                    else self.config.far_step_ms
                )
                sign = 1.0 if event.direction is Direction.EARLY else -1.0
                delta = sign * step * max(0.25, confidence)
                delta = max(-self.config.max_update_ms, min(self.config.max_update_ms, delta))
                self._bias_ms = self._clamp_bias(self._bias_ms + delta)
                self._timing_applied.add(event.event_id)
                timing_delta = delta
                timing_updated = True
                reason = "timing_updated_early" if sign > 0 else "timing_updated_late"
            elif event.grade is Grade.LOST:
                reason = "unassigned_miss" if not attributed else "lost_penalty"
            elif event.position is Position.ARC:
                reason = "arc_tick_no_timing_training"
            elif chord_ambiguous and event.direction is not None:
                reason = "ambiguous_chord_direction"
            elif event.direction is None:
                reason = "attributed_no_direction" if attributed else "unassigned_no_direction"
            elif not attributed:
                reason = "unassigned_no_timing_update"
            elif tap is not None and _is_hold_kind(tap.kind):
                reason = "hold_no_timing_update"
            elif event.direction_confidence < self.config.min_direction_confidence:
                reason = "low_confidence_direction"
            elif event.confidence < self.config.min_event_confidence:
                reason = "low_confidence_grade"
            else:
                reason = "no_timing_update"

            if unassigned and event.position is Position.FLOOR:
                self._unassigned_misses.append(
                    {
                        "event_id": event.event_id,
                        "grade": event.grade.value,
                        "direction": event.direction.value if event.direction else None,
                        "position": event.position.value,
                        "lane": event.lane,
                        "pts_ns": event.last_seen_pts_ns,
                        "reason": reason,
                    }
                )
            if event.position is Position.ARC:
                self._ambiguous.append(
                    {
                        "event_id": event.event_id,
                        "kind": "arc_tick_no_tap_attribution",
                    }
                )
            if event.position is Position.ARC and event.direction is not None:
                self._ambiguous.append(
                    {
                        "event_id": event.event_id,
                        "kind": "arc_timing_not_trained",
                        "direction": event.direction.value,
                    }
                )
            if chord_ambiguous and event.direction is not None:
                self._ambiguous.append(
                    {
                        "event_id": event.event_id,
                        "kind": "chord_direction_ambiguous",
                    }
                )

            result = RewardResult(
                event_id=event.event_id,
                revision=event.revision,
                grade=event.grade,
                direction=event.direction,
                confidence=confidence,
                scalar=scalar,
                attributed=attributed,
                contact_id=tap.contact_id if tap is not None else None,
                tap_age_ms=tap_age_ms,
                timing_bias_delta_ms=timing_delta,
                timing_bias_ms=self._bias_ms,
                timing_updated=timing_updated,
                reason=reason,
                unassigned=unassigned,
            )
            self._results.append(result)
            self._reward_sum += result.scalar
            self._counts[f"grade_{event.grade.value}"] += 1
            self._counts[f"position_{event.position.value}"] += 1
            if event.direction is not None:
                self._counts[f"direction_{event.direction.value}"] += 1
            if attributed:
                self._counts["attributed"] += 1
            else:
                self._counts["unassigned"] += 1
            if timing_updated:
                self._counts["timing_updates"] += 1
            results.append(result)
        return results

    def expire_taps(
        self, now_host_ns: int, *, blank_observed_since_ns: int | None = None
    ) -> None:
        """Expire taps after attribution and charge blanks during observed gameplay."""

        cutoff = int(now_host_ns) - int(
            (self.config.attribution_window_ms + 1000.0) * 1e6
        )
        keep: list[TapRecord] = []
        for tap in self._taps:
            if tap.sent_host_ns >= cutoff:
                keep.append(tap)
                continue
            key = (tap.contact_id, tap.sent_host_ns)
            if key not in self._consumed:
                self._unmatched_taps.append(
                    {
                        "contact_id": tap.contact_id,
                        "sent_host_ns": tap.sent_host_ns,
                        "lane": tap.lane,
                        "phase": tap.phase,
                        "kind": tap.kind,
                    }
                )
                self._consumed.add(key)
                self._counts["unmatched_taps"] += 1
                if (
                    tap.blank_tap_candidate
                    and blank_observed_since_ns is not None
                    and blank_observed_since_ns <= tap.sent_host_ns
                    and self.config.blank_tap_penalty < 0.0
                ):
                    scalar = self.config.blank_tap_penalty
                    self._blank_tap_penalty_sum += scalar
                    self._reward_sum += scalar
                    self._counts["blank_taps"] += 1
                    self._blank_taps.append(
                        {
                            "contact_id": tap.contact_id,
                            "action_id": tap.action_id,
                            "sent_host_ns": tap.sent_host_ns,
                            "lane": tap.lane,
                            "kind": tap.kind,
                            "scalar": scalar,
                        }
                    )
        self._taps = keep

    # ---------------------------------------------------------------- matching
    def _match_tap(
        self,
        event: JudgementEvent,
        judge_host_ns: int,
        already_consumed: set[tuple[int, int]],
    ) -> TapRecord | None:
        # Arc/sky ticks are sustained and their touch attribution is ambiguous;
        # they must never consume a floor tap or train tap timing.
        if event.position is Position.ARC:
            return None
        # A direction can be detected one or two frames after the grade word.
        # Reuse the tap already attributed to this event instead of dropping the
        # late revision as "unassigned".
        stored = self._event_taps.get(event.event_id)
        if stored is not None:
            if event.position is Position.FLOOR and _is_sky_kind(stored.kind):
                return None
            return stored
        window_ns = int(self.config.attribution_window_ms * 1e6)
        allowed_negative = 0 if self._floor_policy else int(80e6)
        candidates: list[TapRecord] = []
        for tap in self._taps:
            key = (tap.contact_id, tap.sent_host_ns)
            if tap.phase != "injected-down":
                continue
            # A floor judgement may share a mapped lane x with an arc / sky
            # sustain, but it must not consume that physical input at all.
            if _is_sky_kind(tap.kind):
                continue
            if key in already_consumed or key in self._consumed:
                continue
            age = judge_host_ns - tap.sent_host_ns
            if -allowed_negative <= age <= window_ns:
                candidates.append(tap)
        if not candidates:
            return None

        if event.position is Position.FLOOR and event.lane is not None:
            same_lane = [tap for tap in candidates if tap.lane == event.lane]
            if same_lane:
                candidates = same_lane
            elif any(tap.lane is not None for tap in candidates):
                # We know the expected lane and no recent touch was there; do not
                # silently attribute a chord partner to the wrong lane.
                return None

        target = judge_host_ns - int(self.config.expected_latency_ms * 1e6)
        candidates.sort(
            key=lambda tap: (
                abs(tap.sent_host_ns - target),
                0 if tap.phase == "injected-down" else 1,
            )
        )
        return candidates[0]

    # ----------------------------------------------------------------- summary
    @property
    def timing_bias_ms(self) -> float:
        return self._bias_ms

    def bias_ms(self) -> float:
        return self._bias_ms

    def _clamp_bias(self, value: float) -> float:
        limit = abs(float(self.config.max_bias_ms))
        return float(max(-limit, min(limit, value)))

    def configure_floor_timing(self, state: dict[str, Any] | None, *, frozen: bool) -> None:
        """Start an episode with a validated ordinary-floor-tap timing seed."""
        if self._taps or self._seen_results:
            raise RuntimeError("timing policy must be configured before the first touch or judgement")
        bias = 0.0
        if state is not None:
            if (not isinstance(state, dict) or type(state.get("schema_version")) is not int
                    or state["schema_version"] != 1 or state.get("policy") != "floor_tap_timing"):
                raise ValueError("unsupported floor tap timing checkpoint")
            bias = state.get("bias_ms")
            if (type(bias) not in (int, float) or not isfinite(bias)
                    or abs(bias) > self.config.max_bias_ms):
                raise ValueError(f"bias_ms must be finite and within ±{self.config.max_bias_ms:g} ms")
        self._floor_policy = True
        self._timing_frozen = frozen
        self._initial_bias_ms = self._bias_ms = float(bias)

    def floor_timing_state(self) -> dict[str, Any]:
        if not self._floor_policy:
            raise RuntimeError("floor tap timing checkpoint mode is not configured")
        return {
            "schema_version": 1, "policy": "floor_tap_timing",
            "bias_ms": self._bias_ms, "initial_bias_ms": self._initial_bias_ms,
            "timing_updates": self._counts["timing_updates"], "frozen": self._timing_frozen,
        }

    def reset(self) -> None:
        self._taps.clear()
        self._consumed.clear()
        self._event_taps.clear()
        self._seen_results.clear()
        self._base_applied.clear()
        self._timing_applied.clear()
        self._bias_ms = self._initial_bias_ms
        self._counts.clear()
        self._results.clear()
        self._reward_sum = 0.0
        self._blank_tap_penalty_sum = 0.0
        self._blank_taps.clear()
        self._arc_releases.clear()
        self._charged_arc_releases.clear()
        self._early_arc_release_penalty_sum = 0.0
        self._early_arc_releases.clear()
        self._unassigned_misses.clear()
        self._unmatched_taps.clear()
        self._ambiguous.clear()

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "timing_bias_ms": round(self._bias_ms, 4),
            "bias_limit_ms": float(self.config.max_bias_ms),
            "counts": dict(sorted(self._counts.items())),
            "reward_sum": round(self._reward_sum, 4),
            "blank_tap_count": int(self._counts.get("blank_taps", 0)),
            "blank_tap_penalty_sum": round(self._blank_tap_penalty_sum, 4),
            "recent_blank_taps": list(self._blank_taps)[-20:],
            "early_arc_release_count": int(self._counts.get("early_arc_releases", 0)),
            "early_arc_release_penalty_sum": round(self._early_arc_release_penalty_sum, 4),
            "recent_early_arc_releases": list(self._early_arc_releases)[-20:],
            "timing_updates": int(self._counts.get("timing_updates", 0)),
            "unassigned_misses": list(self._unassigned_misses),
            "unmatched_taps": list(self._unmatched_taps),
            "ambiguous": list(self._ambiguous),
            "recent": [item.to_dict() for item in list(self._results)[-20:]],
            "taps_tracked": len(self._taps),
        }


__all__ = ["RewardModel"]

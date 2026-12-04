"""FlyWire contact gating and output-only Android injection.

``ContactGate`` is authoritative: an observation is only a request.  This module
turns only gate-confirmed contacts into scheduled Android calls, using host time
for the injection deadline.  If injection is not explicitly enabled it records
the would-be call and never touches the session.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from typing import Any

from .clock import MediaClock
from .control import ContactController, ScheduledAction

_MISSED_UP_RELEASE = "safety_release_missed_up"


@dataclass(slots=True)
class GatedEvent:
    contact_id: int
    phase: str
    x: float
    y: float
    event_sim_ms: float
    event_host_ns: int
    action: ScheduledAction | None
    queued_host_ns: int
    advance_started_host_ns: int | None = None
    advance_finished_host_ns: int | None = None
    advance_sim_from_ms: float | None = None
    advance_sim_target_ms: float | None = None
    integrated_steps: int | None = None


@dataclass(slots=True)
class _Injection:
    gated: GatedEvent
    send_host_ns: int
    enqueued_host_ns: int
    deadline_host_ns: int
    status: str = "pending"
    injected_host_ns: int | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class SceneContactRecovery:
    kept_ids: tuple[int, ...]
    released_ids: tuple[int, ...]
    released_count: int
    fallback: bool


def _action_provenance(action: ScheduledAction | None) -> dict[str, Any]:
    if action is None:
        return {}
    tail_source = getattr(action, "hold_tail_source_pts_ns", None)
    return {
        "action_id": getattr(action, "action_id", None),
        "track_key": getattr(action, "track_key", None),
        "arc_color": getattr(action, "arc_color", None),
        "target_kind": getattr(action, "kind", None),
        "target_media_ns": getattr(action, "target_media_ns", None),
        "vision_media_ns": getattr(action, "vision_media_ns", None),
        "audio_used": bool(getattr(action, "audio_used", False)),
        "audio_delta_ms": float(getattr(action, "audio_delta_ms", 0.0) or 0.0),
        "fusion_source": getattr(action, "fusion_source", None),
        "bias_ms": float(getattr(action, "bias_ms", 0.0) or 0.0),
        **({"hold_tail_source_pts_ns": tail_source} if tail_source is not None else {}),
    }


def arc_move_limit(elapsed_ns: int, *, recovering: bool = False) -> float:
    limit = 0.08 + 2.5 * max(0, elapsed_ns) / 1e9
    return min(0.18, limit) if recovering else limit


def _event_point(event: GatedEvent, previous: tuple[float, float, int] | None) -> tuple[float, float]:
    if (previous is not None and event.phase == "up"
            and getattr(event.action, "kind", None) in ("arc", "arctap")):
        return previous[:2]
    return event.x, event.y


class NeuralGate:
    """Adapter from scheduled actions to the sibling incremental runtime."""

    def __init__(
        self,
        runtime: Any,
        latencies: tuple[float, ...] | list[float],
        *,
        tolerance_ms: float = 3.0,
        late_policy: str = "immediate",
        channels: int = 8,
    ) -> None:
        from flyarcaea.neural_runtime import ContactGate

        self.runtime = runtime
        self.latencies = tuple(float(value) for value in latencies)
        self.channels = int(channels)
        self.gate = ContactGate(
            runtime,
            self.latencies,
            tolerance_ms=float(tolerance_ms),
            late_policy=late_policy,
        )
        self.counts: dict[str, int] = {}
        self.errors: list[str] = []

    def count(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def error(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) > 100:
            del self.errors[:-100]

    def reset(self) -> None:
        """Discard pending gate observations for a new gameplay arm."""

        self.gate.reset()
        self.count("gate_reset")

    def reset_at(self, clock: MediaClock, now_host_ns: int) -> None:
        """Clear gate *and* the runtime, then fast-forward quiescently.

        ``ContactGate.reset()`` only clears its own pending state; carry-over
        cues in the incremental runtime would otherwise reproduce after a new
        arm (e.g. an old cue at 100 ms feeding a new contact planned at 101 ms).
        """

        self.gate.reset()
        self.runtime.reset()
        sim_ms = clock.host_ns_to_sim_ms(now_host_ns)
        if sim_ms is not None and sim_ms > 0:
            # Runtime is at rest with no cues after reset; this is the existing
            # fast quiescent advancement, not a step-by-step replay.
            self.runtime.advance_to(float(sim_ms))
        self.count("runtime_reset")
        self.count("gate_reset")

    def observe_action(self, action: ScheduledAction, clock: MediaClock) -> bool:
        from flyarcaea.neural_runtime import Observation, ObservationTooLate

        sim_ms = clock.media_to_sim_ms(action.target_media_ns)
        if sim_ms is None:
            self.error("clock has no media epoch")
            return False
        try:
            observation = Observation(
                t_ms=float(sim_ms),
                contact_id=int(action.contact_id),
                phase=action.phase,  # type: ignore[arg-type]
                x=float(action.x),
                y=float(action.y),
                channel=int(action.channel),
            )
            self.gate.observe(observation)
        except ObservationTooLate as error:
            self.error(f"late observation {action.contact_id}/{action.phase}: {error}")
            self.count("late_observation")
            return False
        except Exception as error:  # noqa: BLE001 - one bad action must not stop the loop
            self.error(f"observe failed {action.contact_id}/{action.phase}: {error}")
            return False
        action.gate_t_ms = float(sim_ms)
        self.count("observations")
        self.count(f"observations_{action.phase}")
        return True

    def advance(
        self,
        clock: MediaClock,
        now_host_ns: int,
        controller: ContactController,
        *,
        ahead_ms: float,
    ) -> list[GatedEvent]:
        if not clock.ready:
            return []
        sim_now = clock.host_ns_to_sim_ms(now_host_ns)
        if sim_now is None:
            return []
        target = sim_now + max(0.0, float(ahead_ms))
        # Never move the runtime's clock backwards; ContactGate.advance_to
        # handles a no-op advance.  A large stall is allowed through, but the
        # late policy above makes the resulting shifted observations explicit.
        start_sim = float(self.runtime.clock_ms)
        steps_before = getattr(self.runtime, "integrated_steps", None)
        advance_started = time.monotonic_ns()
        try:
            contacts = self.gate.advance_to(target)
        except Exception as error:  # noqa: BLE001
            self.error(f"runtime advance failed: {error}")
            return []
        advance_finished = time.monotonic_ns()
        steps_after = getattr(self.runtime, "integrated_steps", None)
        steps = None
        if steps_before is not None and steps_after is not None:
            steps = steps_after - steps_before
        self.count("advanced")
        emitted = []
        for contact in contacts:
            event_host = clock.sim_ms_to_host_ns(float(contact.t_ms))
            if event_host is None:
                self.error("gate contact has no host mapping")
                continue
            action = controller.match_action(
                int(contact.contact_id), str(contact.phase), float(contact.t_ms)
            )
            if action is None:
                self.count("unmatched_contact")
                self.count(f"unmatched_{contact.phase}")
                continue
            controller.note_gate_event(
                int(contact.contact_id), str(contact.phase), event_host, action
            )
            self.count("gated")
            self.count(f"gated_{contact.phase}")
            emitted.append(
                GatedEvent(
                    contact_id=int(contact.contact_id),
                    phase=str(contact.phase),
                    x=float(contact.x),
                    y=float(contact.y),
                    event_sim_ms=float(contact.t_ms),
                    event_host_ns=int(event_host),
                    action=action,
                    queued_host_ns=int(now_host_ns),
                    advance_started_host_ns=advance_started,
                    advance_finished_host_ns=advance_finished,
                    advance_sim_from_ms=start_sim,
                    advance_sim_target_ms=target,
                    integrated_steps=steps,
                )
            )
        if self.gate.missed:
            for phase, count in self.gate.missed.items():
                self.counts[f"missed_{phase}"] = int(count)
        return emitted

    def status(self) -> dict[str, Any]:
        return {
            "clock_ms": round(float(self.runtime.clock_ms), 3),
            "pending": int(self.gate.pending_count),
            "missed": dict(self.gate.missed),
            "late_observations": int(self.gate.late_observations),
            "latencies_ms": list(self.latencies),
            "counts": dict(self.counts),
            "errors": list(self.errors),
        }


class TouchInjector:
    """Host-timed, output-only contact injection queue."""

    def __init__(
        self,
        session: Any,
        controller: ContactController,
        *,
        enabled: bool,
        lead_ms: float = 20.0,
        max_lateness_ms: float = 120.0,
        dispatch_on_readout: bool = False,
    ) -> None:
        self.session = session
        self.controller = controller
        self.enabled = bool(enabled)
        self.armed = False
        self.lead_ms = float(lead_ms)
        self.max_lateness_ms = float(max_lateness_ms)
        self.dispatch_on_readout = dispatch_on_readout
        self._queue: list[_Injection] = []
        self.active: set[int] = set()
        self._physical_points: dict[int, tuple[float, float, int]] = {}
        self._shadow_points: dict[int, tuple[float, float, int]] = {}
        self.counts: dict[str, int] = {}
        self.errors: list[str] = []
        self.sent: list[dict[str, Any]] = []
        self.safety_events: list[dict[str, Any]] = []
        self.released_all = False
        self.release_write_error: str | None = None

    def count(self, name: str, amount: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(amount)

    def error(self, message: str) -> None:
        self.errors.append(message)
        if len(self.errors) > 100:
            del self.errors[:-100]

    def enqueue(self, events: list[GatedEvent], now_host_ns: int) -> None:
        if self.enabled and not self.armed:
            # Never build a physical schedule before the gameplay-only arm.
            self.count("prearm_skipped", len(events))
            return
        for event in events:
            contact = self.controller.contacts.get(event.contact_id)
            if getattr(contact, "reason", None) == _MISSED_UP_RELEASE:
                self.count("safety_released_event")
                continue
            send_host = event.event_host_ns - int(self.lead_ms * 1e6)
            if self.dispatch_on_readout:
                # Shadow may use a virtual clock; physical gate completion is
                # on the same monotonic clock as the Android socket write.
                send_host = (event.advance_finished_host_ns
                             if self.enabled and event.advance_finished_host_ns is not None
                             else now_host_ns)
            injection = _Injection(
                gated=event,
                send_host_ns=send_host,
                enqueued_host_ns=int(now_host_ns),
                deadline_host_ns=send_host,
            )
            self._queue.append(injection)
            self.count("queued")
            self.count(f"queued_{event.phase}")
        self._queue.sort(key=lambda item: (item.send_host_ns, item.gated.event_host_ns))

    def due(self, host_ns: int) -> bool:
        return bool(self._queue and self._queue[0].send_host_ns <= host_ns)

    def flush(
        self,
        now_host_ns: int,
        *,
        shadow_arc_down_before_ns: int | None = None,
        shadow_arc_downs_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Dispatch due events, optionally ordering replay arc births against vision."""

        if self.enabled and (shadow_arc_down_before_ns is not None or shadow_arc_downs_only):
            raise ValueError("Video-receipt ordering is available only to the shadow injector")
        order_arc_downs = shadow_arc_down_before_ns is not None or shadow_arc_downs_only
        if not self._queue:
            return []
        sent_before = len(self.sent)
        remaining: list[_Injection] = []
        for injection in self._queue:
            if injection.status != "pending":
                continue
            event = injection.gated
            arc_down = order_arc_downs and event.phase == "down" and getattr(event.action, "kind", None) == "arc"
            if shadow_arc_downs_only and not arc_down:
                remaining.append(injection)
                continue
            if injection.send_host_ns > now_host_ns:
                remaining.append(injection)
                continue
            if event.action is not None and event.action.status == "canceled":
                injection.status = "canceled"
                self.count("canceled_action")
                self.count(f"canceled_{event.phase}")
                continue
            if event.phase == "down" and now_host_ns - event.event_host_ns > int(self.max_lateness_ms * 1e6):
                injection.status = "dropped_stale_down"
                self.count("dropped_stale_down")
                if event.action is not None:
                    event.action.status = "dropped_stale"
                continue
            if (arc_down and shadow_arc_down_before_ns is not None
                    and injection.send_host_ns >= shadow_arc_down_before_ns):
                remaining.append(injection)
                continue
            if event.phase == "move" and now_host_ns - event.event_host_ns > int(self.max_lateness_ms * 1e6):
                injection.status = "dropped_stale_move"
                self.count("dropped_stale_move")
                if event.action is not None:
                    event.action.status = "dropped_stale"
                continue
            if event.phase != "down" and event.contact_id not in self.active:
                # A move/up that arrives before its down is kept briefly; the
                # gate emits in spike order but runtime scheduling may race.
                if now_host_ns - event.event_host_ns > int(self.max_lateness_ms * 1e6):
                    injection.status = "dropped_no_down"
                    self.count("dropped_no_down")
                    continue
                injection.send_host_ns = now_host_ns + 2_000_000
                remaining.append(injection)
                continue
            if not self.enabled:
                # Observe-only still follows the contact lifecycle so move/up
                # telemetry is meaningful and does not look like lost fingers.
                if self._drop_arc_jump(event, now_host_ns, shadow=True):
                    injection.status = event.action.status
                    continue
                injection.status = "observe_only"
                self.count("would_inject")
                self.count(f"would_inject_{event.phase}")
                x, y = _event_point(event, self._shadow_points.get(event.contact_id))
                if event.phase in ("down", "move"):
                    self._shadow_points[event.contact_id] = (x, y, now_host_ns)
                resumed = False
                if event.phase == "down":
                    self.active.add(event.contact_id)
                    self.controller.confirm_down(event.contact_id, now_host_ns)
                elif event.phase == "up":
                    self.active.discard(event.contact_id)
                    self._shadow_points.pop(event.contact_id, None)
                    self.controller.confirm_up(event.contact_id, now_host_ns)
                elif event.phase == "move":
                    resumed = self._resume_arc_recovery(event.contact_id)
                if event.action is not None:
                    event.action.status = "would_inject"
                error_ms = (now_host_ns - event.event_host_ns) / 1e6
                self.sent.append(
                    {
                        "contact_id": event.contact_id,
                        "phase": event.phase,
                        "target_host_ns": event.event_host_ns,
                        "send_deadline_host_ns": injection.send_host_ns,
                        "sent_host_ns": int(now_host_ns),
                        "scheduled_error_ms": round(
                            (now_host_ns - injection.send_host_ns) / 1e6, 3
                        ),
                        "event_error_ms": round(error_ms, 3),
                        "deadline_miss_ms": round(error_ms, 3),
                        "call_ms": 0.0,
                        "x": x,
                        "y": y,
                        "shadow": True,
                        **({"arc_recovery_resumed": True} if resumed else {}),
                        **_action_provenance(event.action),
                    }
                )
                if now_host_ns > event.event_host_ns:
                    self.count("deadline_miss")
                    self.count(f"deadline_miss_{event.phase}")
                continue
            if not self.armed:
                # Capability is present but gameplay has not been visually
                # confirmed (or was lost).  Never send and never leave a shadow
                # contact in the physical active set.
                injection.status = "disarmed"
                self.count("disarmed_event")
                self.count(f"disarmed_{event.phase}")
                if event.action is not None:
                    event.action.status = "disarmed"
                continue
            tap_release_ns = self._tap_release_not_before(event)
            if tap_release_ns is not None and now_host_ns < tap_release_ns:
                injection.send_host_ns = tap_release_ns
                remaining.append(injection)
                self.count("tap_up_deferred_min_dwell")
                continue
            self._inject(injection, now_host_ns)
        # Only the not-yet-due items survive; previously completed items must not
        # be prepended from the original list (that duplicated the queue every
        # loop and could re-send old touches).
        self._queue = remaining
        self._queue.sort(key=lambda item: (item.send_host_ns, item.gated.event_host_ns))
        sent_now = self.sent[sent_before:]
        if len(self.sent) > 5000:
            del self.sent[:-5000]
        return sent_now

    def _tap_release_not_before(self, event: GatedEvent) -> int | None:
        if event.phase != "up" or getattr(event.action, "reason", None) != "tap_hold":
            return None
        previous = self._physical_points.get(event.contact_id)
        if previous is None:
            return None
        # A late graph batch can deliver both authorized phases together.
        # Allow one 60 Hz frame of physical press, bounded by the configured hold.
        dwell_ms = min(1000.0 / 60.0, float(self.controller.tap_hold_ms))
        return previous[2] + int(math.ceil(dwell_ms * 1e6))

    def _inject(self, injection: _Injection, now_host_ns: int) -> None:
        event = injection.gated
        started = time.monotonic_ns()
        if self._drop_arc_jump(event, started):
            injection.status = event.action.status
            return
        x, y = _event_point(event, self._physical_points.get(event.contact_id))
        try:
            self._touch(event.phase, event.contact_id, x, y)
        except Exception as error:  # noqa: BLE001
            injection.status = "error"
            injection.error = str(error)
            self.error(f"{event.contact_id}/{event.phase}: {error}")
            self.count("injection_error")
            if event.action is not None:
                event.action.status = "injection_error"
            if event.phase == "up":
                # A failed release must not leave Android fingers down.  This
                # may release other concurrently active contacts, which is the
                # safe choice for a live game.
                self.count("up_failure_release")
                released = self._emergency_release()
                self.controller.force_close_active("up_injection_failed")
                self.safety_events.append(
                    {
                        "contact_id": event.contact_id,
                        "phase": event.phase,
                        "reason": "up_injection_failed",
                        "released": int(released),
                        "host_ns": int(now_host_ns),
                    }
                )
            return
        finished = time.monotonic_ns()
        injection.injected_host_ns = finished
        injection.status = "sent"
        self.controller.counts["injected"] = self.controller.counts.get("injected", 0) + 1
        self.controller.counts[f"injected_{event.phase}"] = (
            self.controller.counts.get(f"injected_{event.phase}", 0) + 1
        )
        if event.action is not None:
            event.action.injected_host_ns = finished
            event.action.status = "injected"
        tap_down = self._physical_points.get(event.contact_id) if event.phase == "up" else None
        if event.phase in ("down", "move"):
            self._physical_points[event.contact_id] = (x, y, finished)
        if event.phase == "down":
            self.active.add(event.contact_id)
            self.controller.confirm_down(event.contact_id, finished)
        elif event.phase == "up":
            self.active.discard(event.contact_id)
            self._physical_points.pop(event.contact_id, None)
            self.controller.confirm_up(event.contact_id, finished)
        recovered_arc = event.phase == "move" and self._resume_arc_recovery(event.contact_id)
        send_deadline = injection.deadline_host_ns
        record = {
            "contact_id": event.contact_id,
            "phase": event.phase,
            "target_host_ns": event.event_host_ns,
            "send_deadline_host_ns": send_deadline,
            "sent_host_ns": finished,
            "scheduled_error_ms": round((finished - send_deadline) / 1e6, 3),
            "event_error_ms": round((finished - event.event_host_ns) / 1e6, 3),
            "deadline_miss_ms": round((finished - event.event_host_ns) / 1e6, 3),
            "call_ms": round((finished - started) / 1e6, 3),
            "x": x,
            "y": y,
            **_action_provenance(event.action),
        }
        ready = event.advance_finished_host_ns
        if ready is not None:
            record.update(readout_ready_host_ns=ready, send_start_host_ns=started,
                          readout_to_send_ms=(started - ready) / 1e6,
                          planned_wait_ms=max(0, send_deadline - ready) / 1e6)
        if tap_down is not None and getattr(event.action, "reason", None) == "tap_hold":
            record["physical_dwell_ms"] = round((finished - tap_down[2]) / 1e6, 3)
        if recovered_arc:
            record["arc_recovery_resumed"] = True
        self.sent.append(record)
        if finished > event.event_host_ns:
            self.count("deadline_miss")
            self.count(f"deadline_miss_{event.phase}")
        self.count("injected")
        self.count(f"injected_{event.phase}")
        self.count("injection_calls")

    def _resume_arc_recovery(self, contact_id: int) -> bool:
        contact = self.controller.contacts.get(contact_id)
        if getattr(contact, "arc_recovery_since_ns", None) is None:
            return False
        contact.arc_recovery_since_ns = None
        self.count("arc_recovery_resumed")
        return True

    def _drop_arc_jump(self, event: GatedEvent, now_host_ns: int, *, shadow: bool = False) -> bool:
        action = event.action
        if event.phase != "move" or getattr(action, "kind", None) != "arc":
            return False
        contact = self.controller.contacts.get(event.contact_id)
        recovery_since = getattr(contact, "arc_recovery_since_ns", None)
        if (recovery_since is not None
                and now_host_ns - recovery_since >= int(self.controller.lost_grace_ms * 1e6)):
            # A queued MOVE can become due before vision asks for the timeout UP.
            action.status = "dropped_arc_recovery_timeout"
            self.count("arc_recovery_expired_move")
            self.controller.drop("arc_recovery_expired_move", contact_id=event.contact_id,
                                 action_id=action.action_id, host_ns=now_host_ns)
            return True
        points = self._shadow_points if shadow else self._physical_points
        previous = points.get(event.contact_id)
        if previous is None:
            return False
        x, y, sent_host_ns = previous
        elapsed_ns = max(0, now_host_ns - sent_host_ns)
        recovering = recovery_since is not None
        distance = math.hypot(event.x - x, event.y - y)
        limit = arc_move_limit(elapsed_ns, recovering=recovering)
        if distance <= limit:
            return False
        if recovering and distance <= arc_move_limit(elapsed_ns):
            self.count("arc_recovery_jump_blocked")
        action.status = "dropped_arc_jump"
        self.controller.drop(
            "arc_jump",
            contact_id=event.contact_id,
            action_id=action.action_id,
            track_key=action.track_key,
            arc_color=getattr(action, "arc_color", None),
            host_ns=now_host_ns,
            elapsed_ms=round(elapsed_ns / 1e6, 3),
            recovering=recovering,
            distance=round(distance, 4),
            limit=round(limit, 4),
            from_xy=(x, y),
            to_xy=(event.x, event.y),
        )
        return True

    def _touch(self, phase: str, contact_id: int, x: float, y: float) -> Any:
        if self.session is None:
            raise RuntimeError("no live session")
        touch = getattr(self.session, "touch", None)
        if touch is not None and all(hasattr(touch, name) for name in ("down", "move", "up")):
            method = getattr(touch, phase)
            if phase == "up":
                return method(contact_id, x, y, normalized=True)
            return method(contact_id, x, y, normalized=True)
        method = getattr(self.session, "touch", None)
        if callable(method):
            # Accepted fallback for a transport whose session exposes one call.
            parameters = list(inspect.signature(method).parameters)
            if parameters[:4] == ["contact_id", "phase", "x", "y"]:
                return method(contact_id, phase, x, y)
            if parameters[:4] == ["phase", "contact_id", "x", "y"]:
                return method(phase, contact_id, x, y)
            return method(contact_id, phase, x, y)
        raise RuntimeError("session has no touch controller")

    def set_armed(self, armed: bool, now_host_ns: int, reason: str = "gameplay") -> None:
        """Enable/disable physical injection without changing the capability."""

        armed = bool(armed)
        if armed == self.armed:
            if not armed:
                self._queue.clear()
                self.active.clear()
                self._physical_points.clear()
                self._shadow_points.clear()
            return
        if armed:
            # false -> true: discard every pre-arm event and any shadow state.
            self._queue.clear()
            self.active.clear()
            self._physical_points.clear()
            self._shadow_points.clear()
            if self.enabled:
                self._emergency_release(reason="prearm_clear")
            self.count("arm")
            self.armed = True
            return
        if self.enabled:
            self._emergency_release(reason=f"disarm:{reason}")
            self.controller.force_close_active(f"disarm:{reason}")
        self._queue.clear()
        self.active.clear()
        self._physical_points.clear()
        self._shadow_points.clear()
        self.armed = False
        self.count("disarmed")

    def last_physical_point(self, contact_id: int) -> tuple[float, float, int] | None:
        """Return the normalized point and send time of the last successful packet."""
        return self._physical_points.get(contact_id)

    def recover_scene_contacts(self, keep_ids: set[int]) -> SceneContactRecovery:
        """Discard prior work and preserve verified pointers on brief scene recovery.

        The caller reconciles controller/gate state and continues the active
        authorization. Explicit disarm and emergency shutdown still release all.
        """
        self.count("scene_recovery_discarded", len(self._queue))
        self._queue.clear()
        if not self.enabled or not self.armed:
            return SceneContactRecovery((), (), 0, False)

        physical_ids = set(self.active)
        released: set[int] = set()
        fallback = False
        try:
            touch = self.session.touch
            physical_ids = set(touch.active)
            release_one = touch.up
            if not callable(release_one):
                raise TypeError("touch controller has no per-pointer UP")
            kept = physical_ids & self.active & self._physical_points.keys() & keep_ids
            for contact_id in sorted(physical_ids - kept):
                # The transport uses its last successfully sent pixel point.
                release_one(contact_id)
                released.add(contact_id)
        except Exception as error:  # noqa: BLE001
            self.error(f"scene recovery pointer release: {error}")
            remaining = physical_ids - released
            bulk_count = self._emergency_release(reason="scene_recovery")
            released_count = len(released) + bulk_count
            if bulk_count == len(remaining):
                released.update(remaining)
            kept = set()
            fallback = True
            self.count("scene_recovery_fallback")
        else:
            released_count = len(released)
            self.active.intersection_update(kept)
            self._physical_points = {pointer: self._physical_points[pointer] for pointer in kept}

        self.count("scene_recovery_kept", len(kept))
        self.count("scene_recovery_released", released_count)
        return SceneContactRecovery(tuple(sorted(kept)), tuple(sorted(released)), released_count, fallback)

    def enforce_release_deadline(
        self,
        now_host_ns: int,
        controller: ContactController,
        *,
        grace_ms: float = 160.0,
    ) -> bool:
        """Release a physical or replay contact whose gated UP never arrived.

        Preserve the last emitted point on the relevant clock. Safety releases
        have separate telemetry from gate-authorized injections.
        """

        if not self.active or (self.enabled and not self.armed):
            return False
        deadline = int(grace_ms * 1e6)
        recovered = False
        for contact_id in sorted(self.active):
            contact = controller.contacts.get(contact_id)
            # An active arc can run for seconds before any UP is scheduled.
            if contact is None or contact.up is None:
                continue
            if getattr(contact.up, "status", None) == "canceled":
                continue
            up_target = contact.up.target_host_ns
            if now_host_ns <= up_target + deadline:
                continue

            affected = {contact_id}
            release_record: dict[str, Any] = {}
            try:
                # TouchController.up uses the last successfully sent point for
                # precisely this pointer when no coordinates are supplied.
                if self.enabled:
                    self.session.touch.up(contact_id)
            except Exception as error:  # noqa: BLE001
                self.error(f"{contact_id}/safety up: {error}")
                affected = set(self.active)
                released = self._emergency_release(reason=f"missed_up:{contact_id}")
                controller.force_close_active(_MISSED_UP_RELEASE)
                mode = "release_all"
            else:
                self.active.discard(contact_id)
                points = self._physical_points if self.enabled else self._shadow_points
                point = points.pop(contact_id, None)
                sent_host_ns = time.monotonic_ns() if self.enabled else now_host_ns
                controller.confirm_up(contact_id, sent_host_ns)
                if point is not None:
                    release_record = {
                        **_action_provenance(contact.up),
                        "sent_host_ns": sent_host_ns,
                        "x": point[0],
                        "y": point[1],
                    }
                if not self.enabled:
                    release_record["shadow"] = True
                released = 1
                mode = "pointer" if self.enabled else "shadow_pointer"

            self._cancel_safety_contacts(controller, affected)
            self.count("safety_release")
            self.count("safety_release_contacts", released)
            self.safety_events.append(
                {
                    "contact_id": contact_id,
                    "phase": "up",
                    "reason": _MISSED_UP_RELEASE,
                    "release_mode": mode,
                    "affected_contacts": sorted(affected),
                    "now_host_ns": int(now_host_ns),
                    "up_target_host_ns": int(up_target),
                    "up_action_id": getattr(contact.up, "action_id", None),
                    "released": int(released),
                    **release_record,
                }
            )
            recovered = True
            if mode == "release_all":
                break
        return recovered

    def _cancel_safety_contacts(
        self, controller: ContactController, contact_ids: set[int]
    ) -> None:
        self._queue = [item for item in self._queue if item.gated.contact_id not in contact_ids]
        for action in getattr(controller, "actions", ()):
            if action.contact_id in contact_ids and action.status in (
                "pending", "scheduled", "frozen", "gated"
            ):
                action.status = "canceled"
                action.reason = _MISSED_UP_RELEASE
        for contact_id in contact_ids:
            contact = controller.contacts.get(contact_id)
            if contact is not None:
                contact.reason = _MISSED_UP_RELEASE
                contact.pending_move = None

    def release_all(self, reason: str = "shutdown") -> int:
        if self.released_all:
            return 0
        self.released_all = True
        return self._emergency_release(reason=reason)

    def _emergency_release(self, reason: str = "up_failure") -> int:
        self._physical_points.clear()
        self._shadow_points.clear()
        if not self.enabled or self.session is None:
            self.active.clear()
            return 0
        released = 0
        try:
            touch = getattr(self.session, "touch", None)
            if touch is not None and hasattr(touch, "release_all"):
                released = int(touch.release_all() or 0)
            elif hasattr(self.session, "release_all"):
                released = int(self.session.release_all() or 0)
            elif self.active:
                raise RuntimeError("active contacts have no release transport")
        except Exception as error:  # noqa: BLE001 - finally path must not raise
            message = f"release_all ({reason}): {error}"
            self.release_write_error = self.release_write_error or message
            self.count("release_write_failures")
            self.error(message)
        finally:
            self.count("release_all")
            self.count("released", released)
            self.active.clear()
        return released

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "armed": self.armed,
            "lead_ms": self.lead_ms,
            "dispatch_on_readout": self.dispatch_on_readout,
            "active_contacts": sorted(self.active),
            "release_write_error": self.release_write_error,
            "queue": len([item for item in self._queue if item.status == "pending"]),
            "counts": dict(self.counts),
            "errors": list(self.errors),
            "sent": list(self.sent[-200:]),
            "safety_events": list(self.safety_events),
        }

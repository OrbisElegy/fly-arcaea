"""Independent timing metrics and the optional sibling judgement hook.

The realtime layer cannot read Arcaea's score or judgement result.  It exposes
raw per-contact scheduled/gated/injected timing plus a per-contact bias hook so
a separately owned judgement module can compute PURE/FAR/LOST, early/late, and
reward without coupling to transport or perception.

The optional hook is loaded from ``flyarcaea.judgement`` when available.  It may
provide ``create_realtime_hook()`` or ``RealtimeJudgementHook``; methods are
optional: ``bias_ms(contact)``, ``on_action(action)``, ``on_gated(event)``,
``on_injected(record)``, ``summary()``.  Failures in the hook are isolated.
"""

from __future__ import annotations

import importlib
import inspect
import math
import queue
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ContactTiming:
    contact_id: int
    track_key: tuple[str, int] | None = None
    kind: str = ""
    bias_ms: float = 0.0
    phases: list[dict[str, Any]] = field(default_factory=list)


class FrameFeed:
    """Bounded, off-loop delivery of RGB frames to an optional judgement hook."""

    def __init__(self, callback: Any, *, max_pending: int = 2) -> None:
        self.callback = callback
        self._queue: queue.Queue[tuple[Any, int, int]] = queue.Queue(
            maxsize=max(1, int(max_pending))
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped = 0
        self.delivered = 0
        self.errors: list[str] = []

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="judgement-frame-feed", daemon=True)
        self._thread.start()

    def submit(self, rgb: Any, pts_ns: int, recv_ns: int) -> None:
        try:
            self._queue.put_nowait((rgb, int(pts_ns), int(recv_ns)))
        except queue.Full:
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((rgb, int(pts_ns), int(recv_ns)))
            except queue.Full:
                self.dropped += 1

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

    def clear(self) -> int:
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        self.dropped += dropped
        return dropped

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rgb, pts_ns, recv_ns = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.callback(rgb, pts_ns, recv_ns)
                self.delivered += 1
            except Exception as error:  # noqa: BLE001
                self.errors.append(f"{type(error).__name__}: {error}")
                if len(self.errors) > 20:
                    del self.errors[:-20]

    def status(self) -> dict[str, Any]:
        return {
            "delivered": self.delivered,
            "dropped": self.dropped,
            "pending": self._queue.qsize(),
            "errors": list(self.errors),
        }


class JudgementTelemetry:
    """Local, independent timing/contact metrics safe to run in live mode."""

    name = "local"

    def __init__(self) -> None:
        self.contacts: dict[int, ContactTiming] = {}
        self.counts: Counter[str] = Counter()
        self.errors: list[str] = []
        self.external_gap: str | None = None
        self.frame_count = 0
        self.last_frame_pts_ns: int | None = None

    def on_frame(self, rgb: Any, pts_ns: int, recv_ns: int) -> None:
        """Optional visual signal; live frame feeding is gated outside this class."""

        self.frame_count += 1
        self.last_frame_pts_ns = int(pts_ns)

    def bias_ms(self, contact: Any) -> float:
        return 0.0

    def configure_floor_timing(self, state: dict[str, Any] | None, *, frozen: bool) -> None:
        raise RuntimeError("floor timing checkpoints require the judgement reward hook")

    def floor_timing_state(self) -> dict[str, Any]:
        raise RuntimeError("floor timing checkpoints require the judgement reward hook")

    def on_action(self, action: Any) -> None:
        entry = self.contacts.setdefault(
            int(action.contact_id),
            ContactTiming(
                contact_id=int(action.contact_id),
                track_key=action.track_key,
                kind=action.kind,
                bias_ms=float(getattr(action, "bias_ms", 0.0)),
            ),
        )
        entry.phases.append(
            {
                "stage": "scheduled",
                "phase": action.phase,
                "target_media_ns": int(action.target_media_ns),
                "target_host_ns": int(action.target_host_ns),
                "send_host_ns": int(action.send_host_ns),
                "x": float(action.x),
                "y": float(action.y),
                "audio_used": bool(action.audio_used),
                "audio_delta_ms": float(action.audio_delta_ms),
                "vision_media_ns": action.vision_media_ns,
                "bias_ms": float(getattr(action, "bias_ms", 0.0)),
            }
        )
        self.counts[f"scheduled_{action.phase}"] += 1
        self.counts[f"scheduled_{action.kind}"] += 1

    def on_gated(self, event: Any) -> None:
        entry = self.contacts.get(int(event.contact_id))
        if entry is None:
            return
        entry.phases.append(
            {
                "stage": "gated",
                "phase": event.phase,
                "event_sim_ms": float(event.event_sim_ms),
                "event_host_ns": int(event.event_host_ns),
                "x": float(event.x),
                "y": float(event.y),
            }
        )
        self.counts[f"gated_{event.phase}"] += 1

    def on_injected(self, record: dict[str, Any]) -> None:
        contact_id = int(record.get("contact_id", -1))
        entry = self.contacts.get(contact_id)
        if entry is not None:
            entry.phases.append(
                {
                    "stage": "injected",
                    "phase": record.get("phase"),
                    "sent_host_ns": record.get("sent_host_ns"),
                    "event_error_ms": record.get("event_error_ms"),
                    "scheduled_error_ms": record.get("scheduled_error_ms"),
                    "shadow": bool(record.get("shadow", False)),
                }
            )
        self.counts[f"injected_{record.get('phase')}"] += 1

    def mark_blank_tap_candidate(self, contact_id: int, sent_host_ns: int) -> bool:
        return False

    def cancel_blank_tap_candidates(self) -> None:
        return None

    def mark_early_arc_release(self, contact_id: int, sent_host_ns: int) -> bool:
        return False

    def summary(self) -> dict[str, Any]:
        errors = [
            float(phase["event_error_ms"])
            for contact in self.contacts.values()
            for phase in contact.phases
            if phase.get("stage") == "injected" and phase.get("event_error_ms") is not None
        ]
        early = sum(1 for value in errors if value < 0)
        late = len(errors) - early
        return {
            "name": self.name,
            "external_gap": self.external_gap,
            "frames": self.frame_count,
            "last_frame_pts_ns": self.last_frame_pts_ns,
            "contacts": len(self.contacts),
            "counts": dict(sorted(self.counts.items())),
            "injected_timing_ms": {
                "n": len(errors),
                "mean": round(sum(errors) / len(errors), 3) if errors else None,
                "mean_abs": round(sum(abs(value) for value in errors) / len(errors), 3)
                if errors
                else None,
                "max_abs": round(max((abs(value) for value in errors), default=0.0), 3)
                if errors
                else None,
                "early": early,
                "late": late,
            },
            "errors": list(self.errors),
        }


class ExternalJudgementHook(JudgementTelemetry):
    """Adapter around an optional sibling judgement object."""

    def __init__(self, target: Any, name: str) -> None:
        super().__init__()
        self.target = target
        self.name = name

    def configure_floor_timing(self, state: dict[str, Any] | None, *, frozen: bool) -> None:
        self.target.configure_floor_timing(state, frozen=frozen)

    def floor_timing_state(self) -> dict[str, Any]:
        return self.target.floor_timing_state()

    def _call(self, name: str, *args: Any) -> Any:
        method = getattr(self.target, name, None)
        if not callable(method):
            return None
        try:
            return method(*args)
        except Exception as error:  # noqa: BLE001 - judgement must not stop touch loop
            self.errors.append(f"{name}: {type(error).__name__}: {error}")
            if len(self.errors) > 50:
                del self.errors[:-50]
            return None

    def bias_ms(self, contact: Any) -> float:
        value = self._call("bias_ms", contact)
        if value is None:
            return 0.0
        try:
            result = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(result):
            return 0.0
        return max(-120.0, min(120.0, result))

    def on_frame(self, rgb: Any, pts_ns: int, recv_ns: int) -> None:
        method = getattr(self.target, "on_frame", None)
        if not callable(method):
            super().on_frame(rgb, pts_ns, recv_ns)
            return
        super().on_frame(rgb, pts_ns, recv_ns)
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        try:
            if len(parameters) >= 3:
                method(rgb, pts_ns, recv_ns)
            elif len(parameters) == 2:
                method(rgb, pts_ns)
            else:
                method(rgb=rgb, pts_ns=pts_ns, recv_ns=recv_ns)
        except Exception as error:  # noqa: BLE001
            self.errors.append(f"on_frame: {type(error).__name__}: {error}")
            if len(self.errors) > 50:
                del self.errors[:-50]

    def on_action(self, action: Any) -> None:
        super().on_action(action)
        self._call("on_action", action)

    def on_gated(self, event: Any) -> None:
        super().on_gated(event)
        self._call("on_gated", event)

    def on_injected(self, record: dict[str, Any]) -> None:
        super().on_injected(record)
        self._call("on_injected", record)

    def mark_blank_tap_candidate(self, contact_id: int, sent_host_ns: int) -> bool:
        return self._call("mark_blank_tap_candidate", contact_id, sent_host_ns) is True

    def cancel_blank_tap_candidates(self) -> None:
        self._call("cancel_blank_tap_candidates")

    def mark_early_arc_release(self, contact_id: int, sent_host_ns: int) -> bool:
        return self._call("mark_early_arc_release", contact_id, sent_host_ns) is True

    def summary(self) -> dict[str, Any]:
        base = super().summary()
        external = self._call("summary")
        if external is not None:
            base["external"] = external
        return base


def load_judgement_hook() -> JudgementTelemetry:
    """Load the sibling hook if present; otherwise return local telemetry."""

    try:
        module = importlib.import_module("flyarcaea.judgement")
    except ImportError:
        local = JudgementTelemetry()
        local.external_gap = (
            "flyarcaea.judgement is not installed; local independent timing metrics only"
        )
        return local
    for factory_name in ("create_realtime_hook", "create_hook", "RealtimeJudgementHook", "JudgementRuntime"):
        factory = getattr(module, factory_name, None)
        if factory is None:
            continue
        try:
            target = factory() if callable(factory) else factory
            name = f"external:{module.__name__}.{factory_name}"
            return ExternalJudgementHook(target, name)
        except Exception as error:  # noqa: BLE001
            local = JudgementTelemetry()
            local.errors.append(f"failed to construct {factory_name}: {error}")
            local.external_gap = "sibling judgement hook construction failed"
            return local
    local = JudgementTelemetry()
    local.external_gap = (
        "flyarcaea.judgement exists but exposes no create_realtime_hook/RealtimeJudgementHook"
    )
    return local

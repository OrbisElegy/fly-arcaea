"""Convert observed tap/arc phases into contacts gated by calibrated readout.

Nothing here touches a device or a socket.  The caller supplies observed
``down``/``move``/``up`` events (for example from perception or a chart) and
receives a :class:`Contact` only when the corresponding calibrated FlyWire
readout neuron actually spikes near the expected time.  This keeps the neural
model authoritative: an observed phase alone is never enough to emit a touch.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from ..chart import Note
from ..controller import REARM_MS, TAP_MS, ScreenMap
from .runtime import CueTooLate, NeuralRuntime


Phase = Literal["down", "move", "up"]
PHASES: tuple[Phase, ...] = ("down", "move", "up")
LATE_POLICIES = ("raise", "immediate")


class ObservationTooLate(ValueError):
    """The observation's cue time is already in the runtime's past."""


@dataclass(frozen=True, slots=True)
class Observation:
    """An observed phase at an absolute time, awaiting neural confirmation.

    ``t_ms`` is the intended contact time.  Unless ``cue_ms`` is supplied, the
    gate stimulates at ``t_ms - latencies[channel]`` so the calibrated readout
    is expected to spike around ``t_ms``.  ``x`` and ``y`` are carried through
    unchanged to the emitted :class:`Contact`.
    """

    t_ms: float
    contact_id: int
    phase: Phase
    x: float
    y: float
    channel: int
    cue_ms: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.t_ms):
            raise ValueError("Observation time must be finite")
        if self.phase not in PHASES:
            raise ValueError(f"Unknown observed phase {self.phase!r}")
        if not isinstance(self.channel, int) or self.channel < 0:
            raise ValueError("Observation channel must be a nonnegative integer")
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError("Observation coordinates must be finite")
        if self.cue_ms is not None and not math.isfinite(self.cue_ms):
            raise ValueError("Observation cue time must be finite")


@dataclass(frozen=True, slots=True)
class Contact:
    """A readout-confirmed contact, timestamped by the actual spike."""

    t_ms: float
    contact_id: int
    phase: Phase
    x: float
    y: float


@dataclass(slots=True)
class _Pending:
    observation: Observation
    target_ms: float
    cue_ms: float
    deadline_ms: float
    matched: bool = False


def _release_time(note: Note) -> float:
    minimum_duration = TAP_MS if note.kind in ("tap", "arctap") else REARM_MS
    return max(note.end_ms, note.start_ms + minimum_duration)


def observations_from_note(
    note: Note,
    *,
    contact_id: int,
    channel: int,
    move_ms: float = 1000 / 60,
    mapping: ScreenMap | None = None,
) -> tuple[Observation, ...]:
    """Expand one chart note into observed down/move/up phases.

    This mirrors ``flyarcaea.controller.observations`` for a single note.  With
    ``mapping`` the coordinates are screen-normalized; otherwise they are raw
    AFF coordinates from :meth:`Note.position`.
    """
    if not math.isfinite(move_ms) or move_ms < REARM_MS:
        raise ValueError(f"Move interval must be at least {REARM_MS:g} ms")
    release_ms = _release_time(note)
    phases: list[tuple[Phase, float]] = [("down", note.start_ms)]
    if note.kind == "arc":
        at_ms = note.start_ms + move_ms
        while at_ms <= release_ms - REARM_MS:
            phases.append(("move", at_ms))
            at_ms += move_ms
    phases.append(("up", release_ms))

    observations = []
    for phase, time_ms in phases:
        if mapping is not None:
            x, y = mapping.position(note, time_ms)
        else:
            x, y = note.position(time_ms)
        observations.append(
            Observation(
                t_ms=time_ms,
                contact_id=contact_id,
                phase=phase,
                x=x,
                y=y,
                channel=channel,
            )
        )
    return tuple(observations)


class ContactGate:
    """Hold observations until a calibrated readout spike confirms each phase.

    Call :meth:`observe` before the cue step is integrated, then
    :meth:`advance_to`.  Only phases whose channel readout spikes within
    ``tolerance_ms`` of their observed time become :class:`Contact` objects.
    Missed phases are counted, not guessed.
    """

    def __init__(
        self,
        runtime: NeuralRuntime,
        latencies: tuple[float, ...] | list[float],
        *,
        tolerance_ms: float = 3.0,
        late_policy: Literal["raise", "immediate"] = "raise",
    ):
        latencies = tuple(float(value) for value in latencies)
        if len(latencies) != runtime.n_channels:
            raise ValueError(
                f"Expected {runtime.n_channels} readout latencies, got {len(latencies)}"
            )
        if any(not math.isfinite(value) or value < 0 for value in latencies):
            raise ValueError("Readout latencies must be finite and nonnegative")
        if not math.isfinite(tolerance_ms) or tolerance_ms < 0:
            raise ValueError("Readout tolerance must be finite and nonnegative")
        if late_policy not in LATE_POLICIES:
            raise ValueError(f"Unknown late policy {late_policy!r}")
        self._runtime = runtime
        self._latencies = latencies
        self._tolerance_ms = float(tolerance_ms)
        self._late_policy = late_policy
        self._pending: list[_Pending] = []
        self._contacts: list[Contact] = []
        self._missed: Counter[str] = Counter()
        self._late_count = 0

    @property
    def runtime(self) -> NeuralRuntime:
        return self._runtime

    @property
    def latencies(self) -> tuple[float, ...]:
        return self._latencies

    @property
    def contacts(self) -> tuple[Contact, ...]:
        """All contacts confirmed so far, in emission order."""
        return tuple(self._contacts)

    @property
    def pending_count(self) -> int:
        return sum(1 for pending in self._pending if not pending.matched)

    @property
    def missed(self) -> dict[str, int]:
        return dict(self._missed)

    @property
    def late_observations(self) -> int:
        return self._late_count

    def reset(self) -> None:
        """Discard pending/matched gate state (does not reset the runtime)."""
        self._pending.clear()
        self._contacts.clear()
        self._missed.clear()
        self._late_count = 0

    def observe(self, observation: Observation) -> None:
        """Schedule the neural cue for one observed phase."""
        if not 0 <= observation.channel < self._runtime.n_channels:
            raise ValueError(f"Unknown observation channel {observation.channel}")
        latency = self._latencies[observation.channel]
        target_ms = observation.t_ms
        cue_ms = observation.cue_ms
        if cue_ms is None:
            cue_ms = target_ms - latency
        try:
            self._runtime.cue(cue_ms, observation.channel)
        except CueTooLate as error:
            if self._late_policy == "raise":
                raise ObservationTooLate(str(error)) from error
            # Immediate policy: schedule at the next unintegrated step and
            # move the expected readout window with it.
            cue_ms = self._runtime.next_step_ms
            target_ms = cue_ms + latency
            self._runtime.cue(cue_ms, observation.channel)
            self._late_count += 1
        self._pending.append(
            _Pending(
                observation=observation,
                target_ms=target_ms,
                cue_ms=cue_ms,
                deadline_ms=target_ms + self._tolerance_ms,
            )
        )

    def observe_note(
        self,
        note: Note,
        *,
        contact_id: int,
        channel: int,
        move_ms: float = 1000 / 60,
        mapping: ScreenMap | None = None,
    ) -> tuple[Observation, ...]:
        """Expand and schedule all observed phases of one chart note."""
        observations = observations_from_note(
            note,
            contact_id=contact_id,
            channel=channel,
            move_ms=move_ms,
            mapping=mapping,
        )
        for observation in observations:
            self.observe(observation)
        return observations

    def advance_to(self, time_ms: float) -> tuple[Contact, ...]:
        """Advance the runtime, match new readout spikes, return new contacts."""
        self._runtime.advance_to(time_ms)
        return self.poll()

    def advance_ms(self, milliseconds: float) -> tuple[Contact, ...]:
        """Advance by a relative interval and return newly confirmed contacts."""
        if not math.isfinite(milliseconds) or milliseconds < 0:
            raise ValueError("Relative advance must be finite and nonnegative")
        return self.advance_to(self._runtime.clock_ms + milliseconds)

    def poll(self) -> tuple[Contact, ...]:
        """Drain new readout spikes without advancing; return new contacts."""
        fresh = self._runtime.readout()
        emitted: list[Contact] = []
        for channel, spikes in fresh.items():
            for spike_ms in spikes:
                pending = self._match(channel, spike_ms)
                if pending is None:
                    continue
                pending.matched = True
                observation = pending.observation
                emitted.append(
                    Contact(
                        t_ms=spike_ms,
                        contact_id=observation.contact_id,
                        phase=observation.phase,
                        x=observation.x,
                        y=observation.y,
                    )
                )
        self._pending = [pending for pending in self._pending if not pending.matched]
        self._expire()
        emitted.sort(key=lambda contact: (contact.t_ms, contact.contact_id))
        self._contacts.extend(emitted)
        return tuple(emitted)

    def _match(self, channel: int, spike_ms: float) -> _Pending | None:
        candidates = [
            pending
            for pending in self._pending
            if not pending.matched
            and pending.observation.channel == channel
            and max(pending.cue_ms, pending.target_ms - self._tolerance_ms)
            <= spike_ms
            <= pending.deadline_ms
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda pending: (pending.target_ms, pending.cue_ms))

    def _expire(self) -> None:
        clock_ms = self._runtime.clock_ms
        remaining = []
        for pending in self._pending:
            if pending.deadline_ms <= clock_ms + 1e-9:
                self._missed[pending.observation.phase] += 1
            else:
                remaining.append(pending)
        self._pending = remaining

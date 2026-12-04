"""Real-time incremental runtime for the FlyWire LIF model.

Typical use::

    from flyarcaea.neural_runtime import open_runtime, Observation, ContactGate

    runtime = open_runtime("data/flywire", mode="real")
    latencies = runtime.calibrate(channels=8)
    gate = ContactGate(runtime, latencies)
    gate.observe(Observation(2000.0, 1, "down", 0.25, 0.84, channel=0))
    contacts = gate.advance_to(2010.0)

The runtime itself has no sockets, sleeping, screen access, or device code.
"""

from .contact import (
    PHASES,
    Contact,
    ContactGate,
    Observation,
    ObservationTooLate,
    observations_from_note,
)
from .runtime import (
    CalibrationError,
    CueTooLate,
    NeuralRuntime,
    open_runtime,
)

__all__ = [
    "CalibrationError",
    "Contact",
    "ContactGate",
    "CueTooLate",
    "NeuralRuntime",
    "Observation",
    "ObservationTooLate",
    "PHASES",
    "open_runtime",
    "observations_from_note",
]

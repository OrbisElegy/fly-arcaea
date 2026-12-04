# `flyarcaea.neural_runtime`

Incremental, stateful 0.1 ms LIF runtime for the full signed Eon v783 FlyWire
graph.  It reuses `flyarcaea.brain` (the same graph arrays, stimulation/readout
pairs, signed weights, delay, refractory and Shiu parameters) and adds a
caller-driven clock so live orchestration can advance between sensory cue times
without restarting the simulation.

No sockets, sleeping, screen capture, or device operations are in this package.
Callers own wall-clock timing and I/O.

## Quick API

```python
from flyarcaea.neural_runtime import ContactGate, Observation, open_runtime

runtime = open_runtime("data/flywire", mode="real")   # full graph, loaded once
latencies = runtime.calibrate(channels=8)              # real readout, ms

# Stateful brain clock; the caller runs its own real-time loop.
runtime.clock_ms                  # last integrated step (0.0 initially)
runtime.cue(1234.5, channel=0)    # schedule before that step is integrated
runtime.advance_to(1240.0)        # integrate every 0.1 ms step through 1240.0
spikes = runtime.readout()        # {channel: (absolute spike ms, ...)} since last call
runtime.step()                    # or integrate exactly one 0.1 ms step
runtime.reset()                   # back to exact rest at time 0

# Observed down/move/up -> contact only if the calibrated readout fires.
gate = ContactGate(runtime, latencies, tolerance_ms=3.0)
gate.observe(Observation(2000.0, 1, "down", 0.25, 0.84, channel=0))
contacts = gate.advance_to(2010.0)  # Contact(t_ms=spike, contact_id, phase, x, y)
```

`advance_to(t)` is inclusive, exactly like `Brain.simulate(end_ms=t)`.  A cue
must be scheduled no later than the step it targets; otherwise `CueTooLate`
(or `ObservationTooLate` from the gate) is raised.  `ContactGate` defaults to
that strict policy; `late_policy="immediate"` instead moves the cue to the next
unintegrated step and shifts the expected readout window.

`ContactGate.observe_note(note, contact_id=..., channel=...)` expands a
`flyarcaea.chart.Note` into down/move/up observations using the controller's
timing rules, optionally with a `ScreenMap` for screen coordinates.  Times are
absolute runtime-clock times; add your session offset (the offline controller
uses a 100 ms preroll) so cues are nonnegative and scheduled before their step.

## Exactness and speed

- Full graph stays resident: 138,639 neurons and 15,091,983 signed edges.
- Arithmetic order/dtypes mirror `Brain.simulate` step by step, including the
  18-step axonal ring, 22-step refractory period, and signed conductance.
- The only shortcut is a **proven-safe rest fast-forward**: if every state array
  is exactly zero and no cue is due, no equation can change, so the clock jumps
  to the next cue or requested time.  There is no lossy "small enough" damping.
- Runtime performance depends on the processor and input. The verifier reports the
  real-time factor on the machine running the benchmark.

State is preserved across calls: scheduling cues once and advancing in irregular
chunks produces the same trace as one `Brain.simulate` call.

The optional Rust kernel combines the dense float32 updates and threshold
scan. Build it from the project root and pass the resulting local library
explicitly when opening the runtime.

```powershell
New-Item -ItemType Directory -Force output | Out-Null
rustc --edition=2024 -C opt-level=3 --crate-type=cdylib flyarcaea/neural_runtime/native_leak.rs -o output/flyarcaea_leak.dll
```

```python
runtime = open_runtime("data/flywire", native_library="output/flyarcaea_leak.dll")
```

The library checks AVX2 availability on x86-64 and includes a scalar
implementation. Spike propagation and refractory handling use the shared
Python implementation. Omit `native_library` to use NumPy.

## Verification

From the repository root, first install dependencies and download the pinned graph as described in the [project README](../../README.md). Then run

```powershell
uv run --no-sync python -m flyarcaea.neural_runtime verify
uv run --no-sync python -m flyarcaea.neural_runtime verify --json output/verification.json
uv run --no-sync python -m unittest flyarcaea.neural_runtime.test_runtime -v
```

The verifier checks, for **real**, **shuffled**, and **silenced** modes:

1. isolated calibration-pulse convergence against `Brain.simulate` (exact spike
   times, total spikes, active neurons);
2. irregular chunked/incremental convergence;
3. full `examples/demo.aff` chart convergence;
4. calibration: real succeeds and matches `controller.calibrate`; shuffled and
   silenced fail to find readout spikes;
5. observed phases gated by real readout: real emits all 177 decoded contacts,
   shuffled/silenced emit zero;
6. CPU real-time factor.

Use `--json` to save the verifier output for your own hardware.

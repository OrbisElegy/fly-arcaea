"""Focused tests for the incremental runtime and readout-gated contacts."""

from __future__ import annotations

import unittest
from pathlib import Path

from ..brain import MODES, _STIMULUS_MV, load_brain
from ..chart import Note
from .contact import ContactGate, Observation, ObservationTooLate, observations_from_note
from .runtime import CueTooLate, NeuralRuntime, open_runtime


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "data" / "flywire"
_HAS_DATA = (_DATA_DIR / "2025_Connectivity_783.parquet").is_file()


@unittest.skipUnless(_HAS_DATA, "FlyWire fixture data is not installed")
class RuntimeConvergenceTests(unittest.TestCase):
    def test_rest_fast_forward_is_equivalent_and_guards_past_cues(self):
        runtime = open_runtime(_DATA_DIR)
        runtime.advance_to(5000.0)
        self.assertEqual(runtime.clock_ms, 5000.0)
        self.assertEqual(runtime.total_spikes, 0)
        self.assertEqual(runtime.integrated_steps, 0)
        with self.assertRaises(CueTooLate):
            runtime.cue(5000.0, 0)

        runtime.reset()
        runtime.cue(100.0, 0)
        runtime.advance_to(100.0)
        self.assertGreater(runtime.total_spikes, 0)
        self.assertEqual(runtime.integrated_steps, 1)
        runtime.reset()
        self.assertEqual(runtime.integrated_steps, 0)

    def test_exact_convergence_for_every_mode(self):
        pulses = [(100.0, 0), (180.0, 1), (260.0, 2)]
        end_ms = 360.0
        for mode in MODES:
            with self.subTest(mode=mode):
                brain = load_brain(_DATA_DIR, mode=mode)
                offline = brain.simulate(pulses, end_ms)
                runtime = NeuralRuntime(brain)
                replay = runtime.run_pulses(pulses, end_ms)
                self.assertEqual(replay.output_spikes, offline.output_spikes)
                self.assertEqual(replay.total_spikes, offline.total_spikes)
                self.assertEqual(replay.active_neurons, offline.active_neurons)

    def test_incremental_chunked_advance_preserves_state(self):
        pulses = [(100.0, 0), (180.0, 1), (260.0, 2)]
        end_ms = 360.0
        brain = load_brain(_DATA_DIR, mode="real")
        offline = brain.simulate(pulses, end_ms)
        runtime = NeuralRuntime(brain)
        for time_ms, channel in pulses:
            runtime.cue(time_ms, channel)
        for time_ms in (0.0, 3.7, 57.9, 99.9, 100.0, 179.9, 180.0,
                        259.9, 260.0, 300.0, end_ms):
            runtime.advance_to(time_ms)
        self.assertEqual(runtime.output_spikes, offline.output_spikes)
        self.assertEqual(runtime.total_spikes, offline.total_spikes)
        self.assertEqual(runtime.active_neurons, offline.active_neurons)

    def test_neuron_stimulation_and_opt_in_probes_use_the_same_full_graph(self):
        brain = load_brain(_DATA_DIR, mode="real")
        source, sink = int(brain._input_indices[0]), int(brain._output_indices[0])
        expected = brain.simulate([(100.0, 0)], 120.0)
        runtime = NeuralRuntime(brain, probe_indices=(sink, source))
        runtime.cue_neurons(100.0, [(source, 1.0), (source, _STIMULUS_MV)])
        runtime.cue(100.0, 0)
        runtime.advance_to(120.0)
        self.assertEqual(expected.output_spikes, runtime.output_spikes)
        self.assertEqual(expected.total_spikes, runtime.total_spikes)
        self.assertEqual(expected.active_neurons, runtime.active_neurons)
        self.assertEqual((100.0,), runtime.probe_spikes[source])
        self.assertEqual(expected.output_spikes[0], runtime.probe_spikes[sink])
        self.assertEqual([len(runtime.probe_spikes[sink]), 1], runtime.probe_spike_counts().tolist())
        runtime.reset()
        self.assertEqual(0.0, float(runtime.probe_voltage_mv().sum()))
        self.assertEqual((), runtime.probe_spikes[sink])
        self.assertEqual([0, 0], runtime.probe_spike_counts().tolist())

    def test_invalid_batch_does_not_leave_a_partial_cue(self):
        runtime = open_runtime(_DATA_DIR)
        with self.assertRaises(ValueError):
            runtime.cue_neurons(10.0, [(0, 20.0), (runtime.n_neurons, 15.0)])
        runtime.advance_to(15.0)
        self.assertEqual(0, runtime.integrated_steps)
        self.assertEqual(0, runtime.total_spikes)


@unittest.skipUnless(_HAS_DATA, "FlyWire fixture data is not installed")
class ContactGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = load_brain(_DATA_DIR, mode="real")
        cls.runtime = NeuralRuntime(cls.brain)
        latency = cls.runtime.calibrate(1)[0]
        cls.latencies = (latency,) * cls.runtime.n_channels

    def setUp(self):
        self.runtime.reset()

    def test_real_readout_confirms_observed_down(self):
        gate = ContactGate(self.runtime, self.latencies)
        gate.observe(Observation(100.0, 1, "down", 0.25, 0.84, channel=0))
        contacts = gate.advance_to(110.0)
        self.assertEqual(len(contacts), 1)
        self.assertEqual(contacts[0].phase, "down")
        self.assertEqual(contacts[0].contact_id, 1)
        self.assertLessEqual(abs(contacts[0].t_ms - 100.0), 3.0)
        self.assertEqual(gate.pending_count, 0)

    def test_silenced_graph_cannot_confirm_contact(self):
        silenced = NeuralRuntime(load_brain(_DATA_DIR, mode="silenced"))
        gate = ContactGate(silenced, self.latencies)
        gate.observe(Observation(100.0, 1, "down", 0.25, 0.84, channel=0))
        contacts = gate.advance_to(110.0)
        self.assertEqual(contacts, ())
        self.assertEqual(gate.missed, {"down": 1})

    def test_late_observation_raises_or_shifts_window(self):
        self.runtime.advance_to(200.0)
        strict = ContactGate(self.runtime, self.latencies)
        with self.assertRaises(ObservationTooLate):
            strict.observe(Observation(100.0, 1, "down", 0.25, 0.84, channel=0))

        tolerant = ContactGate(
            self.runtime, self.latencies, late_policy="immediate"
        )
        tolerant.observe(Observation(100.0, 1, "down", 0.25, 0.84, channel=0))
        contacts = tolerant.advance_to(210.0)
        self.assertEqual(len(contacts), 1)
        self.assertEqual(tolerant.late_observations, 1)
        self.assertGreater(contacts[0].t_ms, 200.0)

    def test_note_phase_expansion(self):
        note = Note("arc", 0, 100, 0.0, 0.0, 1.0, 1.0, "s", 0)
        observations = observations_from_note(
            note, contact_id=7, channel=1, move_ms=16.666
        )
        phases = [observation.phase for observation in observations]
        self.assertEqual(phases[0], "down")
        self.assertEqual(phases[-1], "up")
        self.assertIn("move", phases)
        self.assertTrue(all(observation.contact_id == 7 for observation in observations))
        self.assertTrue(all(observation.channel == 1 for observation in observations))

        tap = Note("tap", 10, 10, 0.0, 0.0, 0.0, 0.0)
        tap_observations = observations_from_note(tap, contact_id=1, channel=0)
        self.assertEqual([observation.phase for observation in tap_observations],
                         ["down", "up"])
        self.assertEqual(tap_observations[-1].t_ms, 34.0)


if __name__ == "__main__":
    unittest.main()

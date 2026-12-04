from dataclasses import asdict
from unittest import TestCase

import numpy as np

from .brain import CONNECTIVITY, DATA_HASHES, SOURCE_REVISION
from .chart import join_arc_chains, parse_aff
from .mixed_observation import FRAME_MS, observe_chart
from .motion_network import (
    EDGE_DELAY_MS, MEMBRANE_MS, MIN_POSITION, PHASE_SCALE, THRESHOLD, VERSION,
    MotionNetwork, fit_currents, motion_errors, sensory_history,
)


class MotionNetworkTests(TestCase):
    def setUp(self):
        self.notes = join_arc_chains(parse_aff(
            "arc(100,195,.5,-.25,s,1,0,0,none,false);"
            "arc(100,195,.5,1.25,s,1,0,1,none,false);"
        ))
        self.capture = asdict(observe_chart(self.notes))
        currents = fit_currents([self.capture])
        self.checkpoint = dict(version=VERSION, frame_ms=FRAME_MS, brain_revision=SOURCE_REVISION,
                               graph_sha256=DATA_HASHES[CONNECTIVITY],
                               circuits=[dict(relay_strength=1800.), dict(relay_strength=1500.)],
                               trained_currents=currents.tolist())

    def test_spikes_follow_signed_membrane_crossing(self):
        net = MotionNetwork.from_checkpoint(self.checkpoint)
        positions, tracks = self.capture["positions"], self.capture["tracks"]
        time, slot = 26, 0
        history = sensory_history(positions, tracks)[time, slot].astype(float)
        inputs = MEMBRANE_MS * np.log1p(PHASE_SCALE * (history - MIN_POSITION))
        spikes = net.spike_times(positions, tracks)
        hidden = spikes[time, slot] - 2 * EDGE_DELAY_MS - net.relay_latency_ms()

        def membrane(t):
            pulses = 1 - np.exp(-np.maximum(0, t[..., None] - inputs) / MEMBRANE_MS)
            return (pulses[:, None, :] * net.currents).sum(axis=(1, 2))

        np.testing.assert_allclose(membrane(hidden), THRESHOLD)
        self.assertTrue((membrane(hidden - .01) < THRESHOLD).all())
        self.assertTrue((spikes[np.isfinite(spikes)] < FRAME_MS).all())
        self.assertTrue(np.isnan(spikes[tracks == 0]).all())

    def test_fixed_decoder_distinguishes_trained_and_initial_synapses(self):
        trained = MotionNetwork.from_checkpoint(self.checkpoint)
        frozen = MotionNetwork.from_checkpoint(self.checkpoint, frozen=True)
        positions, tracks = self.capture["positions"], self.capture["tracks"]
        t = trained.predict(positions, tracks)
        f = frozen.predict(positions, tracks)
        np.testing.assert_allclose(f[tracks > 0], positions[tracks > 0], atol=1e-10)
        trained_error = motion_errors(self.capture, t, self.notes)["rapid_outward_down"]
        frozen_error = motion_errors(self.capture, f, self.notes)["rapid_outward_down"]
        self.assertGreater(len(trained_error), 20)
        self.assertLess(trained_error.mean(), frozen_error.mean())
        broken = positions.copy()
        broken[27:] += .25
        original = trained.spike_times(positions, tracks)
        other = trained.spike_times(broken, tracks)
        np.testing.assert_array_equal(original[:27], other[:27])

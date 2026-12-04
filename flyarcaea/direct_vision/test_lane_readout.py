import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .lane_readout import LaneFeatures, LaneReadout, fit_readout


class LaneReadoutTests(unittest.TestCase):
    def test_independent_lanes_and_reset(self):
        mapped = {"inputs": [], "probes": []}
        for lane in range(4):
            local_x = (.2 * (lane + 1) - .1) / .8
            for side in range(2):
                mapped["inputs"].append(dict(root_id=2*lane+side+1, x=local_x, y=.5,
                                             polarity=("on", "off")[side]))
            mapped["probes"].append(dict(root_id=20+lane, x=local_x, y=.5, cell_type="T4a"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mapping.json"
            path.write_text(json.dumps(mapped), encoding="utf-8")
            stream = LaneFeatures(path, Path(tmp), "encoder_only", receptive_radius=0,
                                  center_surround_weight=0)
            blank = np.zeros((100, 200, 3), np.uint8)
            chord = blank.copy()
            chord[:, 33:48] = chord[:, 113:128] = 240
            stream.observe(blank, 1_000_000_000)
            first = stream.observe(chord, 1_018_000_000)
            np.testing.assert_array_equal(np.max(first, axis=1) > 0, [True, False, True, False])
            self.assertEqual(first.shape, (4, stream.n_features))
            stream.reset()
            self.assertFalse(stream.observe(chord, 700_000_000).any())
            stream.reset()
            stream.observe(blank, 310_000_000)
            stages = {}
            np.testing.assert_array_equal(first, stream.observe(chord, 328_000_000, timing_ns=stages))
            self.assertEqual(set(stages), {"retinal_encoder", "cue_queue", "integrator", "probes_and_pooling"})
            self.assertEqual((0, 0), (stages["cue_queue"], stages["integrator"]))
            self.assertTrue(all(value >= 0 for value in stages.values()))

    def test_hazards_overlap_and_saved_readout_roundtrips(self):
        rng = np.random.default_rng(29)
        x = rng.standard_normal((180, 4, 4))
        target = np.where(x[:, :, 0] > .15, 95 + x[:, :, 1] * 10, np.nan)
        target[:, 3] = np.nan
        model = fit_readout(x, target, min_eta_ms=15, max_eta_ms=220)
        pred, etas = model.predict(x)
        self.assertTrue(np.any(((pred > .5).sum(axis=1)) > 1))
        self.assertTrue(np.all(pred[:, 3] < .05))
        self.assertGreater(np.mean((pred > .5) == np.isfinite(target)), .97)
        self.assertLess(np.abs(etas - target)[np.isfinite(target)].mean(), 2.)
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "lane.npz"
            model.save(file)
            frozen = LaneReadout.load(file)
            p, e = frozen.predict(x[13])
            np.testing.assert_allclose(p, pred[13])
            np.testing.assert_allclose(e, etas[13])

    def test_bounded_eta_keeps_unbounded_hazard_after_loading(self):
        mean = np.zeros((4, 1))
        coef = np.tile([1., 0.], (4, 1))
        bounded = LaneReadout(mean, mean+1., coef, coef, 0., 100., eta_feature_clip=5.)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bounded.npz"
            bounded.save(path)
            restored = LaneReadout.load(path)
        p, eta = restored.predict(mean+10)
        np.testing.assert_allclose(eta, 5.)
        np.testing.assert_allclose(p, 1/(1+np.exp(-10.)))

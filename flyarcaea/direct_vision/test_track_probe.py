from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np

from .encoder import RetinalEncoderConfig, RetinalInput
from .forecast_probe import _forecast_features
from .track_probe import Block, Point, _cross_validate, _load_blocks, _replay_activity, _temporal_features


class RecordedTrackProbeTests(unittest.TestCase):
    def test_overlapping_warmup_windows_remain_in_one_fold(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "labels.json"
            arcs = []
            for i, pts in enumerate((1_000_000_000, 1_300_000_000, 2_000_000_000)):
                arcs.append({"arc_id": str(i), "interval_start_pts_ns": pts, "interval_end_pts_ns": pts,
                             "points": [{"pts_ns": pts, "x_px": 500, "y_px": 300, "flash": False, "marker": "cursor"},
                                        {"pts_ns": pts, "x_px": 510, "y_px": 320, "flash": False, "marker": "front_cap"}]})
            path.write_text(json.dumps({"arcs": arcs}), encoding="utf-8")
            result = _load_blocks([path])
            self.assertEqual([["0", "1"], ["2"]], [[point.arc_id for point in block.points] for block in result])

    def test_value_from_after_target_frame_does_not_enter_temporal_features(self):
        times = np.array([0, 30_000_000, 55_000_000, 90_000_000])
        data = np.array([[.1], [.2], [.3], [999.0]])
        point = Point(55_000_000, 100.0, 200.0, False, "example")
        features = _temporal_features(times, data, (point,))
        np.testing.assert_allclose(features, [[.3, .2, .2]])

    def test_position_prior_uses_only_other_blocks(self):
        first = Point(0, 200.0, 300.0, False, "a")
        second = Point(1_000_000_000, 450.0, 300.0, True, "b")
        report = _cross_validate([Block(0, 1, (first,)), Block(second.pts_ns, second.pts_ns + 1, (second,))], None)
        self.assertEqual([450, 300], report["predictions"][0]["predicted_xy_px"])
        self.assertEqual([200, 300], report["predictions"][1]["predicted_xy_px"])
        self.assertEqual(250, report["flash"]["median_px"])

    def test_forecast_source_reserves_lead_and_neural_read_budget(self):
        times = np.array([0, 68_000_000, 69_000_000, 190_000_000])
        rows = np.array([[0.0], [2.0], [999.0], [999.0]])
        point = Point(200_000_000, 500, 300, False, "example")
        features, sources = _forecast_features(Block(0, point.pts_ns, (point,)), times, rows, 120)
        self.assertEqual([68_000_000], sources.tolist())
        np.testing.assert_allclose(features, [[2.0, 1.0, 1.0]])

    def test_probe_row_reads_before_a_later_frame_inside_the_read_window(self):
        class CueRecorder:
            def reset(self):
                self.integrated = []
                self.pending = []
                self.clock = -1.0

            def cue_neurons(self, time_ms, stimuli):
                if time_ms <= self.clock:
                    raise AssertionError("cue arrived after its step was integrated")
                self.pending.extend((time_ms, amount) for _, amount in stimuli)

            def advance_to(self, time_ms):
                self.clock = time_ms
                self.integrated.extend(amount for time, amount in self.pending if time <= time_ms)
                self.pending = [(time, amount) for time, amount in self.pending if time > time_ms]

            def probe_voltage_mv(self):
                return np.array([sum(self.integrated)])

            probe_spikes = {}

        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        white = np.full_like(black, 255)
        fake_frames = [(black, 0), (white, 7_000_000), (black, 16_000_000)]
        with patch("flyarcaea.direct_vision.track_probe.iter_rgb_frames", return_value=iter(fake_frames)):
            _, rows, _ = _replay_activity(Path("unused"), Block(0, 16_000_000, ()),
                                          (RetinalInput(1, .5, .5, "on"),), {1: 0}, CueRecorder(),
                                          RetinalEncoderConfig(), None)
        np.testing.assert_allclose(rows[:, 0], [0.0, 24.0, 24.0])

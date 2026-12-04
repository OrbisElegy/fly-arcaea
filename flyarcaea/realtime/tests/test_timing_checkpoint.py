"""Cross-episode timing seeds exercise real attribution and controller schedules."""

import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

from flyarcaea.judgement import Direction, Grade, RewardModel
from flyarcaea.judgement.tests.test_judgement import _event, _inject
from flyarcaea.realtime.control import ContactController
from flyarcaea.realtime.__main__ import main
from flyarcaea.realtime.fusion import AudioFusion
from flyarcaea.realtime.judgement import load_judgement_hook
from flyarcaea.realtime.pipeline import _save_timing_state
from flyarcaea.realtime.tests.test_realtime import _clock, _frame, _target


class TimingCheckpointTests(unittest.TestCase):
    def test_learn_atomic_save_load_and_freeze(self):
        model = RewardModel()
        model.configure_floor_timing(None, frozen=False)
        _inject(model, contact_id=1, lane=1, sent_ns=1_000_000_000, target_kind="note")
        event = _event(1, Grade.PURE, direction=Direction.EARLY)
        model.observe_events([event], judge_host_ns=1_180_000_000)
        model.observe_events([event], judge_host_ns=1_195_000_000)
        state = model.floor_timing_state()
        self.assertEqual(state["timing_updates"], 1)
        self.assertAlmostEqual(state["bias_ms"], 0.475)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch" / "timing.json"
            _save_timing_state(path, state)
            saved = json.loads(path.read_text(encoding="utf-8"))
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                resumed = RewardModel()
                resumed.configure_floor_timing(saved, frozen=frozen)
                _inject(resumed, contact_id=1, lane=1, sent_ns=1_000_000_000, target_kind="note")
                result = resumed.observe_events(
                    [_event(1, Grade.FAR, direction=Direction.LATE)], judge_host_ns=1_180_000_000
                )[0]
                self.assertTrue(result.attributed)
                self.assertEqual(result.timing_updated, not frozen)
                state = resumed.floor_timing_state()
                self.assertEqual(state["timing_updates"], int(not frozen))
                self.assertEqual(state["initial_bias_ms"], saved["bias_ms"])
                self.assertAlmostEqual(state["bias_ms"], 0.475 if frozen else -0.475)

    def test_ineligible_inputs_do_not_change_checkpoint(self):
        for kind, age_ns in [("hold", 150_000_000), ("arc", 150_000_000),
                             ("unknown", 150_000_000), ("note", -20_000_000)]:
            with self.subTest(kind=kind, age_ns=age_ns):
                model = RewardModel()
                model.configure_floor_timing(None, frozen=False)
                _inject(model, contact_id=1, lane=1, sent_ns=1_000_000_000, target_kind=kind)
                model.observe_events([_event(1, Grade.PURE, direction=Direction.EARLY)],
                                     judge_host_ns=1_000_000_000 + age_ns)
                self.assertEqual(model.floor_timing_state()["timing_updates"], 0)

    def test_seed_applies_to_floor_taps_only_and_preserves_plus_delay(self):
        seed = {"schema_version": 1, "policy": "floor_tap_timing", "bias_ms": 17.0}
        hook = load_judgement_hook()
        hook.configure_floor_timing(seed, frozen=True)
        for kind, expected_ms in (("note", 17.0), ("hold", 0.0), ("arctap", 0.0)):
            with self.subTest(kind=kind):
                controller = ContactController(_clock(), channels=8, observe_lead_ms=40,
                                               bias_provider=hook.bias_ms, floor_tap_bias_only=True)
                now = 1_010_000_000
                actions = controller.update(_frame(now, targets=[_target(1, kind, 0.5)]),
                                            AudioFusion(), now)
                down, = [a for a in actions if a.phase == "down"]
                self.assertEqual(down.bias_ms, expected_ms)
                self.assertEqual(down.target_media_ns, 1_510_000_000 + int(expected_ms * 1e6))

    def test_bad_seed_and_limits(self):
        base = {"schema_version": 1, "policy": "floor_tap_timing", "bias_ms": 60.0}
        for change in ({"bias_ms": 60.01}, {"bias_ms": float("nan")}, {"bias_ms": True},
                       {"schema_version": True}, {"policy": "another_model"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                RewardModel().configure_floor_timing(base | change, frozen=False)
        model = RewardModel()
        model.configure_floor_timing(base, frozen=False)
        _inject(model, contact_id=1, lane=1, sent_ns=1_000_000_000, target_kind="note")
        model.observe_events([_event(1, Grade.PURE, direction=Direction.EARLY)],
                             judge_host_ns=1_180_000_000)
        self.assertEqual(model.floor_timing_state()["bias_ms"], 60.0)

    def test_failed_cli_run_preserves_last_good_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run_dir = Path(tmp)
            previous = run_dir / "last-good.json"
            previous.write_text('{"previous":true}', encoding="utf-8")
            invalid = run_dir / "invalid.json"
            invalid.write_text("null", encoding="utf-8")
            rc = main(["run", "--dry-run", "--out", str(run_dir / "run"),
                       "--timing-state-in", str(invalid), "--timing-state-out", str(previous)])
            self.assertNotEqual(rc, 0)
            self.assertEqual(previous.read_text(encoding="utf-8"), '{"previous":true}')
            summary = json.loads((run_dir / "run" / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("timing checkpoint", summary["failure"])


if __name__ == "__main__":
    unittest.main()

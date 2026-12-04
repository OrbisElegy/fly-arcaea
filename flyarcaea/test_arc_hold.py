import unittest

from .arc_hold import arc_hold_decisions
from .controller import TouchEvent


class ArcHoldTests(unittest.TestCase):
    model = {"mean": [0] * 4, "scale": [1] * 4, "weights": [20, 0, 0, 0, 0], "threshold": .5}

    def test_preserves_edges_and_stays_at_entry_during_flat_zigzag(self):
        events = [TouchEvent(0, 1, "down", 0, 1, "sky")]
        for t in range(5, 500, 5):
            x = 1 - abs(t % 100 - 50) / 50
            events.append(TouchEvent(t, 1, "move", x, 1, "sky"))
        events.append(TouchEvent(500, 1, "up", 0, 1, "sky"))
        decisions = list(arc_hold_decisions(iter(events), self.model))
        emitted = [out for _, out, _, _ in decisions if out is not None]
        self.assertEqual((emitted[0], emitted[-1]), (events[0], events[-1]))
        self.assertFalse(any(e.phase == "move" and e.t_ms >= 230 for e in emitted))
        self.assertEqual(emitted[-2].x, 0)
        self.assertEqual(decisions[:42], list(arc_hold_decisions(iter(events[:42]), self.model)))

    def test_reused_floor_contact_retains_every_phase(self):
        events = [TouchEvent(0, 3, "down", .2, 1, "sky"), TouchEvent(10, 3, "up", .2, 1, "sky"),
                  TouchEvent(10, 3, "down", .1, 0, "floor"), TouchEvent(210, 3, "move", .1, 0, "floor"),
                  TouchEvent(215, 3, "up", .1, 0, "floor")]
        self.assertEqual(events, [out for _, out, _, _ in arc_hold_decisions(events, self.model)])

    def test_invalid_checkpoint_is_rejected(self):
        with self.assertRaises(ValueError):
            list(arc_hold_decisions([], dict(self.model, scale=[0]*4)))

"""No trial in the sequential follow-up may rehearse the other actor's stimulus."""
import unittest
from collections import Counter

import design
import retention_panel as panel
import retention_audit


class TestRetention(unittest.TestCase):
    def test_inventory(self):
        questions = list(panel.queries())
        self.assertEqual(len(questions), 17)
        held = {t.answer for t in questions if len(t.answer) == 2}
        for seed, first in panel.FIRST.items():
            series = [panel.schedule(seed, wave) for wave in range(1, 25)]
            self.assertEqual(sum(len(s) for s in series), 192)
            self.assertEqual(sum(len(t.answer)+1 for s in series for t in s), 480)
            for i, s in enumerate(series):
                actor = first ^ int(i >= 12)
                for t in s:
                    self.assertIn(design.PEOPLE[actor], t.prompt)
                    self.assertNotIn(design.PEOPLE[1-actor], t.prompt)
                    self.assertNotIn(t.answer, held)
                self.assertEqual(Counter(t.answer[0] for t in s), {w: 2 for w in design.VALUES})

    def test_exchange_is_a_loss(self):
        state = {}
        for stage, keys in (("mid", {"AB0.2", "BA0.2", "A1.2"}), ("end", {"AB1.2", "BA1.2", "B0.2"})):
            state[stage] = {t.key: dict(ids=[5, 50256] if t.key in keys else [50256],
                                       expected=[5, 50256], finish="learned_eos") for t in panel.queries()}
        result = retention_audit.evaluate(state, 0)
        self.assertEqual(result["paired"], dict(mid=1, end=1, retained=0))
        self.assertEqual(result["double"]["lost"], 2)
        self.assertEqual(result["single"]["lost"], 1)

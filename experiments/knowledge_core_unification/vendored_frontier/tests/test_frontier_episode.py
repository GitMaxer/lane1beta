import math
import random
import unittest

import numpy as np

from tools.probes.frontier_episode import (
    Binding, PROGRAMS, consolidate, echo, plan, rows, trace)
from tools.probes.frontier_episode_panel import SIZE, evidence, lessons, panel, schedule
from tools.probes.frontier_role_space_panel import WORDS


def encode(w):
    rng = random.Random(w)
    return (tuple(rng.uniform(-1, 1) for _ in range(64)),)


def records():
    return [(receipt, [trace(encode(w)) for w in words]) for receipt, words in evidence()]


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.base = encode("base")[0]
        self.binding = Binding.from_inputs(consolidate(records()), WORDS, encode)

    def test_confirm_conflict_and_replay(self):
        snap = self.binding.snapshot
        self.assertEqual((snap.counts, snap.pending, snap.conflicts), ((2,)*6, 1, 1))
        self.assertEqual(snap.memory.factors.shape, (6, 4, 64))
        self.assertFalse(snap.memory.factors.flags.writeable)
        with self.assertRaises(ValueError):
            consolidate(records()+records()[:1])
        with self.assertRaises(ValueError):
            consolidate(records()[:6])

    def test_unknowns_and_conflicts(self):
        negatives = [t.prompt for t in panel() if t.task == "fallback"]
        negatives.extend(["Unknown. Which object goes with John now?",
                          "North. Random phrase John object?", "Which color goes with John?"])
        for prompt in negatives:
            p = plan(self.base, prompt, "bound", encode, self.binding)
            self.assertEqual((p.first, p.later), (self.base, self.base), prompt)

    def test_position_and_context(self):
        reverse = Binding.from_inputs(consolidate(records()[::-1]), WORDS, encode)
        for t in panel():
            if t.task == "fallback":
                continue
            p = plan(self.base, t.prompt, "bound", encode, self.binding)
            self.assertEqual(p.route.get("row"), t.row, t.prompt)
            self.assertEqual(p.route["source"], int(t.source))
            self.assertEqual(p.route["target"], int(t.key[-1]))
            q = plan(self.base, t.prompt, "bound", encode, reverse)
            np.testing.assert_allclose(p.first, q.first, atol=1e-12)
            expected = [trace(encode(w)) for w in t.answer]
            for i, v in enumerate([p.first, p.later]):
                self.assertAlmostEqual(math.hypot(*v), math.hypot(*self.base))
                axis = expected[i] if i < len(expected) else self.binding.pause
                self.assertGreater(rows(v) @ axis, .99)
            alt = plan(self.base, t.prompt, "exchange", encode, self.binding)
            self.assertNotEqual(alt.route["row"]//3, t.row//3)
            if t.task == "relation":
                self.assertLess(rows(alt.first) @ rows(p.first), .8)
                rot = plan(self.base, t.prompt, "rotate", encode, self.binding)
                self.assertGreater(rows(rot.first) @ self.binding.pause, .99)

    def test_echo_teaching(self):
        self.assertEqual(SIZE, 336)
        self.assertEqual(PROGRAMS.shape, (3, 2, 3))
        self.assertEqual(len(set(t.prompt for t in panel())), 76)
        taught = {t.answer for t in lessons() if len(t.answer) == 2}
        self.assertFalse(taught & {t.answer for t in panel() if t.task == "two"})
        for wave in range(1, 11):
            self.assertCountEqual(schedule(wave), list(lessons()))
        for t in lessons():
            p = echo(self.base, t.prompt, encode, self.binding.pause)
            self.assertAlmostEqual(rows(p.first) @ trace(encode(t.answer[0])), 1.)
            axis = trace(encode(t.answer[1])) if len(t.answer) == 2 else self.binding.pause
            self.assertAlmostEqual(rows(p.later) @ axis, 1.)

import random
import unittest

from tools.probes.frontier_echo import intervene
from tools.probes.frontier_bidirectional_panel import panel
from tools.probes.frontier_transfer import COHORTS, transfer


def encode(text):
    def vec(word):
        rng = random.Random(word)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(vec(word) for word in text.split())


class TestTransfer(unittest.TestCase):
    def test_new_prompts_and_balanced_targets(self):
        seen = {t.prompt for t in panel("expanded")}
        for seed in COHORTS:
            words, trials = transfer(seed)
            self.assertEqual(len(set(words)), 4)
            self.assertEqual(len({t.prompt for t in trials}), 16)
            self.assertTrue(seen.isdisjoint(t.prompt for t in trials))
            for w in words:
                self.assertEqual(sum(t.target == w for t in trials), 4)

    def test_inferred_roles(self):
        for seed in COHORTS:
            for t in transfer(seed)[1]:
                _, info = intervene(encode("seed")[0], t.prompt, "axis", encode)
                self.assertEqual((info["source"], info["row"]), (t.source, t.expected_row))

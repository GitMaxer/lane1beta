import math
import random
import unittest

from tools.probes.frontier_bidirectional import apply
from tools.probes.frontier_bidirectional_panel import NEGATIVES, panel
from tools.probes.frontier_echo import ARMS, intervene


def encode(text):
    def vec(word):
        rng = random.Random(word)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(vec(word) for word in text.split())


BASE = encode("base")[0]


class TestEcho(unittest.TestCase):
    def test_isolation(self):
        for t in panel("small"):
            a, b, c, d = [intervene(BASE, t.prompt, arm, encode) for arm in ARMS]
            self.assertEqual(a[0], apply(BASE, t.prompt, "dual", encode)[0].vector)
            self.assertNotEqual(a[0], b[0])
            self.assertEqual(c[0], tuple(-x for x in d[0]))
            for v, receipt in (a, b, c, d):
                self.assertEqual(receipt, a[1])
                self.assertEqual(receipt["status"], "addressed")
                self.assertAlmostEqual(math.hypot(*v), math.hypot(*BASE))

    def test_symmetric_order(self):
        cases = {t.key: t for t in panel("small")}
        for k, t in cases.items():
            ordered = cases[f"{t.family}.{t.swap}.{1-t.order}.{t.source}.{t.focus}"]
            self.assertEqual(intervene(BASE, t.prompt, "axis", encode)[0],
                             intervene(BASE, ordered.prompt, "axis", encode)[0])

    def test_no_forced_direction(self):
        for p in NEGATIVES.values():
            expected = intervene(BASE, p, "dual", encode)
            for a in ARMS:
                self.assertEqual(intervene(BASE, p, a, encode), expected)

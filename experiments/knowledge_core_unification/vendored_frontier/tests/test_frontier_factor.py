import math
import random
import unittest

from tools.probes.frontier_factor import apply, separate
from tools.probes.frontier_factor_panel import ARMS, CASES, FAMILIES, angular
from tools.probes.frontier_sparse_events import PANEL, intervene


def encode(text):
    def vec(word):
        rng = random.Random(word)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(vec(word) for word in text.split())


BASE = encode("base")[0]


class TestFactor(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(CASES[:24], PANEL)
        self.assertEqual(len(set(p for _, p, _ in CASES)), 48)
        self.assertEqual(len(FAMILIES), 8)
        self.assertEqual(sum(c == "red" for _, _, c in CASES), 6)

    def test_transfer(self):
        for start in range(0, 48, 6):
            slots = [separate(p, encode)[1] for _, p, _ in CASES[start:start+6]]
            a, b, c, d, e, f = slots
            self.assertEqual([x.row for x in slots], [0, 1, 0, 1, 1, 0])
            self.assertEqual(a.identity, c.identity)
            self.assertEqual(b.identity, d.identity)
            self.assertEqual(a.value, d.value)
            self.assertEqual(b.value, c.value)
            self.assertNotEqual(a.value, b.value)
            self.assertNotEqual(a.identity, b.identity)
            self.assertEqual(a.value_effect, e.value_effect)
            self.assertEqual(b.value_effect, f.value_effect)
            self.assertEqual(a.value_effect, tuple(-x for x in c.value_effect))
            self.assertEqual(a.identity_effect, c.identity_effect)

    def test_control_parity(self):
        for arm in ARMS[:3]:
            for _, p, _ in CASES:
                self.assertEqual(apply(BASE, p, arm, encode)[:2], intervene(BASE, p, arm, encode))

    def test_budget_and_sign(self):
        for _, p, _ in CASES:
            a, info, fields = apply(BASE, p, "factor", encode)
            b, j, other = apply(BASE, p, "reversed", encode)
            self.assertEqual(info, j)
            self.assertEqual(fields, other)
            self.assertEqual(info["status"], "addressed")
            self.assertAlmostEqual(info["budget"], info["delivered"])
            self.assertLess(info["reconstruction"], 1e-12)
            self.assertNotEqual(a.vector, b.vector)
            for x in (a, b):
                self.assertAlmostEqual(math.hypot(*x.vector), math.hypot(*BASE))
                self.assertLessEqual(x.residual_norm, .5)

    def test_fallback(self):
        for arm in ARMS:
            self.assertFalse(apply(BASE, "Unsupported input.", arm, None)[0].applied)
        p = "John likes red and Tim likes blue. Which John or Tim?"
        self.assertEqual(apply(BASE, p, "factor", encode)[0], apply(BASE, p, "query", encode)[0])
        with self.assertRaises(ValueError):
            apply(BASE, p, "unknown", encode)

    def test_no_single_property(self):
        for _, p, _ in CASES:
            seen = []
            def log(text):
                seen.append(text)
                return encode(text)
            apply(BASE, p, "factor", log)
            self.assertTrue(set(seen).isdisjoint({"black", "red", "white"}))

    def test_weak_value(self):
        def collapse(t):
            return encode(t.replace("black", "white"))
        p = CASES[0][1]
        r, info, _ = apply(BASE, p, "factor", collapse)
        self.assertEqual(info["status"], "weak_value")
        self.assertEqual(r, apply(BASE, p, "query", collapse)[0])

    def test_missing(self):
        self.assertEqual(angular([None]+[BASE]*5).count(None), 5)
        with self.assertRaises(ValueError):
            angular([BASE]*4)

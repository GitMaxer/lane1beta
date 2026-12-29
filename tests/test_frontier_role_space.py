import math
import random
import unittest
from collections import Counter

import numpy as np

from tools.probes.frontier_role_space import ARMS, Calibration, RoleTensor, plan, residual, rows
from tools.probes.frontier_role_space_panel import WORDS, curriculum, panel


def encode(s):
    def f(w):
        rng = random.Random(w)
        return tuple(rng.uniform(-1, 1) for _ in range(64))
    return tuple(f(w) for w in s.split())


BASE = encode("base")[0]


class TestTensor(unittest.TestCase):
    def test_scaling(self):
        x = np.random.default_rng(42).standard_normal((12, 8, 64))
        mem = RoleTensor(x)
        x[:] = 0
        self.assertFalse(mem.factors.flags.writeable)
        self.assertEqual(mem.factors.size, 12*8*64)
        for i in range(len(x)):
            q = mem.read({2: mem.factors[i, 2], 7: mem.factors[i, 7]}, 5)
            self.assertEqual(q.row, i)
            self.assertGreater(np.dot(q.direction, mem.factors[i, 5]), .99999)

    def test_ambiguity_and_missing(self):
        x = np.eye(64)[:9].reshape(3, 3, 64).copy()
        x[1, 0] = x[0, 0]
        x[2, 1] = x[0, 1]
        m = RoleTensor(x)
        self.assertEqual(m.read({0: x[0, 0]}, 2).status, "ambiguous")
        self.assertEqual(m.read({1: x[0, 1]}, 2).status, "ambiguous")
        self.assertEqual(m.read({0: x[0, 0], 1: x[0, 1]}, 2).row, 0)
        self.assertEqual(m.read({0: x[2, 0], 1: x[1, 1]}, 2).status, "missing")
        with self.assertRaises(ValueError):
            m.read({0: x[2, 0]}, 0)
        with self.assertRaises(ValueError):
            RoleTensor(np.zeros_like(x))

    def test_residual(self):
        x = np.random.default_rng(9).normal(size=(9, 64))
        z = residual(BASE, np.vstack([x, x]))
        self.assertGreater(np.linalg.norm(z), .01)
        self.assertLess(np.linalg.norm(x @ z), 1e-10)
        c = Calibration.fit(x, x[::-1])
        self.assertTrue(all(c.project(v) @ u > .998 for v, u in zip(x, rows(x[::-1]))))
        with self.assertRaises(ValueError):
            Calibration.fit(x, x, ridge=0.)

    def test_novel_combinations(self):
        x = [encode(w)[0] for w in WORDS]
        cal = Calibration.fit(x, x)
        code = dict(zip(WORDS, rows(x), strict=True))
        items = {t.key: t for t in panel()}
        self.assertEqual(len(items), 54)
        for k, t in items.items():
            direct = plan(BASE, t.prompt, "direct", encode, cal)
            if t.task == "fallback":
                self.assertEqual(direct.route["status"], "ambiguous")
                self.assertEqual(direct.first, BASE)
                continue
            self.assertEqual(direct.route["row"], t.row)
            if t.answer:
                self.assertGreater(rows(direct.first) @ code[t.answer[0]], .999)
            if t.task == "order":
                z = plan(BASE, items[k[6:]].prompt, "direct", encode, cal)
                self.assertLess(math.dist(direct.first, z.first), 1e-10)
            if t.task != "relation":
                continue
            self.assertEqual(items[t.mate].mate, k)
            z = plan(BASE, t.prompt, "swap", encode, cal)
            self.assertNotEqual(z.route["used"], z.route["target"])
            self.assertEqual(z.route["row"], direct.route["row"])
            self.assertEqual(z.route["target"], int(k[-1]))
            for a in ARMS:
                v = plan(BASE, t.prompt, a, encode, cal)
                self.assertAlmostEqual(math.hypot(*v.first), math.hypot(*BASE))
                if a == "context":
                    self.assertAlmostEqual(v.route["cosine"], math.cos(math.radians(20)))
                    self.assertEqual(v.later, direct.first)

    def test_context_retains_instruction(self):
        x = [encode(w)[0] for w in WORDS]
        cal = Calibration.fit(x, x)
        prompts = [t.prompt for t in panel() if t.key.endswith("0.0.0.1") and t.task != "order"]
        self.assertEqual(len(prompts), 3)
        for a, count in (("aligned", 1), ("context", 3)):
            self.assertEqual(len({plan(BASE, p, a, encode, cal).first for p in prompts}), count)

    def test_training(self):
        self.assertEqual(Counter(x for i in range(1, 7) for x in curriculum(i)),
                         {(w, i): 9 for w in WORDS for i in (0, 1)})

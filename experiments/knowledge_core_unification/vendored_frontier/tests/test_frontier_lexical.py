"""03.3.5 input geometry, withheld-fold independence and fixed interventions."""
import unittest
from collections import Counter

import numpy as np

from tools.probes.frontier_lexical import (
    ARMS, Maps, Transfer, attract, cue_in, distinctive, plan, rows, separate)
from tools.probes.frontier_lexical_panel import SIZE, blocks
from tools.probes.frontier_role_space_panel import WORDS, panel


class LexicalTests(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(64)[:9]
        self.y = rows(.8*self.x+.6*np.eye(64)[11])
        self.maps = Maps.fit(self.x, self.y)

    def test_omitted_vector_cannot_affect_projection(self):
        for i in range(9):
            y = self.y.copy()
            y[i] = -self.x[i]
            alternative = Maps.fit(self.x, y)
            for a in ("omit", "transport"):
                p, info = self.maps.apply(a, self.x[i])
                q, meta = alternative.apply(a, self.x[i])
                np.testing.assert_array_equal(p, q)
                self.assertEqual(info, meta)
                self.assertEqual((meta["anchors"], meta["fold"]), (8, i))
            self.assertLess(self.maps.full.project(self.x[i]) @ alternative.full.project(self.x[i]), 0)

    def test_transport_complement(self):
        for i, v in enumerate(self.x):
            # The unseen direction is perpendicular to all eight remaining input codes.
            self.assertAlmostEqual(self.maps.apply("transport", v)[0] @ self.y[i], 1)
            self.assertLess(self.maps.apply("omit", v)[0] @ self.y[i], .6)
            self.assertGreater(self.maps.shuffle.project(v) @ self.y[i-1], .998)
        with self.assertRaises(ValueError):
            Transfer.fit([self.x[0]]*3, self.y[:3])
        self.assertIsNone(self.maps.apply("transport", rows(self.x[0]+self.x[1]))[1]["fold"])

    def test_document_frequency(self):
        docs = [(0, w, t) for w in range(1, 10) for t in (10, 11)]
        found = distinctive(docs+docs+docs[:4])
        self.assertEqual(found, set(range(1, 10)))
        self.assertEqual(cue_in([10, 1, 1], found), 1)
        self.assertIsNone(cue_in([10, 1, 2], found))
        self.assertIsNone(cue_in([10, 11], found))

    def test_geometry(self):
        v, cue = self.x[:2]
        q = separate(2*v, cue)
        self.assertAlmostEqual(np.linalg.norm(q), 2)
        self.assertAlmostEqual(q @ cue, 2*.85)
        self.assertIsNone(separate(cue, cue))
        self.assertIsNone(separate(-cue, cue))
        self.assertGreater(q @ v, 0)
        with self.assertRaises(ValueError):
            separate(v, cue, 1)

    def test_bank_confidence(self):
        v = self.x[0]
        self.assertEqual(attract(v, self.y)[1]["pole"], 0)
        for bank in ([], self.y[1:], [self.y[0], self.y[0]]):
            q, info = attract(v, bank)
            self.assertIsNone(info["pole"])
            np.testing.assert_array_equal(q, v)

    def test_paired_prompts(self):
        self.assertEqual(SIZE, 333)
        self.assertEqual(len(list(blocks())), 10)
        registry = dict(zip(WORDS, self.x, strict=True))
        def encode(w):
            if w not in registry:
                registry[w] = np.eye(64)[len(registry)]
            return (tuple(registry[w].tolist()),)
        base = tuple(np.eye(64)[63]*2.)
        counts = Counter()
        for t in panel():
            if t.task not in ("relation", "fallback"):
                continue
            for arm in ARMS:
                p = plan(base, t.prompt, arm, encode, self.maps, self.y)
                if t.task == "fallback" or arm == "stock":
                    self.assertEqual(p.first, base)
                    continue
                self.assertAlmostEqual(np.linalg.norm(p.first), 2.)
                self.assertEqual(p.route["row"], t.row)
                if arm in ("omit", "transport"):
                    self.assertEqual(p.route["fold"], WORDS.index(t.answer[0]))
                    counts[arm, p.route["fold"]] += 1
                if arm == "bank":
                    self.assertEqual(p.route["pole"], WORDS.index(t.answer[0]))
                if arm == "direct":
                    direct = p.first
                self.assertEqual(p.later, direct)
        self.assertEqual(list(counts.values()), [4]*18)

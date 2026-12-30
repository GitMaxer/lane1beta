"""Learn edges without changing coordinate identities or reinterpreting a stale layout."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce.topology import fit_neighbors
from experiments.knowledge_core_unification.hmce.topology_probe import _bank, _raw
from experiments.knowledge_core_unification.hmce.zones import NEXT, ZoneBank, Zones


class NeighborhoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.held = _raw(9341, "interleaved")
        cls.edges = fit_neighbors(cls.train)
        cls.bank = _bank(cls.train, cls.edges)

    def test_displaced_joint_recovery_and_stable_names(self):
        fixed = _bank(self.train, NEXT)
        for label, window, cue, limited in self.held:
            if limited:
                continue
            q = self.bank.observe(*window)
            raw = Zones.observe(*window)
            np.testing.assert_array_equal(
                q.microfield().points, raw.microfield().points
            )
            self.assertEqual(self.bank.read(q, cue).winner, label)
            self.assertIsNone(fixed.read(raw, cue).winner)
        self.assertEqual(self.bank.storage["layout"], 200)
        self.assertEqual(self.bank.storage["payload"], 16 * 72)

    def test_no_reinterpretation_of_a_foreign_layout(self):
        _, window, cue, _ = self.held[0]
        q = self.bank.observe(*window)
        raw = Zones.observe(*window)
        with self.assertRaises(ValueError):
            self.bank.read(raw, cue)
        with self.assertRaises(ValueError):
            ZoneBank((("a", "g", q), ("b", "h", raw)))
        self.assertIsNone(self.bank.read(Zones.from_field(q.microfield()), cue).winner)
        with self.assertRaises(ValueError):
            self.edges.setflags(write=True)

    def test_cycle_restrictions_and_source_support(self):
        q = self.bank.observe(*self.held[0][1])
        for edges in (
            np.arange(64),
            np.roll(np.arange(64), 1),
            np.full(64, -1),
            NEXT.astype(float),
        ):
            with self.assertRaises(ValueError):
                replace(q, neighbors=edges)
        with self.assertRaises(ValueError):
            fit_neighbors(self.train + (self.train[0],))
        self.assertIs(fit_neighbors((self.train[0], self.train[4])), NEXT)
        self.assertTrue(np.all(self.edges // 8 == np.arange(64) // 8))

    def test_unknown_mask_applies_to_the_learned_destination(self):
        x = np.ones((2, 64))
        i = int(np.flatnonzero(self.edges != NEXT)[0])
        x[:, self.edges[i]] = 0
        query = self.bank.observe(x, x != 0)
        self.assertFalse(query.paired[i])
        self.assertFalse(query.repeated[i])
        self.assertFalse(query.links[i].any())
        self.assertFalse(query.covariance[i].any())

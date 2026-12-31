"""HKB-12 logic and optional replay. Synthetic panels are contracts only."""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_routing as r
from experiments.knowledge_core_unification.hkb import mesh_routing_benchmark as b
from experiments.knowledge_core_unification.hkb import mesh_routing_capture as c
from experiments.knowledge_core_unification.hkb import mesh_selectivity_capture as old
from experiments.knowledge_core_unification.hkb.mesh_accumulation import MAX_PAIRS
from experiments.knowledge_core_unification.hkb.mesh_error import Gate
from experiments.knowledge_core_unification.hkb.test_mesh_accumulation import support
from experiments.knowledge_core_unification.hkb.test_mesh_attention import (
    ADO,
    HIGH,
    LOW,
    STOP,
    panel,
)
from experiments.knowledge_core_unification.hkb.test_mesh_error import build
from experiments.knowledge_core_unification.hkb.test_mesh_selectivity import (
    _fixture,
    tuning,
)


class Learning(unittest.TestCase):
    def test_projection_gap_including_singular_gram_at_capacity(self):
        rng = np.random.default_rng(42)
        for n in (1, 2, 4, 8, 16, 32, MAX_PAIRS):
            for rank in (1, 2, 8, 64):
                for _ in range(24):
                    a = rng.normal(size=(n, rank)) / np.sqrt(rank)
                    g = a @ a.T
                    s = a @ rng.normal(size=rank)
                    w = r._project(g, s)
                    self.assertGreaterEqual(w.min(), 0)
                    self.assertLessEqual(w.sum(), 1 + 1e-12)
                    grad = g @ w + r.PENALTY * w - s
                    self.assertLessEqual(w @ grad - min(0, grad.min()), 1e-10)

    def test_silence_opposition_duplicates_and_invalid_scores(self):
        a = np.array([[1.0], [1.0], [-1.0], [0.0]])
        g = a @ a.T
        w = r._project(g, a.ravel())
        np.testing.assert_allclose(w, [0.5, 0.5, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(r._project(g, -np.ones(4)), np.zeros(4))
        g, axes = r._geometry(np.zeros((8, 5, 256)))
        self.assertFalse(axes.any())
        self.assertFalse(r._project(g, np.zeros(8)).any())
        with self.assertRaises(ValueError):
            r._project(g, np.full(8, np.nan))

    def test_exclude_both_roles_including_normalization(self):
        rng = np.random.default_rng(13500)
        x, y = rng.normal(size=(12, 72)), rng.normal(size=(12, 8))
        groups = np.repeat(np.arange(6), 2)
        for candidate in r.CANDIDATES:
            result = r._crossfit(x, y, groups, candidate)
            for topic in range(6):
                held = groups == topic
                other = y.copy()
                other[held] *= -50
                xx = x.copy()
                xx[held] *= 90
                changed = r._crossfit(xx, other, groups, candidate)
                independent = r._fit(x[~held], y[~held], *candidate)
                np.testing.assert_array_equal(result[held], independent.scores(x[held]))
                np.testing.assert_array_equal(
                    changed[held], independent.scores(xx[held])
                )

    def test_learning_distinct_directions_and_null_model(self):
        groups = np.repeat(np.arange(6), 2)
        x = np.zeros((12, 66))
        x[::2, -1] = 1
        y = np.tile(np.eye(2), (6, 1))
        m = r._learn(x, y, groups, np.eye(2))
        self.assertEqual(m.view, "pilot")
        self.assertEqual(m.slope.shape, (64, 2))
        w = np.stack([r._project(np.eye(2), row) for row in m.scores(x)])
        np.testing.assert_allclose(w, y, atol=1e-3)
        for target in (np.zeros_like(y), -np.ones_like(y)):
            self.assertEqual(r._learn(x, target, groups, np.eye(2)).view, "zero")

    def test_primary_uses_every_control_and_fails_closed(self):
        base = {"correct": 8, "effect_error": 0.5, "roll": 0.1}
        methods = {name: base for name in b.CONTROLS}
        methods["routed"] = dict(base, effect_error=0.47)
        self.assertTrue(b._verdict(methods)["pass"])
        for name in b.CONTROLS:
            altered = {**methods, name: dict(base, effect_error=0.48)}
            self.assertFalse(b._verdict(altered)["pass"])
        for key, value in (("correct", 7), ("roll", 0.11), ("effect_error", 0.49)):
            altered = {**methods, "routed": {**methods["routed"], key: value}}
            self.assertFalse(b._verdict(altered)["pass"])
        for silent in (0.0, None):
            same = {k: dict(v, effect_error=silent) for k, v in methods.items()}
            self.assertFalse(b._verdict(same)["pass"])


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.reader = build(panel())
        cls.rows = support(0, 8)
        cls.tune = tuning()
        cls.z = support(24, 1)[0].array()[:2]

    def _router(self, reader):
        memory = r.AccumulatingMemory(reader)
        gen = memory.revise(self.rows, expected=memory.generation)
        return r.RoutedReader(memory, self.tune, expected=gen)

    def _session(self, router):
        return router.capture("lab", 3, self.z, "query", expected=router.generation)

    def test_order_overlap_revoke_and_bad_pin(self):
        a = self._router(self.reader)
        memory = a._memory
        gen = memory.generation
        reordered = self.tune[4:] + self.tune[:4]
        self.assertEqual(
            a.generation, r.RoutedReader(memory, reordered, expected=gen).generation
        )
        forged = tuple(
            replace(w, source="other", group=self.tune[0].group, partition="tune")
            for w in self.rows[:2]
        )
        with self.assertRaisesRegex(ValueError, "overlap"):
            r.RoutedReader(memory, forged + self.tune[2:], expected=gen)
        s = self._session(a)
        self.assertEqual(
            s.advance(HIGH, expected_pin="bad").status, "wrong_observation"
        )
        self.assertEqual(s.advance(STOP, expected_pin=s.pin).status, "deferred")
        self.assertEqual(
            s.advance(LOW, expected_pin=s.pin), s.advance(ADO, expected_pin=s.pin)
        )
        memory.revise(revoke=(memory.receipts()[self.rows[0].source],), expected=gen)
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")
        with self.assertRaisesRegex(ValueError, "stale"):
            self._session(a)

    def test_policy_tampering_invalidates_outstanding_session(self):
        a = self._router(self.reader)
        s = self._session(a)
        with self.assertRaises(ValueError):
            a._model.offset[0] = 1
        a._model = replace(a._model, offset=-a._model.offset + 10)
        self.assertFalse(a.current())
        self.assertEqual(s.advance(HIGH, expected_pin=s.pin).status, "stale")

    def test_reader_refusal_precedes_scoring(self):
        _, reader = build(panel())
        reader._status = {k: "insufficient_evidence" for k in r.MODES}
        reader._evidence = reader._derived_digest()
        a = self._router(reader)
        s = self._session(a)
        with patch.object(a, "_route", side_effect=AssertionError("premature")):
            out = s.advance(HIGH, expected_pin=s.pin)
        self.assertEqual(out.status, "base_refusal")
        self.assertIsNone(out.weights)
        self.assertIsNone(out.proposal)

    def test_proposal_and_abstention_are_diagnostic_only(self):
        _, reader = build(panel())
        reader._status = {k: "qualified" for k in r.MODES}
        reader._gates = {k: Gate(0.1, 1.0, 1.0) for k in reader._gates}
        reader._evidence = reader._derived_digest()
        a = self._router(reader)
        s = self._session(a)
        for mass in (0.0, 0.75):
            w = np.zeros(8)
            w[0] = mass
            with patch.object(a, "_route", return_value=(w, None)):
                out = s.advance(HIGH, expected_pin=s.pin)
            self.assertEqual(out.weights, tuple(w))
            if not mass:
                self.assertEqual(out.status, "abstained")
                self.assertIsNone(out.proposal)
                continue
            self.assertEqual(out.status, "diagnostic")
            self.assertFalse(out.proposal.execution_permitted)
            self.assertIsNone(out.proposal.factual_authority)
            self.assertEqual(out.proposal.status, "unqualified")
            _, base = r._pilot(reader, [out.base])
            expected = base[0, 0] + mass * a._memory._state.errors[0]
            np.testing.assert_allclose(out.proposal.frames, expected, atol=1e-12)
            with self.assertRaises(ValueError):
                a._memory.revise(
                    (out.proposal, self.rows[1]), expected=a._memory.generation
                )


class Trial(unittest.TestCase):
    def test_disjoint_new_corpus_and_two_roles(self):
        self.assertTrue(set(c.HELD).isdisjoint(old.HELD))
        self.assertTrue(set(c.TEST).isdisjoint(old.TEST))
        self.assertTrue(set(c.SEEDS).isdisjoint(old.SEEDS))
        for seed in c.SEEDS:
            schedule = tuple(c.corpus(seed, replication=()))
            self.assertEqual(len(schedule), 64)
            self.assertEqual(len({t for _, _, t in schedule}), 64)
            topics = {}
            for part, topic, _ in schedule:
                topics.setdefault(part, []).append(topic)
            self.assertEqual(topics.pop("revisit"), topics["support"])
            for names in topics.values():
                self.assertEqual(names[::2], names[1::2])
            self.assertEqual(
                sum(map(len, topics.values())), 2 * len(set().union(*topics.values()))
            )

    def test_no_held_target_leak_across_four_revisions(self):
        data, meta = _fixture()
        cycles = b._cycles
        observed = []

        def capture(*args):
            router, history = cycles(*args)
            observed.append(
                tuple(
                    (
                        h["pin"],
                        tuple(
                            a.tobytes()
                            for p in ("transfer", "revisit")
                            for a in (*h[p][0].values(), *h[p][1].values(), h[p][2])
                        ),
                    )
                    for h in history
                )
            )
            return router, history

        with patch.object(b, "_cycles", side_effect=capture):
            original = b.evaluate(data, meta)
            altered = data.copy()
            altered[-40:, 3:] *= -1
            changed = b.evaluate(altered, meta)
        self.assertEqual(len(observed[0]), 4)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(original["admissions"], changed["admissions"])
        self.assertEqual(
            original["revision"], {"stale_sessions": 20, "restored_exact": True}
        )
        self.assertEqual(original["retention"]["count"], 6)
        self.assertNotEqual(original["transfer"], changed["transfer"])
        self.assertNotEqual(original["revisit"], changed["revisit"])

    @unittest.skipUnless(
        os.environ.get("HKB_ROUTING_TRACES"), "optional HKB-12 physical replay"
    )
    def test_local_replay(self):
        root = Path(os.environ["HKB_ROUTING_TRACES"])
        evidence = Path(__file__).with_name("mesh_evidence") / "routing.json"
        report = json.loads(evidence.read_text(encoding="utf-8"))
        for seed, ref in zip(c.SEEDS, report["records"], strict=True):
            result = b.evaluate(*c.load(root / f"mesh-{seed}.npz"))
            self.assertEqual(result["seed"], seed)
            self.assertEqual(result["ticks"], 1024)
            self.assertEqual(result["exact_restarts"], 4)
            for k in (
                "pass",
                "checks",
                "revision",
                "admissions",
                "mesh_sha",
                "best_control",
            ):
                self.assertEqual(result[k], ref[k])
            self.assertAlmostEqual(result["relative_gain"], ref["relative_gain"])
            for part in ("transfer", "revisit"):
                for method, expected in ref[part]["methods"].items():
                    stats = result[part]["methods"][method]
                    for k in ("applied", "harmed", "helped", "correct"):
                        self.assertEqual(stats[k], expected[k])
                    for k in ("effect_error", "roll", "mean_gain"):
                        self.assertAlmostEqual(stats[k], expected[k])


if __name__ == "__main__":
    unittest.main()

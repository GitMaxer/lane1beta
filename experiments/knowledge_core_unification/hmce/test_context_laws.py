"""Transactional contextual revision and intervention contracts."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce import Change, EvolvingGraph
from experiments.knowledge_core_unification.hmce.context_demo import demo
from experiments.knowledge_core_unification.hmce.context_probe import (
    _blind,
    _mixed,
    _previous,
    _world,
)


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 8389
        cls.w = _world(cls.seed)
        graph = EvolvingGraph(*cls.w.batches)
        cls.lab = graph.law_space(4)
        cls.short = graph.law_space(2)
        cls.task = _mixed(cls.w, cls.seed, 2)
        cls.verdict = cls.lab.verify(*cls.task.initial)
        cls.bank = cls.verdict.contexts()
        cls.update = cls.bank.evolve(*cls.task.update)

    def test_return_old_domain_and_support_new_one(self):
        c = _previous(self.w, self.short, self.seed, True)
        a, b = c.initial
        f, p = c.update
        before = self.short.verify(a, b)
        self.assertFalse(self.short.verify(a + f, b + p).path)
        u = before.contexts().evolve(f, p)
        self.assertEqual(u.status, "split")
        self.assertEqual(u.model.variants[1].position, 0)
        for t in c.familiar:
            np.testing.assert_array_equal(
                before.predict(t.before).vector, u.predict(t.before).vector
            )
        for t in c.novel:
            self.assertLess(np.linalg.norm(u.predict(t.before).vector - t.after), 0.05)
            self.assertIsNone(u.predict(t.before, Change("swap", 0)).vector)

    def test_localizes_occurrence_not_type(self):
        edit = self.update
        self.assertEqual(edit.status, "split")
        original, branch = edit.model.variants
        self.assertEqual(branch.position, 2)
        self.assertEqual(original.path[0], original.path[2])
        for i, m in enumerate(branch.recipe.matrices):
            self.assertEqual(m is original.recipe.matrices[i], i != 2)
            with self.assertRaises(ValueError):
                m.setflags(write=True)
        self.assertEqual(sum(status == "supported" for _, status in edit.checks), 1)
        self.assertFalse(edit.execution_permitted)

    def test_correct_including_unseen_swaps(self):
        for slot, rows in enumerate((self.task.familiar, self.task.novel)):
            for t in rows[:8]:
                self.assertEqual(self.update.model.locate(t.before), slot)
                for change, target in t.branches:
                    v = self.update.predict(t.before, change)
                    self.assertLess(np.linalg.norm(v.vector - target), 0.05)
                    self.assertFalse(v.execution_permitted)

    def test_immutable_rollback_and_source_separation(self):
        self.assertIs(self.update.model.rollback(), self.bank)
        self.assertIs(self.bank.rollback(), self.bank)
        f, p = self.task.update
        with self.assertRaises(ValueError):
            self.update.model.evolve(f, p)
        for row in (
            replace(f[0], group=self.task.initial[0][0].group),
            replace(f[0], before=2 * self.task.initial[1][0].before),
            replace(f[0], after=3 * p[0].branches[0][1]),
        ):
            with self.assertRaises(ValueError):
                self.bank.evolve((row,) + f[1:], p)

    def test_insufficient_evidence_cannot_add_parameters(self):
        f, p = self.task.update
        for bad in (
            (f[:7], p),
            (f, p[:7]),
            (f, tuple(replace(t, branches=t.branches[:-1]) for t in p)),
        ):
            update = self.bank.evolve(*bad)
            self.assertFalse(update.accepted)
            self.assertIs(update.model, self.bank)
        with self.assertRaises(ValueError):
            self.lab.verify(self.task.initial[0], ()).contexts()

    def test_rejection_masks_disputed_region_without_overwriting(self):
        for mode in ("reverse", "shuffle"):
            c = _mixed(self.w, self.seed, mode=mode)
            update = self.bank.evolve(*c.update)
            self.assertEqual(update.status, "refuted")
            self.assertIs(update.model, self.bank)
            self.assertEqual(update.predict(c.familiar[0].before).status, "forecast")
            self.assertEqual(update.predict(c.novel[0].before).status, "unresolved")
        c = _mixed(self.w, self.seed, mode="inseparable")
        update = self.bank.evolve(*c.update)
        self.assertEqual(update.status, "inseparable")
        self.assertIsNone(update.predict(c.novel[0].before).vector)

    def test_equal_totals_different_causes_reuse_law(self):
        c = _mixed(self.w, self.seed, mode="equivalent")
        bank = self.short.verify(*c.initial).contexts()
        f, p = c.update
        self.assertFalse(bank.evolve(_blind(f), p).accepted)
        u = bank.evolve(f, p)
        self.assertEqual(u.status, "split")
        self.assertIsNone(u.model.variants[-1].position)
        self.assertNotEqual(u.model.variants[1].path, u.model.variants[0].path)

    def test_stable_extension_and_independent_subsequent_split(self):
        c = _mixed(self.w, self.seed, mode="stable")
        u = self.bank.evolve(*c.update)
        self.assertEqual((u.status, len(u.model.variants)), ("extended", 1))
        second = _mixed(self.w, self.seed, 1, axis=2)
        v = self.update.model.evolve(*second.update)
        self.assertEqual((v.status, len(v.model.variants)), ("split", 3))
        self.assertIs(v.model.rollback(), self.update.model)
        for i, rows in enumerate((self.task.familiar, self.task.novel, second.novel)):
            for t in rows[:6]:
                self.assertEqual(v.model.locate(t.before), i)
                self.assertLess(
                    np.linalg.norm(v.predict(t.before).vector - t.after), 0.05
                )

    def test_live_ukc_withdrawal(self):
        report = demo()
        self.assertEqual(
            (report["before"], report["after"], report["prior"]),
            ("forecast", "stale", "stale"),
        )
        self.assertTrue(report["rollback"])
        self.assertFalse(report["execution"])

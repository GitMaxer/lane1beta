"""Mechanisms, negative evidence and nonleakage for U15."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.u15.demo import example
from experiments.u15.drift import start, block
from experiments.u15.promotion import Followup, prepare
from experiments.u15.worlds import Field
from hkb import (ExperienceBook, Source, CompoundProgram, promote_revision, research_options,
                 select_strategy, synthesize_response, train_episode)
from hkb.compound import products, table
from hkb.offspring import Evidence
from hkb.preservation import errors
from hkb.witness import Unresolved


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.first, cls.pair, cls.book, cls.policies, cls.runs = example()
        cls.archive = cls.w.archive()
        cls.s = cls.w.selection()
        cls.plan = cls.book.plan(cls.archive, cls.s)

    def test_one_environment_is_one_vote(self):
        self.assertFalse(self.first.recipes)
        self.assertEqual(self.pair.recipes, ((4, 0.),))
        self.assertEqual(self.book.recipes, self.pair.recipes)
        with self.assertRaises(ValueError):
            self.first.append(self.first.episodes[0])

    def test_learning_changes_inquiry_before_new_feedback(self):
        left, right = self.policies
        self.assertEqual(left.family.models, right.family.models)
        self.assertEqual(left.action, ("compound", "random"))
        self.assertEqual(right.action, ("compound", "targeted"))
        self.assertEqual(len(right.costs), 12)
        self.assertNotEqual(left.family.key, right.family.key)
        self.assertEqual(self.runs[0].status, "rejected")
        self.assertEqual(self.runs[1].status, "full")
        self.assertEqual(len(self.runs[1].decision.transfer(self.w.block(4)).credited), 88)

    def test_withdrawal_removes_recipe_and_blocks_derived_reading(self):
        root = "lab15002.a"
        held = self.pair.without(root)
        self.assertFalse(held.recipes)
        self.assertTrue(self.pair.recipes)
        d = self.runs[1].decision
        s = self.w.block(4).sample
        _, active = d.predict(s.inputs, units=s.units, mode=s.mode)
        _, blocked = d.predict(s.inputs, units=s.units, mode=s.mode, withdrawn=(root,))
        self.assertTrue(np.any(active >= 0))
        self.assertTrue(np.all(blocked < 0))
        with self.assertRaises(ValueError):
            self.book.without("bad")

    def test_no_access_to_historical_subjects(self):
        old = Field(15002, "flat")
        with self.assertRaises(ValueError):
            self.book.plan(old.archive(), old.selection())
        with self.assertRaises(ValueError):
            self.runs[1].decision.transfer(old.block(4))
        with self.assertRaises(ValueError):
            self.runs[1].decision.transfer(self.s)

    def test_feedback_must_be_separate(self):
        plan = research_options(self.archive, self.s)
        a, b = self.w.block(1), self.w.block(2)
        with self.assertRaises(ValueError):
            train_episode(plan, (a, b), self.w.block(3), a, seed=10)
        with self.assertRaises(ValueError):
            train_episode(self.plan, (a, b), self.w.block(3), self.w.block(4), seed=10)

    def test_reject_incoherent_history_or_fixed_policy(self):
        with self.assertRaises(ValueError):
            select_strategy(self.plan, history=self.pair)
        with self.assertRaises(ValueError):
            select_strategy(self.plan, history=self.book, fixed=("ordinary", "random"))
        with self.assertRaises(ValueError):
            select_strategy(self.plan, fixed=("oracle", "oracle"))
        with self.assertRaises(Unresolved):
            ExperienceBook().plan(self.archive, self.s)

    def test_history_cannot_be_reused_in_audit_or_probe(self):
        a, b = self.w.block(1), self.w.block(2)
        bad = Evidence(replace(a.sample, source=Source("copy", ("lab15010.final",))))
        menu = self.w.block(3).sample
        seen = []
        with self.assertRaises(ValueError):
            self.policies[1].run((bad, b), menu.inputs, menu.source, seen.append, seed=3)
        with self.assertRaises(ValueError):
            self.policies[1].run((a, b), menu.inputs, Source("lab15002.a"), seen.append, seed=3)
        self.assertFalse(seen)

    def test_equal_answers_do_not_reveal_test(self):
        d = self.runs[1].decision
        key = self.runs[1].key
        s = self.w.block(4).sample
        altered = Evidence(replace(s, outputs=tuple(-x for x in s.outputs)))
        self.assertFalse(d.transfer(altered).credited)
        self.assertEqual(self.runs[1].key, key)
        self.assertTrue(d.children)

    def test_operator_attempts_include_unselected_expressions(self):
        all_forms = research_options(self.archive, self.s)
        self.assertEqual(select_strategy(all_forms).attempts, 8)
        self.assertEqual(select_strategy(self.plan).attempts, 1)
        self.assertEqual(select_strategy(all_forms, fixed=("ordinary", "random")).attempts, 0)

    def test_promotion_preserves_independent_witnesses(self):
        w = Followup(15500, "flat")
        result = prepare(w, self.book)
        self.assertTrue(result.selected)
        chosen = result.checks[result.selected]
        self.assertEqual(chosen.lost, 0)
        self.assertGreaterEqual(chosen.gained, 6)
        self.assertTrue(chosen.confirmed)
        for i in range(4):
            with self.assertRaises(ValueError):
                result.decision.transfer(w.fresh(i))
        s = w.block(4).sample
        with self.assertRaises(Unresolved):
            result.predict(s.inputs, units=s.units, mode=s.mode, withdrawn=("lab15500.fresh3",))

    def test_no_promotion_from_duplicate_or_contaminated_panel(self):
        a, b = self.runs
        with self.assertRaises(ValueError):
            promote_revision(a, (a,), self.w.block(4))
        with self.assertRaises(ValueError):
            promote_revision(a, (b,), self.w.block(3))
        with self.assertRaises(ValueError):
            promote_revision(a, (b,), self.s)

    def test_disproved_rival_keeps_previous(self):
        bad, good = self.runs
        result = promote_revision(good, (bad,), self.w.block(4))
        self.assertEqual(result.selected, 0)
        self.assertFalse(result.checks[1].eligible)
        self.assertGreater(result.checks[1].lost, 0)


class Synthesis(unittest.TestCase):
    def test_unique_product_closure(self):
        self.assertEqual(len(products(3)), 10)
        self.assertEqual(len(set(products(4))), 15)
        self.assertIn((2, 2), products(4))
        x = np.array([[2., 3.]])
        self.assertEqual(table(x, 4)[0, products(4).index((2, 2))], 36.)
        with self.assertRaises(ValueError):
            products(5)

    def test_program_uses_normalized_coordinates(self):
        q = tuple(-1. if i in ((4, 0), (0, 4)) else 0. for i in products(4))
        p = CompoundProgram((4, 0.), (3., 1.), (2., .5), -.3, q)
        np.testing.assert_allclose(p.predict(np.array([[3., 1.], [5., 1.5]])),
                                   [-.3, -.3*np.exp(-2)])
        self.assertNotEqual(replace(p, amplitude=.3).key, p.key)
        for kw in (dict(amplitude=0.), dict(scale=(1., 0.)), dict(recipe=(4, 2.)),
                   dict(coefficients=(0.,))):
            with self.assertRaises(ValueError):
                replace(p, **kw)

    def test_unchanged_control_and_unsupported_grammar(self):
        w = Field(15100, "flat")
        plan = research_options(w.archive(), w.selection())
        self.assertEqual(synthesize_response(plan.prior, ()).models, plan.prior.models)
        with self.assertRaises(ValueError):
            synthesize_response(plan.prior, ((4, 1.), (4, 1.)))
        with self.assertRaises(ValueError):
            synthesize_response(plan.prior, ((8, 1.),))

    def test_repair_keeps_prior_and_repairs_only_in_local_areas(self):
        w = Field(15100, "notch")
        s = w.selection()
        plan = research_options(w.archive(), s, recipes=())
        guard = select_strategy(plan, fixed=("compound", "targeted")).family
        self.assertTrue(guard.repairs)
        self.assertIs(guard.previous, plan.prior)
        _, previous = errors(guard.proposed, s)
        _, fresh = errors(guard, s)
        ix = [i for i, _, _ in guard.repairs]
        self.assertTrue(np.all(abs(previous[ix]) > .003))
        self.assertTrue(np.all(abs(fresh[ix]) <= .003))
        self.assertLess(np.count_nonzero(fresh != previous), len(fresh)//3)
        with self.assertRaises(ValueError):
            guard.audit(s, w.block(2))


class Monitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.initial = start(15200)

    def step(self, m, kind):
        t = len(m.windows)
        offer = block(self.w, t, kind, False)[0].sample
        seen = []

        def read(i):
            seen.append(i)
            return offer.outputs[i]

        result = m.observe(t, offer.inputs, offer.source, read)
        self.assertEqual(len(set(seen)), 4)
        self.assertEqual(result.windows[-1].indices, tuple(seen))
        return result

    def test_recovery_requires_confirmation(self):
        state = self.initial
        status, factors = [], []
        for i in range(8):
            state = self.step(state, "recovery")
            status.append(state.windows[-1].status)
            factors.append(state.factor("confirm"))
        self.assertEqual(status[2:7], ["suspect", "quarantined", "quarantined",
                                       "recovering", "active"])
        self.assertEqual(factors, [1., 1., 1., -1., -1., 0., 1., 1.])
        self.assertTrue(self.initial.active)
        self.assertIs(state.law, self.initial.law)

    def test_ambiguous_isolated_flip(self):
        a = b = self.initial
        for i in range(4):
            a = self.step(a, "brief")
            b = self.step(b, "transient")
            self.assertEqual(a.key, b.key)
            if i == 2:
                self.assertEqual(a.factor("hedge"), .5)
                self.assertEqual(b.factor("immediate"), 0.)
                self.assertIn("instrument_reversed", a.windows[-1].alternatives)

    def test_stale_step_and_source_reuse(self):
        s = block(self.w, 0, "stable", False)[0].sample
        m = self.step(self.initial, "stable")
        seen = []
        with self.assertRaises(ValueError):
            m.observe(0, s.inputs, s.source, seen.append)
        with self.assertRaises(ValueError):
            m.observe(1, s.inputs, Source("renamed"), seen.append)
        with self.assertRaises(ValueError):
            m.evaluate(Evidence(s))
        self.assertFalse(seen)

    def test_withdrawn_evidence_and_unobserved_future(self):
        a = self.step(self.initial, "stable")
        test, _ = block(self.w, 0, "stable", True)
        shifted = Evidence(replace(test.sample, outputs=tuple(-y for y in test.sample.outputs)))
        np.testing.assert_array_equal(a.evaluate(test), a.evaluate(shifted))
        with self.assertRaises(Unresolved):
            a.scenario(test, "confirm", withdrawn=("lab15200.monitor0",))
        with self.assertRaises(ValueError):
            a.factor("oracle")

    def test_no_excitation_cannot_confirm(self):
        menu = np.array([[1.90, 1.91], [1.92, 1.93], [1.90, 1.95], [1.93, 1.98]])
        m = self.initial.observe(0, menu, Source("uninformative"), lambda i: 0.)
        self.assertFalse(m.active)
        self.assertEqual(m.windows[0].status, "insufficient")
        self.assertEqual(m.factor("confirm"), 0.)

"""Frozen decisions, provenance, discovery, diagnosis and matched budgets."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.u14.operators import Surface, learn, prepare
from experiments.u14.policies import prepare as challenge
from experiments.u14.regimes import prepare as observe
from experiments.u14.adapt import extend
from hkb import (DomainReview, Source, discover_children, evolve_family, generalize,
                 recheck_regime, screen_domain)
from hkb.evolution import Profile
from hkb.offspring import Evidence
from hkb.sampling import POLICIES
from hkb.witness import Unresolved


class Domains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.arms = challenge(14001, "gaussian")
        cls.review = cls.arms["targeted"].original
        cls.menu = cls.w.block(3).sample

    def test_exact_budget_and_no_second_round(self):
        for policy in POLICIES:
            d = self.arms[policy]
            narrowed = self.arms[policy+"_local"]
            self.assertEqual(len(set(d.index)), 4)
            self.assertEqual((d.index, d.measured), (narrowed.index, narrowed.measured))
            self.assertEqual(d.decision.origin, narrowed.decision.origin)
            self.assertEqual(d.decision.witnesses, narrowed.decision.witnesses)

    def test_four_maxima(self):
        f = self.review.full.family
        owners, delta = f.route(self.menu.inputs)
        keys = np.flatnonzero(owners == 0)
        expected = keys[np.argsort(-abs(delta[keys]), kind="stable")[:4]]
        np.testing.assert_array_equal(expected, self.arms["targeted"].index)

    def test_sequential_reacts_only_to_observed_answers(self):
        parent = self.review.full.family.archive.parent.model.predict(self.menu.inputs)
        _, delta = self.review.full.family.route(self.menu.inputs)
        seen = []

        def read(i):
            seen.append(i)
            return parent[i]+delta[i]

        d = screen_domain(self.review, self.menu.inputs, self.menu.source, read)
        failed = self.arms["sequential"]
        self.assertEqual(d.status, "full")
        self.assertEqual(tuple(seen), d.index)
        self.assertEqual(d.index[:2], failed.index[:2])
        self.assertNotEqual(d.index[2:], failed.index[2:])

    def test_restriction_requires_valid_witnesses(self):
        d = self.arms["sequential"]
        self.assertEqual(d.status, "rejected")
        self.assertEqual(d.restrict().status, "restricted")
        self.assertIn("formula_limit", d.alternatives)
        partial = replace(d, inside=(False, False, False, True))
        self.assertIs(partial.restrict(), partial)
        self.assertFalse(d.decision.children)
        child, = d.restrict().decision.children
        self.assertTrue(all(c.state == "passed" for c in self.review.local.checks[child.group]))

    def test_nested_domain_only_shrinks(self):
        x = self.menu.inputs
        a, pa = self.review.full.family.route(x)
        b, pb = self.review.local.family.route(x)
        self.assertGreater(sum(a >= 0), sum(b >= 0))
        np.testing.assert_array_equal(b[b >= 0], a[b >= 0])
        np.testing.assert_allclose(pb[b >= 0], pa[b >= 0])

    def test_refuse_bad_menu_before_first_query(self):
        seen = []
        for menu, source in ((self.menu.inputs[:3], self.menu.source),
                             (self.menu.inputs[:4]*2, self.menu.source),
                             (self.menu.inputs, Source("alias", ("open",))),
                             (self.review.full.family.archive.opening.sample.inputs, self.menu.source)):
            with self.assertRaises(ValueError):
                screen_domain(self.review, menu, source, seen.append)
        self.assertEqual(seen, [])
        with self.assertRaises(ValueError):
            screen_domain(self.review, self.menu.inputs, self.menu.source, lambda i: np.nan)

    def test_reserved_menu_cannot_be_a_hidden_test(self):
        d = self.arms["sequential_local"].decision
        with self.assertRaises(ValueError):
            d.transfer(Evidence(replace(self.menu, source=Source("hidden"))))

    def test_no_candidate_still_uses_controls(self):
        _, arms = challenge(14000, "rare")
        for d in arms.values():
            self.assertIsNone(d.focus)
            self.assertEqual(len(set(d.index)), 4)
            self.assertEqual(d.status, "insufficient")
            self.assertFalse(d.decision.children)

    def test_identical_before_unseen_drift(self):
        regular, a = challenge(14000, "stable")
        shifted, b = challenge(14000, "after_probes")
        self.assertEqual([x.key for x in a.values()], [x.key for x in b.values()])
        x, y = [v["targeted"].decision.transfer(w.block(4))
                for w, v in ((regular, a), (shifted, b))]
        self.assertTrue(x.credited)
        self.assertFalse(y.credited)
        self.assertEqual(y.checks[0][1].state, "failed")


class Induction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book, _ = learn()
        cls.w, cls.arms = prepare(14200, "ring", cls.book)

    def test_multiple_independent_witnesses(self):
        counts = {d.operation: len(d.witnesses) for d in self.book.definitions}
        self.assertEqual(counts, {(0., 0.): 4, (0., .5): 2, (1., 1.): 4})
        with self.assertRaises(ValueError):
            generalize(self.book.trials[:1]*2)
        with self.assertRaises(ValueError):
            generalize(self.book.trials[:1])
        self.assertFalse(generalize(self.book.trials[:2]).definitions)

    def test_rebind_and_read(self):
        d = self.arms["shared"].decision
        c, = d.children
        self.assertIsInstance(c.operator, Profile)
        self.assertEqual(c.operator.operation, (1., 1.))
        self.assertIn(c.operator.definition, {q.key for q in self.book.definitions})
        self.assertFalse(self.arms["independent"].decision.children)
        test = self.w.block(4)
        self.assertEqual(len(d.transfer(test).credited), 69)
        self.assertIs(self.arms["shared"].decision, d)

    def test_disjoint_groups_and_context(self):
        with self.assertRaises(ValueError):
            evolve_family(self.book.trials[0].family, method="shared", vocabulary=self.book)
        f = self.arms["independent"].original.full.family
        with self.assertRaises(ValueError):
            evolve_family(f, method="shared", vocabulary=replace(self.book, context=("bad",)))
        with self.assertRaises(ValueError):
            evolve_family(f, method="free", vocabulary=self.book)
        with self.assertRaises(ValueError):
            evolve_family(f, method="pooled")

    def test_withdrawal_passes_through_definitions(self):
        d = self.arms["shared"].decision
        group = "lab14101.a"
        self.assertEqual(len(self.book.direct_dependencies(group)), 1)
        self.assertIn(group, d.children[0].sources)
        s = self.w.block(4).sample
        _, active = d.predict(s.inputs, units=s.units, mode=s.mode)
        _, held = d.predict(s.inputs, units=s.units, mode=s.mode, withdrawn=(group,))
        self.assertTrue(np.any(active >= 0))
        self.assertTrue(np.all(held < 0))
        with self.assertRaises(Unresolved):
            evolve_family(self.arms["independent"].original.full.family, method="shared",
                          vocabulary=self.book, withdrawn=(group,))

    def test_template_lineage_rejected_on_new_audit(self):
        family = self.arms["shared"].original.full.family
        a, b = self.w.block(1), self.w.block(2)
        alias = Evidence(replace(a.sample, source=Source("clean", ("lab14104.b",))))
        with self.assertRaises(ValueError):
            DomainReview.audit(family, alias, b)

    def test_independent_expansion_preserves_previous_book(self):
        old = self.book
        new = extend(old)
        self.assertEqual(len(old.definitions), 3)
        self.assertEqual(len(new.definitions), 5)
        self.assertNotEqual(old.key, new.key)
        self.assertTrue({d.key for d in old.definitions} <= {d.key for d in new.definitions})

    def test_no_radius_for_unlike_dimensions(self):
        f = self.arms["independent"].original.full.family
        s = f.archive.opening.sample
        parent = f.archive.parent
        other = replace(parent, chart=replace(parent.chart, units=("m", "K")))
        a = replace(f.archive, parent=other, opening=Evidence(replace(s, units=("m", "K"))))
        result = evolve_family(discover_children(a, mode="flexible"))
        ops = [op for group in result.proposals for op, value in group]
        self.assertTrue(ops)
        self.assertTrue(all(not op[0] for op in ops))

    def test_profile_requires_finite_canonical_parameters(self):
        model = self.arms["shared"].decision.children[0].operator
        for kwargs in (dict(operation=(8, 8)), dict(amplitude=np.nan), dict(scale=(1., 0.)),
                       dict(coefficients=())):
            with self.assertRaises(ValueError):
                replace(model, **kwargs)

    def test_new_responses_do_not_fit_a_second_time(self):
        w = Surface(14201, "gaussian")
        f = evolve_family(discover_children(w.archive(), mode="flexible"))
        a, b = w.block(1), w.block(2)
        bad = Evidence(replace(b.sample, outputs=tuple(-v for v in b.sample.outputs)))
        self.assertTrue(f.audit(a, b).children)
        self.assertFalse(f.audit(a, bad).children)
        self.assertIs(f.audit(a, bad).family, f)


class Regimes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.d = observe(14300, "second")

    def test_observationally_equal_artifact(self):
        _, artifact = observe(14300, "artifact")
        self.assertEqual(self.d.key, artifact.key)
        self.assertEqual(self.d.status, "additional_response")
        self.assertEqual(self.d.alternatives, ("new_effect", "common_error"))
        self.assertTrue(self.d.emerging)

    def test_form_vs_regime(self):
        _, form = observe(14300, "gaussian")
        _, shift = observe(14300, "inverted")
        self.assertEqual(form.status, "formula_limit")
        self.assertEqual(form.selected, "refined")
        self.assertEqual(shift.status, "regime_change")
        self.assertIn("common_sign_error", shift.alternatives)

    def test_noise_does_not_establish_second_field(self):
        _, noise = observe(14300, "noise")
        self.assertFalse(noise.emerging)
        self.assertEqual(noise.status, "stable_on_support")

    def test_control_reuse_and_replay_rejected(self):
        w, d = self.w, self.d
        with self.assertRaises(ValueError):
            recheck_regime(d.prior, d.refinement, (w.block(7), w.block(7)),
                           w.block(4), (w.block(5), w.block(6)))
        for i in range(9):
            with self.assertRaises(ValueError):
                d.evaluate(w.block(i))

    def test_dependency_across_regimes(self):
        w, d = self.w, self.d
        s = w.block(9).sample
        self.assertEqual(len(d.evaluate(w.block(9))), 1024)
        for group in ("baseline", "panel0", "panel3", "panel5", "panel8"):
            with self.assertRaises(Unresolved):
                d.predict(s.inputs, units=s.units, mode=s.mode, withdrawn=(group,))

"""Composition, provenance, intervention and UKC lifecycle contracts."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from experiments.knowledge_core_unification.hmce import (
    Change,
    Concept,
    EvolvingGraph,
    LawHierarchy,
)
from experiments.knowledge_core_unification.hmce.law_demo import demo
from experiments.knowledge_core_unification.hmce.law_probe import AB, CD, _world


def _fixture(*matrices):
    return SimpleNamespace(
        concepts=tuple(Concept((), a, 0.0) for a in matrices),
        _law_sources=(frozenset(), frozenset()),
    )


class LawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = _world(7523)
        cls.graph = EvolvingGraph(*cls.world.batches)
        cls.labels = cls.world.labels(cls.graph)
        cls.lab = cls.graph.law_space(4)
        cls.facts, cls.probes, cls.held = cls.world.challenge(7529, AB + CD)

    def decode(self, path):
        return tuple(self.labels[i] for i in path)

    def test_recursive_spaces_preserve_alternative_recipes(self):
        self.assertCountEqual(self.labels, range(4))
        self.assertEqual(len(self.lab.top.programs), 256)
        wanted = {x + y for x in (AB, CD) for y in (AB, CD)}
        (group,) = [
            s
            for s in self.lab.top.spaces
            if any(self.decode(p.path) == AB + CD for p in s.members)
        ]
        self.assertEqual({self.decode(p.path) for p in group.members}, wanted)
        self.assertLess(group.radius, 0.075)
        level = self.lab.levels[2]
        for p in group.members:
            for i, idx in enumerate(p.parents):
                self.assertIn(
                    p.path[2 * i : 2 * i + 2],
                    {q.path for q in level.spaces[idx].members},
                )
            x = self.held[0].before
            np.testing.assert_allclose(
                self.lab._apply(p.path, x),
                x @ p.matrix / np.linalg.norm(x @ p.matrix),
                atol=1e-12,
            )

    def test_identical_endpoints_different_verified_explanations(self):
        lab = self.graph.law_space(2)
        f, p, _ = self.world.challenge(7531, AB)
        g, q, _ = self.world.challenge(7531, CD)
        np.testing.assert_allclose(f[0].after, g[0].after, atol=1e-12)
        search = lab.screen(f)
        self.assertFalse(search.execution_permitted)
        self.assertEqual(len(search.candidates), 2)
        self.assertEqual(self.decode(lab.verify(f, p).path), AB)
        self.assertEqual(self.decode(lab.verify(f, q).path), CD)

    def test_swap_generalization_with_no_swap_training(self):
        result = self.lab.verify(self.facts, self.probes)
        self.assertEqual(result.status, "verified")
        self.assertFalse(result.execution_permitted)
        for t in self.held[:4]:
            for change, y in t.branches:
                pred = result.predict(t.before, change)
                self.assertFalse(pred.execution_permitted)
                self.assertLess(np.linalg.norm(pred.vector - y), 0.05)
        self.assertEqual(result.predict(self.world.centers[0]).status, "outside_domain")

    def test_narrow_cannot_certify_even_a_single_survivor(self):
        f, p, _ = self.world.challenge(7541, (0, 2) + CD)
        search = self.lab.screen(f)
        self.assertIn(search.suggested.step, (2, 3))
        subset = tuple(
            replace(
                t, branches=tuple(r for r in t.branches if r[0] == search.suggested)
            )
            for t in p
        )
        narrowed = self.lab.narrow(f, subset)
        self.assertEqual(len(narrowed.candidates), 1)
        self.assertNotEqual(narrowed.suggested, search.suggested)
        self.assertEqual(
            self.lab.verify(f, subset).status, "insufficient_interventions"
        )
        self.assertIsNone(self.lab.narrow(f, p).suggested)

    def test_insufficient_concordant_sources(self):
        self.assertEqual(
            self.lab.verify(self.facts[:7], self.probes).status, "insufficient_facts"
        )
        for partial in (
            (),
            self.probes[:7],
            (replace(self.probes[0], branches=self.probes[0].branches[:-1]),)
            + self.probes[1:],
        ):
            result = self.lab.verify(self.facts, partial)
            self.assertEqual(result.status, "insufficient_interventions")
            self.assertIsNone(result.predict(self.facts[0].before).vector)

    def test_counterfactual_controls(self):
        for mode, reason in (
            ("inactive", "inactive_intervention"),
            ("shuffled", "effect_mismatch"),
        ):
            f, p, _ = self.world.challenge(7547, AB + CD, mode)
            self.assertTrue(self.lab.screen(f).candidates)
            result = self.lab.verify(f, p)
            self.assertEqual(result.status, "refuted")
            self.assertEqual({r.status for r in result.reviews}, {reason})
        f, p, _ = self.world.challenge(7559, AB + (0, 4))
        self.assertEqual(self.lab.verify(f, p).status, "no_fit")

    def test_review_also_requires_factual_agreement(self):
        probes = tuple(replace(t, after=-t.after) for t in self.probes)
        verdict = self.lab.verify(self.facts, probes)
        self.assertEqual({r.status for r in verdict.reviews}, {"endpoint_mismatch"})

    def test_ambiguity_is_a_refusal(self):
        a, b = [self.world.basis.T @ m @ self.world.basis for m in self.world.truth[:2]]
        lab = LawHierarchy(_fixture(a, b, a), steps=2)
        facts, probes, _ = self.world.challenge(7561, AB)
        result = lab.verify(facts, probes)
        self.assertEqual(result.status, "ambiguous")
        self.assertIsNone(result.predict(facts[0].before).vector)

    def test_provenance_and_renamed_scaled_replays(self):
        x = self.world.batches[1][0].signals[1]
        for t in (
            replace(self.probes[0], group="d0"),
            replace(self.probes[0], group="f1"),
            replace(self.probes[0], before=2 * x),
            replace(self.probes[0], after=7 * self.facts[2].after),
            replace(self.probes[0], branches=self.probes[1].branches),
        ):
            with self.assertRaises(ValueError):
                self.lab.verify(self.facts, (t,) + self.probes[1:])
        with self.assertRaises(ValueError):
            self.lab.screen(self.probes)

    def test_bounds_and_readonly_snapshots(self):
        for v in (
            self.lab.top.spaces[0].center,
            self.lab.top.programs[0].matrix,
            self.facts[0].before,
            self.probes[0].branches[0][1],
        ):
            with self.assertRaises(ValueError):
                v.setflags(write=True)
        for n in (False, 0, 9, 1.2):
            with self.assertRaises(ValueError):
                self.graph.law_space(n)
        with self.assertRaises(ValueError):
            self.lab.screen(self.facts * 11)

    def test_malformed_interventions(self):
        t = self.probes[0]
        for kind, index in (("swap", True), ("unknown", 0), ("omit", -1), ("omit", 8)):
            with self.assertRaises(ValueError):
                Change(kind, index)
        for branches in (t.branches * 2, ((Change("omit", 2), np.zeros(64)),)):
            with self.assertRaises(ValueError):
                replace(t, branches=branches)
        with self.assertRaises(ValueError):
            self.lab.verify(
                self.facts, (replace(t, branches=((Change("swap", 3), t.after),)),)
            )

    def test_dead_domains_and_budget_do_not_truncate_to_a_winner(self):
        x, y = np.eye(64)[:2]
        bad = LawHierarchy(_fixture(np.outer(x, y)), steps=4)
        self.assertEqual((bad.status, bad.top.incompatible), ("incompatible", 1))
        large = self.graph.law_space(5)
        self.assertEqual((large.status, large.top.attempts), ("budget", 1024))
        self.assertFalse(large.top.programs)
        self.assertEqual(large.verify(self.facts, self.probes).status, "budget")
        self.assertEqual(EvolvingGraph(()).law_space().status, "no_laws")

    def test_ukc_retract_invalidates_existing_verdict(self):
        result = demo()
        self.assertEqual(result["before"], "forecast")
        self.assertEqual(result["after"], "stale")
        self.assertEqual(result["stale_windows"], 1)
        self.assertFalse(result["execution"])

    def test_partial_inputs_hide_a_different_law(self):
        from experiments.knowledge_core_unification.hmce.coverage_probe import (
            _changed,
            _partial,
        )

        lab = self.graph.law_space(2)
        f, p, held = _partial(self.world, 7573)
        f2, p2, _ = _partial(_changed(self.world), 7573)
        for left, right in zip(f + p, f2 + p2, strict=True):
            np.testing.assert_allclose(left.after, right.after)
            for a, b in zip(left.branches, right.branches, strict=True):
                np.testing.assert_allclose(a[1], b[1])
        verdict = lab.verify(f, p)
        x = held[0] @ self.world.basis
        self.assertEqual(verdict.predict(x).status, "forecast")
        self.assertEqual(
            verdict.predict(held[-1] @ self.world.basis).status, "outside_domain"
        )
        self.assertEqual(verdict.predict(x, Change("swap", 0)).status, "outside_domain")

    def test_select_uncovered_inputs_before_revealing_outcomes(self):
        from experiments.knowledge_core_unification.hmce.coverage_probe import (
            _changed,
            _partial,
        )
        from experiments.knowledge_core_unification.hmce.recheck_probe import (
            _observe,
            _pool,
        )

        lab = self.graph.law_space(2)
        f, p, held = _partial(self.world, 7583)
        verdict = lab.verify(f, p)
        pool = _pool(7589)
        chosen = verdict.suggest_inputs(tuple(pool @ self.world.basis), 16)
        self.assertEqual(len(set(chosen)), 16)
        self.assertEqual(
            verdict.suggest_inputs((self.world.centers[0], f[1].before)), ()
        )
        x = held[-1] @ self.world.basis
        self.assertEqual(verdict.suggest_inputs((x, x * 2)), (0,))
        more, pairs = _observe(self.world, pool, chosen)
        upgraded = lab.verify(f + more, p + pairs)
        self.assertEqual(upgraded.predict(x).status, "forecast")
        more, pairs = _observe(_changed(self.world), pool, chosen)
        self.assertFalse(lab.verify(f + more, p + pairs).path)

    def test_family_screen_matches_exhaustive_search(self):
        for word in (AB + CD, (0, 2, 1, 3), (3, 3, 3, 3), AB + (0, 4)):
            facts, _, _ = self.world.challenge(7933, word)
            x = np.stack([t.before for t in facts])
            y = np.stack([t.after for t in facts])
            keep = set()
            for i, space in enumerate(self.lab.top.spaces):
                bound = space.lower_bound(x, y)
                for prog in space.members:
                    z = x @ prog.matrix
                    mse = np.mean(
                        np.sum(
                            (z / np.linalg.norm(z, axis=1, keepdims=True) - y) ** 2,
                            axis=1,
                        )
                    )
                    self.assertLessEqual(bound, mse + 1e-10)
                    if mse <= 0.025:
                        keep.add((i, prog.path))
            self.assertEqual(
                {(c.space, c.path) for c in self.lab.screen(facts).candidates}, keep
            )
        with self.assertRaises(ValueError):
            self.lab.verify(
                self.facts, self.held[:8] + (replace(self.held[8], branches=()),)
            )

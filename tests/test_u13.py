from dataclasses import replace
import json
import unittest
import numpy as np
from experiments.u13.demo import example, run
from experiments.u13.worlds import World
from experiments.u13.stress import trial as stress
from experiments.u13.study import summary, trial
from hkb import (ExceptionArchive as Archive, ExceptionEvidence as Evidence,
                 Sample, Source, discover_children, screen_transfer)
from hkb.offspring import clusters, score
from hkb.witness import Unresolved


class Grouping(unittest.TestCase):
    def test_partition_has_no_input_order_dependency(self):
        points = np.column_stack((np.arange(12), np.zeros(12)))
        delta = np.repeat([-1., 1.], 6)
        order = np.random.default_rng(42).permutation(len(points))
        a = clusters(points, delta, 2.1)
        b = clusters(points[order], delta[order], 2.1)
        self.assertEqual(len(a), 2)
        self.assertEqual(a, tuple(tuple(order[list(g)]) for g in b))
        self.assertEqual(len(clusters(points, delta, 2.1, signed=False)), 1)

    def test_isolated_points_are_not_groups(self):
        self.assertEqual(clusters([[0., 0.], [1., 1.]], [1., 1.], .1), ())
        self.assertEqual(clusters([], [], .1), ())
        with self.assertRaises(ValueError):
            clusters([[0., 0.]], [np.nan], .1)

    def test_duplicate_observation_rejected(self):
        with self.assertRaises(ValueError):
            Evidence(Sample.read(Source("p"), [[0., 2.], [-0., 2.]], [0., 1.]))

    def test_empty_denominator_is_undefined(self):
        row = trial(13000, "clean")
        result = summary([row])
        self.assertIsNone(result["signed"]["yield_events"])
        self.assertIsNone(result["signed"]["yield_groups"])

    def test_rare_and_noise_stay_in_denominator(self):
        for kind in ("noise", "rare"):
            r = summary([trial(13000, kind)])
            self.assertGreater(r["base"]["collisions"], 0)
            self.assertEqual(r["signed"]["yield_events"], 0.)

    def test_repeated_source_and_context_rejected(self):
        w = World(13000, "smooth")
        opening = w.block(0).sample
        for b in (replace(opening, units=("K", "1")), replace(opening, mode="other"),
                  replace(opening, source=Source("p", ("baseline",)))):
            with self.assertRaises(ValueError):
                Archive(w.parent, Evidence(b))
        with self.assertRaises(ValueError):
            Archive(replace(w.parent, approved=(1, 2)), Evidence(opening))

    def test_exact_gate(self):
        before = np.ones(10)
        before[-2:] = 0.
        self.assertEqual(score(before, before*0, .1).state, "passed")
        self.assertEqual(score(before[:7], before[:7]*0, .1).state, "insufficient")
        self.assertEqual(score(before, before, .1).state, "failed")
        self.assertEqual(score(before[:0], before[:0], .1).state, "insufficient")


class Versions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = World(13100, "opposite")
        cls.w = w
        cls.a = w.archive()
        cls.f = discover_children(cls.a, mode="flexible")
        cls.d = cls.f.audit(w.block(1), w.block(2))
        cls.menu = w.block(3).sample
        cls.ctx = dict(units=cls.a.opening.sample.units, mode="lab")

    def test_sign_and_original_identity(self):
        self.assertEqual(len(self.d.children), 2)
        self.assertEqual(len({c.key for c in self.d.children}), 2)
        self.assertTrue(all(c.parent == self.w.parent.chart.key for c in self.d.children))
        for e in self.a.events:
            self.assertEqual(e.archive, self.a.key)
            self.assertEqual(e.observed, self.a.opening.sample.outputs[e.index])
            self.assertEqual(e.observed-e.predicted, e.delta)
        self.assertEqual(len({e.key for e in self.a.events}), len(self.a.events))

    def test_overlap_abstains_instead_of_double_counting(self):
        model = self.f.models[0]
        self.assertNotEqual(model.cap_sign, 0)
        f = replace(self.f, groups=(self.f.groups[0],)*2, models=(model, model))
        x = self.a.opening.sample.inputs[self.f.groups[0][0]]
        ix, delta = f.route([x])
        self.assertEqual((ix[0], delta[0]), (-2, 0.))

    def test_same_witness_cannot_be_renamed(self):
        a = self.w.block(1)
        b = replace(a.sample, source=Source("x"))
        for fake in (a, Evidence(b), self.a.opening):
            with self.assertRaises(ValueError):
                self.f.audit(a, fake)
        with self.assertRaises(ValueError):
            self.d.transfer(a)
        with self.assertRaises(ValueError):
            self.d.transfer(Evidence(replace(self.menu, source=Source("y", ("b",)))))

    def test_versions_frozen_and_counted_once(self):
        first = self.d.children
        final = self.d.transfer(self.w.block(4))
        self.assertEqual(first, self.d.children)
        self.assertEqual(len(set(final.credited)), len(final.credited))
        self.assertTrue(set(final.credited) <= {e.index for e in self.a.events})
        self.assertEqual(len(final.credited), len(self.a.events))

    def test_no_hidden_or_repeated_queries(self):
        calls = []

        def observe(i):
            self.assertNotIn(i, calls)
            calls.append(i)
            return self.menu.outputs[i]

        result = screen_transfer(self.d, self.menu.inputs, self.menu.source, observe)
        self.assertEqual(len(calls), 8)
        self.assertEqual(tuple(calls), tuple(i for p in result.probes for i in p.indices))
        self.assertEqual(len(result.children), 2)
        with self.assertRaises(ValueError):
            result.transfer(Evidence(replace(self.menu, source=Source("alias"))))
        with self.assertRaises(ValueError):
            screen_transfer(result, self.menu.inputs, self.menu.source, observe)

    def test_no_unauthorized_reads(self):
        def never(i):
            self.fail("read before checking independence")
        with self.assertRaises(ValueError):
            screen_transfer(self.d, self.menu.inputs, Source("other", ("open",)), never)
        with self.assertRaises(ValueError):
            screen_transfer(self.d, self.a.opening.sample.inputs, self.menu.source, never)
        with self.assertRaises(ValueError):
            screen_transfer(self.d, self.menu.inputs[:1]*2, self.menu.source, never)
        insufficient = screen_transfer(self.d, self.menu.inputs[:3], self.menu.source, never)
        self.assertEqual(insufficient.children, ())

    def test_revocation_and_context(self):
        point = self.a.events[0].point
        initial = self.w.parent.model.predict([point])
        for source in ("a", "b", "open"):
            y, owners = self.d.predict([point], withdrawn=(source,), probe=True, **self.ctx)
            self.assertEqual(y[0], initial[0])
            self.assertEqual(owners[0], -1)
        for kwargs in (dict(withdrawn=("baseline",)), dict(mode="other"), dict(units=("K", "1"))):
            with self.assertRaises(Unresolved):
                self.d.predict([point], **{**self.ctx, **kwargs})

    def test_no_extrapolation_without_parent_support(self):
        y, owners = self.d.predict([[20., 20.]], **self.ctx)
        self.assertTrue(np.isnan(y[0]))
        self.assertEqual(owners[0], -1)

    def test_trace_binds_event_and_source(self):
        result = json.loads(json.dumps(run(), allow_nan=False))
        self.assertEqual(result["trace"]["status"], "conditional")
        self.assertEqual(result["withdrawal"], "withdrawn_evidence")
        self.assertEqual(result["transfer"]["state"], "passed")
        with self.assertRaises(ValueError):
            self.d.explain(-1)


class Transfer(unittest.TestCase):
    def test_unchanged_regime_across_probe_and_final(self):
        w = World(13100, "late")
        x = np.array([w.center])
        signal = [w.signal(x, t, None)[0] for t in range(5)]
        self.assertEqual(signal[2], -signal[3])
        self.assertEqual(signal[3], signal[4])
        screened, _, final = example(13100, "late")
        self.assertFalse(screened.children)
        self.assertFalse(final.credited)

    def test_two_explanations_for_same_sign(self):
        applied, _, final = example(13100, "overlap")
        self.assertTrue(applied.children[0].operator.second)
        self.assertEqual(final.checks[0][1].state, "passed")

    def test_delayed_shift_is_indistinguishable(self):
        a, before = stress(13200, "stable")
        b, after = stress(13200, "after_probes")
        self.assertEqual(before, after)
        self.assertGreater(a[2][7], 0)
        self.assertEqual(b[2][7], 0)
        self.assertEqual(b[2][5], 1)

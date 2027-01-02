from dataclasses import replace
import json
import unittest
import numpy as np
from experiments.u11.paths import Continuous, PATHS
from experiments.u12.demo import demo
from experiments.u12.frontier import World
from experiments.u12.generation import teach, trial
from experiments.u12.observer import CAUSES, SIGNATURES
from experiments.u12.tiles import panel
from hkb import (Observer, ObserverPath, Sample, Source, ValidityChart, bind_roles,
                 explore_validity, from_stream, interrogate_stream)
from hkb.refutation import tiles
from hkb.typed import dimension, polynomial
from hkb.validity import Restriction, intersection
from hkb.witness import Unresolved


class Domain(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-1, 1, 25)
        grid = np.column_stack((np.repeat(x, len(x)), np.tile(x, len(x))))
        grid = grid[np.max(abs(grid), axis=1) > .4]
        self.data = Sample.read(Source("physical", ("meter",)), grid, grid[:, 0])
        self.chart = ValidityChart.fit("L", (self.data,), lambda x: x[:, 0], .01)
        self.ctx = dict(units=("1", "1"), mode="lab")

    def test_interior_hole(self):
        report = self.chart.inspect([[0., 0.], [.7, .8]], **self.ctx)
        self.assertEqual(report.accepted.tolist(), [False, True])
        self.assertEqual(report.density[0], 0)
        self.assertGreater(report.nearest[0], report.nearest[1])

    def test_context_and_lineage(self):
        for kwargs in (dict(mode="other"), dict(units=("Pa", "1")), dict(withdrawn={"meter"})):
            with self.assertRaises(Unresolved):
                self.chart.inspect([[0., 0.]], **{**self.ctx, **kwargs})

    def test_transformed_arguments(self):
        one = Restriction(self.chart, self.data.units, lambda u: u)
        other = replace(one, transform=lambda u: u-.8)
        x = np.array([[.8, .8], [.8, -.1]])
        self.assertEqual(intersection(x, (one, other), mode="lab").tolist(), [False, True])
        with self.assertRaises(ValueError):
            intersection(x, (), mode="lab")

    def test_duplicates_do_not_manufacture_support(self):
        rows = np.repeat(self.data.inputs[:5], 30, axis=0)
        b = Sample.read(Source("few"), rows, rows[:, 0])
        with self.assertRaises(ValueError):
            ValidityChart.fit("L", (b,), lambda x: x[:, 0], .01)

    def test_counterexample_survives_repetition(self):
        x = np.array(self.data.inputs[:20])
        x = np.vstack((x, x[-1]))
        y = x[:, 0].copy()
        y[-1] += .2
        b = Sample.read(Source("meter"), x, y)
        chart = ValidityChart.fit("L", (b,), lambda u: u[:, 0], .01)
        self.assertEqual(len(chart.counterexamples), 1)
        self.assertFalse(chart.inspect(x[-1:], **self.ctx).accepted[0])

    def test_frozen_sample(self):
        x = np.array(self.data.inputs)
        b = Sample.read(Source("other"), x, x[:, 0])
        x[:] = 0
        self.assertNotEqual(b.inputs[0][0], 0)
        with self.assertRaises(ValueError):
            self.data.independent(b)
        with self.assertRaises(ValueError):
            replace(b, inputs=list(b.inputs))
        with self.assertRaises(ValueError):
            Sample.read(Source("other"), [[np.nan, 2]], [1])


class Refutation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = World(12000, "weak")
        cls.world = w
        cls.asked = []

        def read(i):
            cls.asked.append(i)
            return w.truth(w.menu[[i]])[0]+w.noise[i]

        cls.p = explore_validity(w.opening, w.menu, Source("probes"), read)
        cls.core = w.witness(1, False)
        cls.ring = w.witness(2, True)
        cls.d = cls.p.verify(cls.core, cls.ring)
        cls.ctx = dict(units=w.opening.units, mode="lab")

    def test_single_candidate_trigger(self):
        self.assertEqual(tuple(self.asked), self.p.indices)
        self.assertEqual(len(set(self.asked)), 12)
        self.assertTrue(self.p.surprises)
        self.assertFalse(self.p.original.power)
        self.assertEqual(self.p.candidate.power, (8, 0))

    def test_audit_cannot_retrain(self):
        self.assertEqual([r.model for r in self.d.regions], [self.p.original, self.p.candidate])
        broken = replace(self.ring[1], outputs=tuple(x+10. for x in self.ring[1].outputs))
        rev = self.p.verify(self.core, (self.ring[0], broken))
        self.assertEqual([r.name for r in rev.regions], ["center"])
        self.assertEqual(rev.plan.candidate, self.d.plan.candidate)

    def test_source_withdrawal_is_local(self):
        point = self.world.menu[self.p.surprises[0][0]]
        self.assertEqual(self.d.explain(point, **self.ctx)["status"], "conditional")
        y, names = self.d.read([point, [.2, .4]], withdrawn=("probes",), **self.ctx)
        self.assertEqual(names, ("unsupported", "center"))
        self.assertTrue(np.isnan(y[0]))
        self.assertTrue(np.isfinite(y[1]))
        self.assertEqual(self.d.explain(point, withdrawn=("opening",), **self.ctx)["status"],
                         "unsupported")

    def test_identity_lineage_and_instance_guards(self):
        a, b = self.core
        for other in (a, replace(a, source=Source("copy")),
                      replace(b, source=Source("other", ("opening",))),
                      replace(b, mode="other"), replace(b, units=("L", "1"))):
            with self.assertRaises(ValueError):
                self.p.verify((a, other))
        with self.assertRaises(ValueError):
            self.p.verify((a,))
        with self.assertRaises(ValueError):
            self.p.verify(self.core, self.core)
        with self.assertRaises(ValueError):
            replace(self.d.regions[0], model=self.p.candidate)

    def test_unavailable_never_calls_reader(self):
        w = self.world
        for kwargs, expected in (({"budget": 0.}, "cost"),
                                 ({"available": np.zeros(len(w.menu), bool)}, "unavailable"),
                                 ({"floor": 1e9}, "low_gain")):
            plan = explore_validity(w.opening, w.menu, Source("extra"), lambda i: self.fail(), **kwargs)
            self.assertEqual(plan.stopped, expected)
            self.assertIsNone(plan.extra)
            self.assertEqual(plan.candidate, plan.original)

    def test_cost_and_masks(self):
        w = self.world
        mask = np.arange(len(w.menu)) < 3
        price = np.ones(len(w.menu))
        price[:3] = [8., 7., 2.]
        plan = explore_validity(w.opening, w.menu, Source("extra"), lambda i: .2,
                                available=mask, cost=price, budget=3.)
        self.assertEqual(plan.indices, (2,))
        self.assertEqual(plan.cost, 2.)

    def test_malformed_menu_and_answers(self):
        w = self.world
        for x in (w.menu[:2].repeat(2, axis=0), w.opening.inputs):
            with self.assertRaises(ValueError):
                explore_validity(w.opening, x, Source("other"), lambda i: 0.)
        with self.assertRaises(ValueError):
            explore_validity(w.opening, w.menu, Source("other"), lambda i: np.nan)
        with self.assertRaises(ValueError):
            explore_validity(w.opening, w.menu, Source("opening"), lambda i: 0.)

    def test_only_locally_supported_tiles(self):
        w = World(12000, "weak")
        ring = panel(w, "A"), panel(w, "B")
        ix = tiles(w.opening, ring[1].inputs)
        b = replace(ring[1], outputs=tuple((np.array(ring[1].outputs)+(ix == 0)).tolist()))
        d = self.p.verify(self.core, (ring[0], b), partition=True)
        self.assertEqual(len(d.regions[1].approved), 11)
        self.assertNotIn(0, d.regions[1].approved)
        self.assertTrue(np.isnan(d.read([[-1.5, -1.5]], **self.ctx)[0][0]))
        self.assertNotEqual(d.key, self.d.key)

    def test_json_evidence(self):
        record = json.loads(json.dumps(demo(), allow_nan=False))
        self.assertIsNone(record["after_withdrawal"]["value"])
        self.assertEqual(record["center"]["status"], "conditional")
        self.assertEqual(record["reading"]["region"], "extension")


class LanguageAndObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.second, cls.third = teach()

    def test_third_generation_and_withdrawal(self):
        self.assertGreater(len(self.third.live), len(self.second.live))
        for arity in (2, 3):
            result = trial(self.third, 12200, arity)
            self.assertTrue(result["blocked"] and result["correct"])
            self.assertGreater(result["rejected"], 0)

    def test_polynomial_certificates(self):
        x, y = ("x",), ("y",)
        self.assertEqual(polynomial(("*", x, ("+", x, y))),
                         polynomial(("+", ("sq", x), ("*", x, y))))
        self.assertNotEqual(polynomial(("cube", x)), polynomial(x))
        self.assertNotEqual(polynomial(("abs", x)), polynomial(x))

    def test_units_and_ambiguity(self):
        with self.assertRaises(ValueError):
            dimension(("+", ("0",), ("1",)), ("m", "K"))
        rng = np.random.default_rng(42)

        def sample(key):
            x = rng.uniform(-1, 1, (32, 2))
            return Sample.read(Source(key), np.column_stack((x, x[:, 0])), x[:, 0]**2+x[:, 1],
                               ("1",)*3)
        with self.assertRaisesRegex(Unresolved, "ambiguous"):
            bind_roles(self.third, sample("t"), (sample("a"), sample("b")), "1")

    def test_observational_twins(self):
        views = []
        for kind in ("object", "shared_fault"):
            r = interrogate_stream(PATHS, Continuous(12300, kind).read, seed=12300)
            views.append(from_stream(r, CAUSES, SIGNATURES, PATHS))
        self.assertEqual(views[0], views[1])
        self.assertEqual(views[0].status, "indistinguishable")
        self.assertEqual(views[0].without("main").alternatives, CAUSES)

    def test_observer_cost_and_retraction(self):
        state = Observer(("a", "b"), .1)
        weak = ObserverPath(Source("same"), (0., .2))
        good = ObserverPath(Source("good"), (0., .8), 3.)
        self.assertIsNone(state.choose([weak, good], 2.))
        self.assertEqual(state.choose([weak, good], 3.), good)
        after = state.record(good, .01)
        self.assertEqual(after.alternatives, ("a",))
        self.assertEqual(after.without("good").alternatives, state.causes)
        self.assertEqual(state.record(good, .4).status, "unexplained")
        with self.assertRaises(ValueError):
            after.record(good, .8)
        with self.assertRaises(ValueError):
            after.record(ObserverPath(Source("linked", ("good",)), (0., 1.)), 0.)

    def test_inherited_domain_uses_swapped_arguments(self):
        from experiments.u11.grammar import mechanism
        rng = np.random.default_rng(12801)

        def task(key):
            x = rng.uniform(-1., 1., (48, 2))
            return Sample.read(Source(key), x, mechanism(*x.T, 2, 0))

        fit = bind_roles(self.third, task("o"), (task("a"), task("b")), "1")
        ctx = dict(units=("1", "1"), mode="lab")
        probes = [[.2, .2], [.2, -.4], [-.4, .2]]
        with self.assertRaises(Unresolved):
            fit.checked(self.third, probes, {}, **ctx)
        charts = {}
        for i, d in enumerate(self.third.definitions):
            a = np.linspace(.05 if i == 0 else -.8, .8, 15)
            b = np.linspace(-.8, .8, 15)
            x = np.column_stack((np.repeat(a, len(b)), np.tile(b, len(a))))
            data = Sample.read(Source("anchor"+str(i)), x, x[:, 0])
            charts[d.name] = ValidityChart.fit(d.name, (data,), lambda u: u[:, 0], .01)
        prediction = fit.checked(self.third, probes, charts, **ctx)
        self.assertEqual(np.isfinite(prediction).tolist(), [True, False, False])


class ExperimentPrice(unittest.TestCase):
    def test_gain_matches_explicit_rank_one_update(self):
        from hkb.refutation import integrated_gain
        rng = np.random.default_rng(12880)
        shared = rng.normal(size=(11, 2))
        rivals = rng.normal(size=(11, 7))
        direct = []
        for u in rivals.T:
            kernel = shared@shared.T+np.outer(u, u)
            direct.append(.1**2*(kernel**2).mean(axis=1)/(1+np.diag(kernel)))
        np.testing.assert_allclose(integrated_gain(shared, rivals, .1), np.mean(direct, axis=0))

    def test_expensive_query_is_never_read(self):
        w = World(12500, "weak")
        chosen = []
        prices = np.full(len(w.menu), 1.5)
        prices[0] = 15.

        def read(i):
            chosen.append(i)
            return w.truth(w.menu[[i]])[0]

        plan = explore_validity(w.opening, w.menu, Source("test"), read,
                                cost=prices, budget=3., policy="variance")
        self.assertEqual(len(chosen), 2)
        self.assertEqual(plan.cost, 3.)
        self.assertNotIn(0, chosen)

    def test_stability_is_checked_before_stopping(self):
        w = World(12700, "linear")

        def read(i):
            return w.truth(w.menu[[i]])[0]+w.noise[i]

        kw = dict(policy="variance", floor=1e8)
        phase = (w.opening, w.menu, Source("probes"), read)
        raw = explore_validity(*phase, **kw)
        stable = explore_validity(*phase, **kw, stable=True)
        self.assertEqual(len(raw.indices), 0)
        self.assertGreaterEqual(len(stable.indices), 4)
        self.assertEqual(stable.stopped, "stable")
        self.assertGreater(stable.tested, raw.tested)

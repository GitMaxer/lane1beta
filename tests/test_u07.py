from dataclasses import replace
from math import sqrt
import unittest
import numpy as np
from experiments.u06.gas import example, LAW as GUARDED
from experiments.u07.formulas import LAW, simulate, support
from experiments.u07.samples import cases
from experiments.u07.shared import LAWS, simulate as joint_stream
from experiments.u07.stress import simulate as stress
from hkb import (Expansion, Product, MeasurementMap, LawIndex, LawRecord,
                 Panel, Correlations, Joint, infer_coordinate, discover_formula as search)
from hkb.discovery import directions
from hkb.panels import Audit, Origin


class Expressions(unittest.TestCase):
    def test_dimensional_search(self):
        basis = list(directions([("D", "m"), ("H", "m"), ("P", "Pa")]))
        self.assertEqual(len(basis), 2)
        self.assertIn((("D", "m", -1), ("H", "m", 1)), basis)
        with self.assertRaises(ValueError):
            Expansion(GUARDED.operator, 1., (Product(.1, "1", (("d", "m", 1),)),))

    def test_chain_rule_repeated_input(self):
        op = Expansion(Product(2., "1", (("D", "m", 3),)), 1.,
                       (Product(.5, "1", (("H", "m", 1), ("D", "m", -1))),))
        self.assertEqual(op.inputs, ("D", "H"))
        self.assertEqual(op.evaluate((2., 3.)), (28., (36., 4.)))
        self.assertEqual(op.dimension, (0, 3, 0, 0, 0))
        with self.assertRaises(ValueError):
            op.evaluate((0., 3.))

    def test_covariance_and_inverse_lookup(self):
        layer, scope, subject, corr = example()
        term = Product(1., "1", (("Z", "1", 1),))
        model = replace(GUARDED, operator=Expansion(GUARDED.operator, 0., (term,)),
                        parent=GUARDED.key, version="child")
        pair = MeasurementMap(layer.world, layer.readings.values(), (GUARDED, model))
        matrix = np.eye(5)
        matrix[1, 4] = matrix[4, 1] = -.7
        corr = Correlations(corr.facts, tuple(map(tuple, matrix.tolist())))
        result, = pair.related(subject+".Z", corr)
        self.assertEqual(result.status, "compatible")
        t, z = result.sensitivities[1]*.3, result.sensitivities[3]*.0001
        self.assertAlmostEqual(result.uncertainty, sqrt(t*t + z*z - 1.4*t*z + result.readings[-1].u**2))
        idx = LawIndex(map(LawRecord.numerical, (GUARDED, model)))
        self.assertEqual(idx.using("Z")[0].key, model.key)
        self.assertEqual(len(idx.using("T")), 2)
        self.assertEqual(result.law.conditions, GUARDED.conditions)
        self.assertEqual(layer.version, pair.version)

    def test_original_threshold_gate(self):
        self.assertTrue(Audit(8, 0, .8, 1., .75).passed)
        for args in [(7, 0, .85, 1., .3), (8, 5, .82, 1., .4),
                     (10, 0, .79, 1., .2), (10, 0, .9, 1., .751)]:
            self.assertFalse(Audit(*args).passed)


class Discovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth, cls.data = simulate("alias", 7100)
        cls.opening = cases((LAW,), "train", cls.data["train"])
        cls.train, cls.journal = Panel.capture(LAW, cls.opening)
        cls.pool = Panel(LAW, cases((LAW,), "pool", cls.data["pool"], hide="P"))
        cls.a, cls.b = (Panel(LAW, cases((LAW,), p, cls.data[p])) for p in ("a", "b"))
        cls.s = search(cls.train)
        cls.choice = cls.s.choose(cls.pool, cls.reveal, policy="active")

    @classmethod
    def reveal(cls, i):
        return cases((LAW,), "pool", cls.data["pool"], indices=(i,))[0]

    def test_capture_collision_controls_and_no_output(self):
        self.assertEqual(len(self.journal.for_law(LAW)), sum(self.train.collisions))
        self.assertNotIn(("P", "Pa"), self.train.columns)
        self.assertTrue(all(p.assessment.observed is None for p in self.pool.points))
        self.assertTrue(all(not k.endswith(".P") for k in self.pool.origin.facts))
        self.assertEqual(self.s.choose().status, "ambiguous")
        self.assertEqual(len(self.s.alternatives), 2)

    def test_frozen_operator_and_blind_prediction(self):
        self.assertEqual(len(self.choice.answers), 1)
        self.assertIn(self.choice.proposal.operator, [f.operator for f in self.s.alternatives])
        decision = self.choice.audit(self.a, self.b)
        self.assertEqual(support(decision.revision.operator), self.truth)
        self.assertEqual(decision.revision.parent, LAW.key)
        self.assertEqual(decision.revision.operator, self.choice.proposal.operator)
        self.assertTrue(self.b.origin.groups.issubset(decision.revision.sources))
        batch = cases((LAW,), "test", self.data["test"], hide="P")
        predicted = decision.predict(Panel(LAW, batch))
        layer, scope, subject, c = batch[0]
        accepted = MeasurementMap(layer.world, layer.readings.values(), (decision.revision,))
        answer = accepted.evaluate(decision.revision, scope, subject, c)
        self.assertEqual(answer.status, "inferred")
        self.assertEqual(answer.expected, predicted[0])
        self.assertFalse(layer.world.lookup(scope, subject, LAW.head))
        with self.assertRaises(ValueError):
            decision.predict(self.pool)

    def test_repeated_and_crossed_evidence(self):
        for a, b in ((self.a, self.a), (self.train, self.b), (self.a, self.pool)):
            with self.assertRaises(ValueError):
                self.choice.audit(a, b)
        reused = Panel(LAW, cases((LAW,), "b2", self.data["b"], lineage={"T": ("a/P",)}))
        with self.assertRaises(ValueError):
            self.choice.audit(self.a, reused)
        for field in ("subjects", "groups", "facts"):
            empty = Origin(frozenset(), frozenset(), frozenset())
            with self.assertRaises(ValueError):
                self.train.origin.separate(replace(empty, **{field: getattr(self.train.origin, field)}))

    def test_question_must_be_blind_and_bound(self):
        with self.assertRaises(ValueError):
            self.s.choose(self.a, self.reveal, policy="active")
        with self.assertRaises(ValueError):
            self.s.choose(self.pool, lambda i: self.reveal((i+1)%24), policy="active")
        with self.assertRaises(ValueError):
            self.s.choose(self.pool, self.reveal, policy="active", budget=4)
        with self.assertRaises(ValueError):
            self.s.plan(self.a, 12)
        plan = self.s.plan(self.pool, 3)
        self.assertEqual(len(set(plan)), 3)
        left, right = [f.support[0][0][0] for f in self.s.alternatives]
        for i in plan:
            self.assertNotEqual(self.pool.columns[left, "1"][i], self.pool.columns[right, "1"][i])

    def test_cannot_replay_changed_training_or_answers(self):
        layer, scope, subject, corr = self.opening[0]
        data = tuple(layer.readings.values())
        changed = MeasurementMap(layer.world, (replace(data[0], release="2"), *data[1:]), (LAW,))
        fake = Panel(LAW, [(changed, s, q, c) for _, s, q, c in self.opening])
        with self.assertRaises(ValueError):
            self.choice.challenge(fake, self.pool, 3)
        with self.assertRaises(ValueError):
            Panel(LAW, (self.opening[0], self.opening[0]))
        with self.assertRaises(ValueError):
            search(self.pool)
        with self.assertRaises(ValueError):
            Panel(LAW, [(layer, scope, subject, None)])

    def test_no_answer_can_separate_twins(self):
        _, data = simulate("twins", 7100)
        opening = Panel(LAW, cases((LAW,), "t", data["train"]))
        pool = Panel(LAW, cases((LAW,), "p", data["pool"], hide="P"))
        frozen = search(opening).choose(pool, lambda i: self.fail(), policy="active")
        self.assertEqual(frozen.status, "ambiguous")
        self.assertIsNone(frozen.proposal)

    def test_full_compound_and_shift(self):
        for kind in ("compound", "shift"):
            truth, batch = simulate(kind, 7100)
            train, a, b = [Panel(LAW, cases((LAW,), p, batch[p])) for p in ("train", "a", "b")]
            d = search(train).choose().audit(a, b)
            if kind == "compound":
                self.assertEqual(support(d.revision.operator), truth)
                self.assertGreater(len(train.points), sum(train.collisions))
            else:
                self.assertTrue(d.checks[0].passed)
                self.assertFalse(d.checks[1].passed)
                self.assertIsNone(d.revision)

    def test_nested_order_is_learned(self):
        axis, data = stress("quartic", 7400, wide=True)
        f = data["train"]
        base = LAW.operator.coefficient*f["n"][1]*f["T"][1]/f["V"][1]
        x = f[axis][1]
        f["P"][1][:] = base*(1+.23*x+.65*(x-1)**4)
        law = search(Panel(LAW, cases((LAW,), "q", data["train"])), mode="hierarchy").choose()
        self.assertEqual(support(law.proposal.operator), tuple(((axis, i),) for i in range(1, 5)))


class Hidden(unittest.TestCase):
    def test_shared_factor_and_controls(self):
        for kind, status in (("common", "conditional"), ("independent", "insufficient"),
                             ("instrument", "dependent"), ("shift", "rejected")):
            train, a, b, test = [joint for joint, _ in joint_stream(kind, 7200)]
            model = infer_coordinate(train)
            decision = model.audit(a, b)
            self.assertEqual(decision.status, status)
            self.assertTrue(test.target.blind)
            self.assertEqual(len(model.direction), 3)
            self.assertEqual(np.array_equal(decision.predict(test), test.target.base),
                             status != "conditional")
            with self.assertRaises(ValueError):
                decision.predict(a)
            with self.assertRaises(ValueError):
                model.audit(a, a)

    def test_reject_circular_inputs(self):
        with self.assertRaises(ValueError):
            Joint((LAWS[0], LAWS[0], LAWS[1]), ())
        with self.assertRaises(ValueError):
            Joint((LAWS[0], replace(LAWS[1], operator=Product(1., "1", (("s0", "1", 1),))),
                   LAWS[2]), ())

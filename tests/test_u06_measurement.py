from dataclasses import replace
import math
import unittest
import numpy as np
from experiments.u06.gas import R, V, LAW, PROBES, example, assess
from hkb import (MeasurementMap, Collision, Correlations, Measurement, Law, LawRecord,
                 LawIndex, CollisionJournal, Investigation, Evidence, DiagnosticProbe)


def diagnosis(case, i):
    process = Investigation(assess(case), PROBES)
    for probe in PROBES:
        process.observe(Evidence(process.key, probe.name, probe.yes[i] > .5, (probe.name,), "1"))
    return process


class Quantities(unittest.TestCase):
    def setUp(self):
        self.case = example()
        self.layer, self.scope, self.subject, self.corr = self.case
        self.numbers = tuple(self.layer.readings.values())

    def change(self, idx, **changes):
        rows = list(self.numbers)
        rows[idx] = replace(rows[idx], **changes)
        return MeasurementMap(self.layer.world, rows, (LAW,))

    def test_dimensional_homogeneity(self):
        for bad in (dict(unit="K"), dict(head="V"), dict(tolerance=-1), dict(coverage=0),
                    dict(operator=replace(LAW.operator, terms=LAW.operator.terms[:-1])),
                    dict(domain=(("T", 10., 9.),)), dict(sources=())):
            with self.assertRaises(ValueError):
                replace(LAW, **bad)
        with self.assertRaises(ValueError):
            replace(LAW.operator, coefficient=math.inf)
        with self.assertRaises(ValueError):
            Measurement("v", 1., "L", -.1, "1")

    def test_gradient_and_pressure(self):
        y, jac = LAW.operator.evaluate([1., 300., V])
        self.assertAlmostEqual(y, R*300/V)
        for i in range(3):
            xs = [1., 300., V]
            h = xs[i]*1e-5
            xs[i] += h
            upper = LAW.operator.evaluate(xs)[0]
            xs[i] -= 2*h
            lower = LAW.operator.evaluate(xs)[0]
            self.assertAlmostEqual((upper-lower)/(2*h)/jac[i], 1., places=7)
        with self.assertRaises(ValueError):
            LAW.operator.evaluate((1., 300., 0.))

    def test_mixed_units_preserve_originals(self):
        rows = list(self.numbers)
        rows[0] = replace(rows[0], unit="mmol", value=1000.)
        rows[1] = replace(rows[1], unit="degC", value=26.85)
        rows[2] = replace(rows[2], unit="L", value=24.)
        rows[3] = replace(rows[3], unit="kPa", value=rows[3].value/1000, u=rows[3].u/1000)
        layer = MeasurementMap(self.layer.world, rows, (LAW,))
        result = layer.evaluate(LAW, self.scope, self.subject, self.corr)
        original = assess(self.case)
        for key in ("expected", "observed", "threshold", "residual"):
            self.assertAlmostEqual(getattr(result, key), getattr(original, key))
        self.assertEqual(result.readings[1].unit, "degC")
        self.assertEqual(result.readings[1].value, 26.85)
        self.assertEqual(len(result.hypotheses), 5)

    def test_correlated_inputs_and_output(self):
        layer = self.change(3, value=R*300/V+200.)
        results = []
        for rho in (-1., 0., 1.):
            matrix = np.eye(5)
            matrix[1, 3] = matrix[3, 1] = rho
            corr = Correlations(self.corr.facts, tuple(map(tuple, matrix.tolist())))
            chk = layer.evaluate(LAW, self.scope, self.subject, corr)
            self.assertAlmostEqual(chk.uncertainty, (R*.3/V)*math.sqrt(2-2*rho), places=5)
            results.append(chk.status)
        self.assertEqual(results, ["compatible", "compatible", "collision"])
        corr = Correlations(("x", "y"), ((1.,.5),(.5,1.)))
        self.assertAlmostEqual(corr.propagate(("y", "x"), (2.,3.), (1.,-1.)), math.sqrt(7))

    def test_non_psd_and_unbound_uncertainty(self):
        for invalid in (((1., .3), (.1, 1.)), ((1., 2.), (2., 1.)),
                        ((1., -.9, -.9), (-.9, 1., -.9), (-.9, -.9, 1.)),
                        ((1., math.nan), (math.nan, 1.))):
            with self.assertRaises(ValueError):
                Correlations(tuple("xyz"[:len(invalid)]), invalid)
        for c in (None, Correlations.independent(("foreign",))):
            self.assertEqual(self.layer.evaluate(LAW, self.scope, self.subject, c).status,
                             "unknown_dependence")

    def test_budget_boundary(self):
        a = assess(self.case)
        revised = replace(LAW, tolerance=abs(a.residual)-a.threshold)
        layer = MeasurementMap(self.layer.world, self.numbers, (revised,))
        self.assertEqual(layer.evaluate(revised, self.scope, self.subject, self.corr).status,
                         "compatible")

    def test_missing_and_invalid_records(self):
        for idx, change, reason in ((1, dict(unit="Pa"), "unit_error"),
                                    (1, dict(value=800.), "outside"),
                                    (2, dict(value=0.), "outside")):
            layer = self.change(idx, **change)
            self.assertEqual(layer.evaluate(LAW, self.scope, self.subject, self.corr).status, reason)
        for role, status in (("T", "missing_input"), ("P", "inferred"), ("phase", "unknown_condition")):
            world = self.layer.world.revise(retract=["start."+role])
            layer = MeasurementMap(world, [m for m in self.numbers if m.fact in world.records], (LAW,))
            result = layer.evaluate(LAW, self.scope, self.subject, self.corr)
            self.assertEqual(result.status, status)
            if role == "P":
                self.assertAlmostEqual(result.expected, R*300/V)
                self.assertEqual(world.lookup(self.scope, self.subject, "P"), ())
        with self.assertRaises(ValueError):
            MeasurementMap(self.layer.world, self.numbers*2, (LAW,))

    def test_bidirectional_and_versioned_archive(self):
        world = self.layer.world
        before = world.dump()
        c = assess(self.case)
        self.assertIsInstance(c, Collision)
        for k in ("T", "V", "n", "P", "phase"):
            self.assertEqual(self.layer.related("start."+k, self.corr), (c,))
        journal = CollisionJournal()
        self.assertEqual(journal.record(self.layer, c), journal.record(self.layer, c))
        self.assertEqual(journal.for_law(LAW), (c,))
        self.assertEqual(journal.for_fact(self.layer.version, "start.P"), (c,))
        changed = self.change(3, value=c.expected)
        self.assertEqual(journal.for_fact(changed.version, "start.P"), ())
        for layer, check in ((changed, c), (self.layer, replace(c, observed=0.))):
            with self.assertRaises(ValueError):
                journal.record(layer, check)
        self.assertEqual(before, world.dump())

    def test_common_law_index(self):
        a = LawRecord.numerical(LAW)
        b = LawRecord.path(Law("p", ("sensor", "P"), "reported"))
        index = LawIndex([a,b])
        self.assertEqual(index.using("P"), (a,b))
        self.assertEqual(index.using("phase"), (a,))
        self.assertEqual(index.using("unknown"), ())


class Hypotheses(unittest.TestCase):
    def setUp(self):
        self.case = example()
        self.c = assess(self.case)
        self.process = Investigation(self.c, PROBES)

    def answer(self, i, answer, *sources):
        self.process.observe(Evidence(self.c.key, PROBES[i].name, answer, sources, "release"))

    def test_choice_is_information_per_cost(self):
        first = self.process.choose()
        self.assertEqual(first.name, "repeat")
        self.assertIsNone(self.process.hypothesis)
        expensive = replace(first, cost=100.)
        self.assertNotEqual(Investigation(self.c, (expensive, PROBES[0])).choose(), expensive)
        constant = DiagnosticProbe("neutral", "?", (.7,)*5)
        self.assertIsNone(Investigation(self.c, (constant,)).choose())
        with self.assertRaises(ValueError):
            Investigation(assess(example(factor=1.)), PROBES)

    def test_late_shared_provenance(self):
        process = diagnosis(self.case, 3)
        self.assertEqual(process.hypothesis, "latent_variable")
        process.observe(Evidence(self.c.key, "meter", True, ("record", "repeat"), "2"))
        self.assertTrue(process.dependent_evidence)
        self.assertIsNone(process.hypothesis)
        self.assertIsNone(process.choose())

    def test_abstention_dependence_and_conflict(self):
        initial = self.process.posterior
        self.answer(0, None, "unable")
        self.answer(1, True, "start", "proxy")
        self.answer(2, True, "proxy")
        self.assertEqual(self.process.posterior, initial)
        self.answer(3, True, "one")
        self.answer(3, False, "two")
        self.assertTrue(self.process.conflict)
        self.assertIsNone(self.process.hypothesis)
        self.assertIsNone(self.process.choose())
        with self.assertRaises(ValueError):
            self.process.observe(Evidence("stale", "meter", False, ("lab",), "2"))
        with self.assertRaises(ValueError):
            self.process.propose(factor="Z")

    def test_replicated_factor_is_not_a_fact(self):
        p = diagnosis(self.case, 3)
        before = self.case[0].world.dump()
        a = example("a", factor=1.08)
        b = example("b", factor=.95)
        self.assertEqual(p.validate(self.case, [a], factor="Z").state, "insufficient")
        check = p.validate(self.case, [a,b], factor="Z")
        self.assertEqual(check.state, "conditional")
        self.assertEqual(check.revision.parent, LAW.key)
        self.assertIn("Z", check.revision.operator.inputs)
        self.assertEqual(self.case[0].world.dump(), before)
        self.assertEqual(assess(self.case).status, "collision")
        self.assertEqual(p.validate(self.case, [a, example("bad", extra=False)],
                                    factor="Z").state, "unresolved")
        for bad in (example("a"), example("b", source="a"), example("b", source="start"),
                    example("b", source="meter")):
            with self.assertRaises(ValueError):
                p.validate(self.case, [a,bad], factor="Z")

    def test_scope_must_retain_a_supported_case(self):
        p = diagnosis(self.case, 2)
        bad = example("b", temperature=320., factor=1.06)
        good = example("c", temperature=250., factor=1.)
        bounds = ("T", 150., 280.)
        self.assertEqual(p.validate(self.case, [bad], bounds=bounds).state, "insufficient")
        result = p.validate(self.case, [bad, good], bounds=bounds)
        self.assertEqual(result.state, "conditional")
        self.assertEqual(result.revision.domain, (bounds,))
        self.assertEqual(p.validate(self.case, [bad, good], bounds=("T", 150., 500.)).state,
                         "unresolved")
        with self.assertRaises(ValueError):
            p.propose(bounds=("T", 50., 280.))

    def test_nonstructural_diagnosis_keeps_observation(self):
        for cause in (0, 1, 4):
            p = diagnosis(self.case, cause)
            self.assertEqual(p.hypothesis, self.c.hypotheses[cause])
            with self.assertRaises(ValueError):
                p.propose(factor="Z")

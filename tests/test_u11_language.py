from dataclasses import replace
import unittest
import numpy as np
from experiments.u11.grammar import boot, task
from experiments.u11.transfer import dynamic
from hkb import Language, Source
from hkb.language import X, Y, _associations, _values, calls
from hkb.temporal import rms
from hkb.witness import Unresolved


class GrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.base, cls.first, cls.second, cls.whole), cls.records = boot()
        cls.args, cls.hidden = task(11200, 2, 0)
        cls.law = cls.second.study(*cls.args)

    def test_training(self):
        self.assertEqual(len(self.records), 12)
        self.assertTrue(all(s["status"] == "conditional" for s in self.records))
        self.assertTrue(all(s["hidden"] < .003 for s in self.records))
        self.assertEqual([len(l.live) for l in (self.first, self.second, self.whole)], [2, 3, 12])
        self.assertTrue(all(d.saving > 0 and len(d.proofs) >= 3 for d in self.second.definitions))

    def test_two_generations(self):
        for l in (self.base, self.first, self.whole):
            d = l.study(*self.args)
            self.assertEqual((d.tested, d.status), (12000, "budget"))
        self.assertEqual(self.law.status, "conditional")
        self.assertLess(self.law.tested, 12000)
        self.assertEqual(calls(self.law.expression), 3)
        tree = self.second.expand(self.law.expression)
        self.assertEqual(calls(tree), 11)
        x, y = self.hidden
        b, g = self.law.coefficients
        a, c = x.T
        expected = (a*a+c)*(abs(c)+a)*(c*c+a)*(abs(a)+c)
        np.testing.assert_allclose(_values(tree, x), expected, atol=1e-12)
        self.assertLess(rms(b+g*expected-y), .003)

    def test_operator_withdrawal(self):
        group = min(self.first.definitions[0].origin.groups)
        reduced = self.second.without(group)
        self.assertEqual(len(reduced.live), 1)
        with self.assertRaises(Unresolved):
            reduced.predict(self.law, self.hidden[0])
        self.assertEqual(len(self.second.live), 3)
        with self.assertRaises(Unresolved):
            self.first.predict(self.law, self.hidden[0])

    def test_law_only_withdrawal(self):
        lang = self.second.without(self.args[0].name)
        with self.assertRaises(Unresolved):
            lang.predict(self.law, self.hidden[0])
        self.assertEqual(len(lang.live), 3)

    def test_other_sources_preserved(self):
        self.assertTrue(np.array_equal(self.second.without("other").predict(self.law, self.hidden[0]),
                                       self.second.predict(self.law, self.hidden[0])))

    def test_omitted_ancestry(self):
        d = self.second.definitions[-1]
        bad = replace(d, origin=self.first.definitions[0].origin)
        with self.assertRaises(ValueError):
            Language(self.first.definitions+(bad,))

    def test_no_forward_reference_or_bad_syntax(self):
        d = self.second.definitions[-1]
        with self.assertRaises(ValueError):
            Language((d,))
        for body in (("bad", X), ("abs", X, Y), (self.first.definitions[0].name, X, X)):
            with self.assertRaises(ValueError):
                Language(self.first.definitions+(replace(d, body=body),))

    def test_only_exact_rotations(self):
        for op in ("+", "*", "-"):
            t = (op, (op, X, Y), ("sq", X))
            variants = list(_associations(t))
            self.assertEqual(len(variants), 0 if op == "-" else 2)
            for s in variants:
                np.testing.assert_allclose(_values(s, self.hidden[0]), _values(t, self.hidden[0]),
                                           rtol=1e-9, atol=1e-12)

    def test_repeated_or_dependent_inputs(self):
        _, (x, y), audits = self.args
        with self.assertRaises(ValueError):
            self.base.study(Source("s"), (x, y), (audits[0], (x[::-1], y[::-1])))
        with self.assertRaises(ValueError):
            self.base.induce((self.law, self.law))
        with self.assertRaises(ValueError):
            self.second.induce((self.law, self.law))
        group = min(self.first.definitions[0].origin.groups)
        with self.assertRaises(ValueError):
            self.second.study(Source("held", (group,)), (x, y), audits)

    def test_refuse_relabelled_support(self):
        (_, (x, y), audits), _ = task(11104, 0, 4)
        with self.assertRaises(ValueError):
            self.second.study(Source("rename"), (x[::-1], y[::-1]), audits)

    def test_ambiguous_extension(self):
        def pair(n):
            x = np.arange(n, n+16)*.01
            return np.column_stack((x, x)), x
        d = self.base.study(Source("g"), pair(0), (pair(20), pair(40)))
        self.assertEqual(d.status, "ambiguous")
        self.assertFalse(self.base.induce([d]).definitions)

    def test_held_out_shift_never_retrains(self):
        a = self.second.study(*task(11201, 2, 1)[0])
        b = self.second.study(*task(11201, 2, 1, shift=True)[0])
        self.assertEqual(a.coefficients, b.coefficients)
        self.assertEqual(a.expression, b.expression)
        self.assertEqual(b.status, "audit_failed")
        with self.assertRaises(Unresolved):
            self.second.predict(b, self.hidden[0])

    def test_small_budget_and_absent_signal(self):
        source, (x, y), audits = self.args
        self.assertEqual(self.base.study(*self.args, budget=2).tested, 2)
        d = self.base.study(source, (x, y*0), audits)
        self.assertEqual((d.status, d.tested), ("no_excitation", 0))
        for budget in (True, 1, -3, 2.2):
            with self.assertRaises(ValueError):
                self.base.study(*self.args, budget=budget)

    def test_bad_values(self):
        s, (x, y), audits = self.args
        for bad in ((x, y*np.nan), (x[:, :1], y), (x, y[:-1])):
            with self.assertRaises(ValueError):
                self.base.study(s, bad, audits)

    def test_temporal_read(self):
        row = dynamic(self.second, 11611)
        self.assertTrue(row["passed"] and row["blocked"])
        self.assertLess(row["rms"], .01*row["parent"])


class DiscriminatingQuestions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.u11.challenge import observation
        cls.lang = Language()
        for cases in (range(8), range(8, 12)):
            studies = [cls.lang.study(*observation(11800, k)[0], budget=200000, reuse=True)
                       for k in cases]
            cls.lang = cls.lang.induce(studies)
        cls.args, cls.hidden, cls.menu = observation(11800, 12)

    def test_select_before_read(self):
        observations = []

        def observe(x):
            observations.append(x.copy())
            return self.menu.read(x)

        d = self.lang.study(*self.args, challenge=replace(self.menu, read=observe))
        self.assertEqual(len(observations), 1)
        self.assertEqual(len(d.question), 12)
        np.testing.assert_equal(self.menu.menu[list(d.question)], observations[0])
        self.assertEqual(d.status, "conditional")
        self.assertLess(rms(self.lang.predict(d, self.hidden[0])-self.hidden[1]), .003)
        old = self.lang.study(*self.args)
        self.assertEqual((old.status, old.tested), ("ambiguous", d.tested))
        self.assertEqual(len(d.direct.facts), len(old.direct.facts)+1)
        self.assertEqual(len(d.errors), 4)

    def test_refute_instead_of_fitting_new_answer(self):
        bad = replace(self.menu, read=lambda _: np.full(12, 100.))
        d = self.lang.study(*self.args, challenge=bad)
        self.assertEqual(d.status, "refuted")
        self.assertFalse(d.expression)

    def test_questions_must_be_fresh(self):
        for bad in (replace(self.menu, menu=self.args[1][0]),
                    replace(self.menu, menu=np.zeros((20, 2))),
                    replace(self.menu, read=lambda _: np.zeros(13)),
                    replace(self.menu, read=lambda _: np.full(12, np.nan))):
            with self.assertRaises(ValueError):
                self.lang.study(*self.args, challenge=bad)

    def test_no_read_on_agreement(self):
        args, _ = task(11200, 0, 0)
        probe = replace(self.menu, read=lambda _: self.fail("unnecessary challenge"))
        self.assertFalse(self.lang.study(*args, challenge=probe).question)


class ValidityRange(unittest.TestCase):
    def test_local_fit_and_extrapolation_are_distinct(self):
        from experiments.u11.extrapolation import trial
        a, b = [trial(11900, span) for span in (1.45, 1.8)]
        self.assertTrue(all(row["status"] == "conditional" and row["original"] < .003
                            for row in (a, b)))
        self.assertGreater(a["ranges"][-1]["rms"], .003)
        self.assertLess(b["ranges"][-1]["rms"], .003)
        self.assertGreater(b["tested"], a["tested"])

"""Mechanisms, identification limits and delayed feedback in U16."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.u16.demo import example
from experiments.u16.expansion import Coupled
from experiments.u16.frontier import Extended, search
from experiments.u16.novelty import Shuffled
from experiments.u16.session import prepare, paired, replicate
from experiments.u16.worlds import World
from hkb import (Source, Sample, TheoryBook, TheoryDesign, assemble_laws,
                 form_theories, group_laws)
from hkb.composition import (grammar, ports, predict_all, index,
                             disjoint_witnesses, _lookahead, _worst)
from hkb.induction import Shift, induce, intersection
from hkb.theory_book import crossing
from hkb.witness import Unresolved


class InductionTests(unittest.TestCase):
    def test_decaying_sequence_without_sine(self):
        t = np.arange(120)
        profile = .3*.96**t+.7*(-.97)**t
        symbol = induce(profile[:64])
        self.assertEqual(len(symbol.step), 2)
        np.testing.assert_allclose(symbol.values(119), profile, atol=1e-10)

    def test_bounded_symbol(self):
        with self.assertRaises(ValueError):
            Shift((1.1,), (1.,))
        with self.assertRaises(ValueError):
            Shift((1.,), (np.nan,))
        with self.assertRaises(Unresolved):
            Shift((1.01,), (1.,)).values(300)
        with self.assertRaises(ValueError):
            Shift((.9,), (1.,)).values(513)

    def test_profile_order(self):
        for seed in range(16000, 16003):
            m = form_theories(*World(seed, noise=.0003).opening())
            self.assertEqual(len(m.symbol.step), 2*(1+seed % 3))

    def test_target_changes_readout_only(self):
        axis, cal = World(16000).opening()
        a = form_theories(axis, cal)
        b = form_theories(axis, replace(cal, outputs=tuple(-v for v in cal.outputs)))
        self.assertEqual(a.axis, b.axis)
        self.assertEqual(a.symbol.key, b.symbol.key)
        self.assertNotEqual(a.key, b.key)
        np.testing.assert_allclose(a.response, np.negative(b.response))

    def test_rank_limits(self):
        for fault, reason in (("none", "no_common_line"), ("two", "ambiguous_dimension")):
            with self.assertRaisesRegex(Unresolved, reason):
                form_theories(*World(16100, fault=fault).opening())
        with self.assertRaises(Unresolved):
            intersection([np.zeros((16, 2))]*3)

    def test_transferable_step_has_a_new_initial_state(self):
        a = form_theories(*World(16202).opening())
        _, profile = intersection(World(16202, route=1).opening()[0].views)
        b = induce(profile, inherited=a.symbol.step)
        self.assertEqual(a.symbol.step, b.step)
        self.assertNotEqual(a.symbol.initial, b.initial)

    def test_unknown_pairing(self):
        w = Shuffled(World(16600, noise=.0003), 16600)
        batch, _ = w.opening()
        self.assertTrue(w.correct())
        self.assertEqual(len(batch.origin.groups), 6)
        self.assertEqual(len(batch.origin.subjects), 64)

    def test_multiple_matchings(self):
        rows = [(n, 0) for n in range(16)]
        identical = {name: Sample.read(Source(name), rows, np.arange(16)) for name in "abcd"}
        with self.assertRaisesRegex(Unresolved, "ambiguous_grouping"):
            group_laws(identical, "goal")
        with self.assertRaises(ValueError):
            group_laws(identical, "b")

    def test_binding_alignment(self):
        w = Shuffled(World(16601), 16601)
        axis, _ = w.opening()
        samples = w._samples(axis.rows, "new")
        first = next(iter(samples))
        samples[first] = replace(samples[first], mode="different")
        with self.assertRaises(ValueError):
            assemble_laws(w.mapping, samples)


class InterrogationTests(unittest.TestCase):
    def test_agree_on_axes(self):
        symbol = form_theories(*World(16000).opening()).symbol
        for rows in ([(i, 0) for i in range(24)], [(0, i) for i in range(24)]):
            choices = predict_all(symbol, grammar(), rows)
            self.assertEqual(choices.shape, (24, 25))
            np.testing.assert_allclose(np.ptp(choices, axis=1), 0., atol=1e-12)

    def test_three_probes_necessary(self):
        witnesses = disjoint_witnesses()
        self.assertEqual(len(witnesses), 1)
        gap, rivals = next(iter(witnesses.items()))
        x, y = np.indices((128, 128))
        base = index(gap[1], x, y)
        np.testing.assert_array_equal(base, abs(x-y))
        masks = np.array([base != index(t[1], x, y) for t in rivals])
        self.assertTrue(masks.any(axis=(1, 2)).all())
        self.assertEqual(masks.sum(axis=0).max(), 1)

    def test_minimax_matches_enumeration(self):
        a = np.array([[0, .1, .2, .5], [1., 1., 1., 1.], [1., 0., 1., 0.]])
        expected = []
        for i, row in enumerate(a):
            worst = 0
            for edge in row:
                keep = (row >= edge) & (row <= edge+.2)
                costs = _worst(np.sort(np.delete(a, i, 0)[:, keep], axis=1), .1)
                worst = max(worst, min(costs))
            expected.append(worst)
        np.testing.assert_array_equal(_lookahead(a, .1), expected)

    def test_invalid_ports(self):
        for rows in ([[0, -1]], [[128, 1]], [[1, .3]], [[1, 1], [1, 1]], [[1, np.inf]]):
            with self.assertRaises(ValueError):
                ports(rows)

    def test_axis_only_leaves_every_hypothesis(self):
        w = World(16100, fault="alias")
        j = prepare(w)
        self.assertEqual(j.contest.candidates, grammar())
        with self.assertRaises(Unresolved):
            j.contest.audit(*w.audits())

    def test_generated_point_resolves_gap(self):
        w = Extended(16300, "difference", .0003)
        two, three = search(w, "plan"), search(w, "generate")
        self.assertGreater(len(two.contest.candidates), 1)
        self.assertEqual(len(three.contest.candidates), 1)
        self.assertTrue(three.contest.audit(*w.audits()).passed)

    def test_question_frozen(self):
        w = World(16000)
        m = form_theories(*w.opening())
        q = m.ask(w.plan.menu)
        batch = w.probe(q.point, 0)
        with self.assertRaises(ValueError):
            m.answer(replace(q, predictions=(0.,)), batch)
        with self.assertRaises(ValueError):
            m.answer(q, w._batch([q.point], "leak", True))
        current = m.answer(q, batch)
        self.assertNotIn(q.point, [current.ask(w.plan.menu).point])
        self.assertEqual(len(current.candidates)+len(current.trials[0].eliminated), len(grammar()))
        with self.assertRaises(ValueError):
            current.answer(q, batch)

    def test_revision_requires_a_new_challenge(self):
        w = Coupled(16400, "11")
        m = form_theories(*w.opening())
        with self.assertRaises(Unresolved):
            m.revise()
        q = m.ask([p for p in w.grid if max(p) <= 20])
        failed = m.answer(q, w.intervene(q.point, 0))
        self.assertFalse(failed.candidates)
        revised = failed.revise()
        self.assertGreater(len(revised.candidates), len(grammar()))
        self.assertEqual(revised.trials, failed.trials)
        with self.assertRaises(Unresolved):
            replace(revised, candidates=revised.candidates[:1]).audit(*w.audits())
        final = search(w, "generate", expansion=True)
        self.assertTrue(final.contest.audit(*w.audits()).passed)
        self.assertEqual(final.contest.candidates[0][0], "interaction")

    def test_original_class_retained(self):
        j = search(Coupled(16400, "plain"), "generate", expansion=True)
        self.assertEqual(j.contest.revised_at, 0)
        self.assertFalse(j.log["revisions"])


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.w = World(16000)
        self.job = paired(self.w, ("full",), 0)["full"]

    def test_incomplete_design(self):
        with self.assertRaises(ValueError):
            TheoryDesign("lab", (("a", "b"), ("c", "a")), "t")
        with self.assertRaises(ValueError):
            replace(self.w.design, target="a.1")

    def test_correlated_ancestry(self):
        a, t = self.w.opening()
        shared = Source("other", a.sources[0].lineage)
        with self.assertRaises(ValueError):
            form_theories(a, replace(t, source=shared))
        with self.assertRaises(ValueError):
            replace(a, sources=(a.sources[0], shared, a.sources[2]))

    def test_axis_only(self):
        a, t = self.w.opening()
        with self.assertRaises(ValueError):
            form_theories(replace(a, rows=a.rows[::-1]), t)
        with self.assertRaises(ValueError):
            form_theories(a, replace(t, units=("m", "m")))
        with self.assertRaises(ValueError):
            form_theories(a, replace(t, inputs=t.inputs[:-1]+t.inputs[:1]))
        with self.assertRaises(ValueError):
            form_theories(self.w._batch(a.rows, "labelled", True), t)

    def test_audit_lineage_and_repeated_rows(self):
        first, second = self.w.audits()
        m = self.job.contest
        with self.assertRaises(ValueError):
            m.audit(first, replace(second, sources=first.sources))
        with self.assertRaises(ValueError):
            m.audit(first, self.w._batch(first.rows, "new", True))
        with self.assertRaises(ValueError):
            m.audit(first, self.w._batch(second.rows[:7], "new", True))
        with self.assertRaises(ValueError):
            m.audit(first, replace(second, design=replace(second.design, target="other")))

    def test_failed_view_even_if_target_matches(self):
        first, second = self.w.audits()
        columns = np.array(second.views)
        columns[1, :, :] *= -1
        altered = self.w.design.read(second.sources+(second.target.source,), second.rows,
                                     columns, second.target.outputs)
        verdict = self.job.contest.audit(first, altered)
        self.assertFalse(verdict.passed)
        self.assertLess(verdict.errors[1][-1], .03)
        book = TheoryBook()
        with self.assertRaises(Unresolved):
            book.active(book.record(verdict))

    def test_common_fault_needs_bypass(self):
        fault = World(16000, fault="shared")
        other = paired(fault, ("full",), 0)["full"]
        self.assertEqual(self.job.contest, other.contest)
        self.assertFalse(other.ruling.passed)
        self.assertIsNone(other.forecast)

    def test_late_switch_is_indistinguishable(self):
        w = World(16000, fault="late")
        other = paired(w, ("full",), 0)["full"]
        self.assertEqual(other.forecast, self.job.forecast)
        self.assertFalse(other.score(w.reveal())["success"])
        with self.assertRaises(Unresolved):
            other.book.active(other.ruling.key)
        self.assertEqual(len(other.book.history[-1]), 1)

    def test_observed_setting_cannot_be_a_forecast(self):
        for rows in (self.w.plan.first, [(0, 0)], [self.job.contest.trials[0].question.point]):
            with self.assertRaises(ValueError):
                self.job.book.seal(self.job.ruling.key, rows)

    def test_unmatched_and_repeated_evaluation(self):
        job = self.job
        sample = self.w.reveal()
        with self.assertRaises(ValueError):
            job.book.score(replace(job.forecast, predicted=sample.outputs), sample)
        with self.assertRaises(ValueError):
            job.book.score(job.forecast, replace(sample, inputs=sample.inputs[::-1]))
        with self.assertRaises(ValueError):
            job.book.score(job.forecast, replace(sample, source=self.w.source("A", 0)))
        self.assertTrue(job.score(sample)["success"])
        with self.assertRaises(ValueError):
            job.score(sample)
        with self.assertRaises(ValueError):
            job.book.seal(job.ruling.key, sample.inputs[::-1])

    def test_withdrawn_test(self):
        self.job.book.withdraw(self.w.source("test", 3).name)
        with self.assertRaises(Unresolved):
            self.job.score(self.w.reveal())

    def child(self):
        w = World(16000, "parallel", route=1)
        child = prepare(w, book=self.job.book, donor=self.job.ruling.key)
        return replicate(child, w.audits(), w.plan.future)

    def test_chain_withdrawal(self):
        child = self.child()
        self.assertIsNotNone(child.forecast)
        removed = child.book.withdraw(self.w.source("B", 2).lineage[0])
        self.assertEqual(set(removed), {child.ruling.key, self.job.ruling.key})
        with self.assertRaises(Unresolved):
            child.book.active(child.ruling.key)
        self.assertEqual(len(child.book.history[0]), 2)

    def test_parent_fails_after_transfer(self):
        child = self.child()
        self.job.score(World(16000, fault="late").reveal())
        with self.assertRaisesRegex(Unresolved, "failed_ancestor"):
            child.book.active(child.ruling.key)

    def test_reject_same_experiment(self):
        with self.assertRaises(ValueError):
            self.job.book.transfer(self.job.ruling.key, *self.w.opening())

    def test_exceedance_was_prospective(self):
        _, verdict, prediction, observed, result = example()
        self.assertEqual(prediction.first_exceedance(), 11)
        self.assertEqual(prediction.rows[11], (75, 84))
        self.assertGreater(abs(observed.outputs[11]), 1.25*verdict.peak)
        self.assertEqual(result.forecast, prediction.key)
        with self.assertRaises(ValueError):
            prediction.first_exceedance(1.)

    def test_strict_crossing(self):
        self.assertIsNone(crossing((0., 0., 0.)))
        self.assertEqual(crossing((1., 2., -1.)), 2)


if __name__ == "__main__":
    unittest.main()

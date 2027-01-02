"""Contract, identifiability and chronological controls for U17."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from experiments.u17.chronology import menus
from experiments.u17.demo import example
from experiments.u17.study import research
from experiments.u17.worlds import Lab
from hkb import (LiveMonitor, LivingBook, Sample, Source, discover_system, setting)
from hkb.decomposition import identify, isolate, propagate, topological
from hkb.experimental import Gap, TargetReadings, locations
from hkb.induction import Shift
from hkb.inheritance import stride
from hkb.temporal import rms
from hkb.witness import Unresolved


class DecompositionTests(unittest.TestCase):
    def test_control_identity(self):
        self.assertEqual(setting(2, 1, ("b", 1), ("a", 0)), setting(2, 1, ("a", 0), ("b", 1)))
        for args in [(-1, 0), (1, 128), (2, 2, ("a", 3)), (0, 0, ("c", 1), ("c", 2))]:
            with self.assertRaises(ValueError):
                setting(*args)

    def test_immutable_panel(self):
        lab = Lab(17000)
        axis, _ = lab.opening()
        with self.assertRaises(ValueError):
            replace(axis, views=list(axis.views))
        with self.assertRaises(ValueError):
            replace(axis, sources=(axis.sources[0], Source("new", axis.sources[0].lineage),
                                   axis.sources[2]))
        with self.assertRaises(ValueError):
            lab.setup.subjects((setting(1, 2, ("unregistered", .1)),))

    def test_discover_rank(self):
        for rank in (1, 2, 3):
            lab = Lab(17000, rank)
            x, _ = lab.opening()
            space = isolate(x.views)
            self.assertEqual(space.rank, rank)
            query = space.request(lab.setup)
            self.assertEqual(len(query.rows), 36)
            graph = identify(space, lab.measure(query))
            self.assertEqual(graph.names, lab.names)
            np.testing.assert_allclose(graph.edges, lab.edges, atol=.001)
            np.testing.assert_allclose(graph.recover(x.views), lab.state(x.rows), atol=.001)

    def test_direct_is_not_total(self):
        job = discover_system(*Lab(17000).opening(), Lab(17000).menu, Lab(17000).measure)
        g = job.graph
        total = np.asarray(g.total)-np.eye(3)
        self.assertEqual(int((abs(total) > .015).sum()), 3)
        self.assertEqual(np.count_nonzero(g.edges), 2)
        np.testing.assert_allclose(np.asarray(g.total), np.linalg.inv(np.eye(3)-g.edges), atol=.001)

    def test_composed_intervention_cuts_incoming_edges(self):
        a = ((0., 2., 0.), (0., 0., 3.), (0., 0., 0.))
        rows = (setting(1, 0), setting(1, 0, ("b", -1.)),
                setting(1, 0, ("b", -1.), ("c", 1.)))
        out = propagate([[1., 1., 1.]]*3, ("a", "b", "c"), a, rows)
        np.testing.assert_array_equal(out, [[1., 3., 10.], [1., -1., -2.], [1., -1., 1.]])

    def test_ambiguous_interventions(self):
        with self.assertRaisesRegex(Gap, "cycle"):
            topological(np.array([[0, 1], [1, 0]]))
        with self.assertRaisesRegex(Gap, "unidentified_control"):
            propagate([[1.]], ("a",), [[0.]], (setting(0, 1, ("b", 0.)),))

    def test_research_questions(self):
        for fault, request in (("empty", "independent_views"), ("duplicate", "independent_actuator"),
                               ("coupled", "isolate_control"), ("axes", "joint_intervention")):
            lab = Lab(17200, fault=fault)
            trial = discover_system(*lab.opening(), lab.menu, lab.measure)
            self.assertIsNone(trial.theory)
            self.assertEqual(trial.request, request)
            if fault == "axes":
                self.assertEqual([len(o) for o in trial.remaining], [25]*3)

    def test_target_cannot_select_structure_or_questions(self):
        lab = Lab(17000)
        axis, labels = lab.opening()
        a = discover_system(axis, labels, lab.menu, lab.measure)
        b = discover_system(axis, replace(labels, outputs=tuple(-v for v in labels.outputs)),
                            lab.menu, lab.measure)
        self.assertEqual(a.questions, b.questions)
        self.assertEqual(a.graph, b.graph)
        self.assertEqual(a.theory.kernels, b.theory.kernels)
        np.testing.assert_allclose(a.theory.response, np.negative(b.theory.response))

    def test_no_target_in_probes(self):
        lab = Lab(17000)
        def leak(q):
            return lab.read(q.rows, "leak", complete=True)
        with self.assertRaises(ValueError):
            discover_system(*lab.opening(), lab.menu, leak)

    def test_reused_probe_or_lineage(self):
        lab = Lab(17000)
        axis, y = lab.opening()
        with self.assertRaises(ValueError):
            discover_system(axis, replace(y, source=axis.sources[0]), lab.menu, lab.measure)
        with self.assertRaises(ValueError):
            discover_system(axis, y, [(0, 0)], lab.measure)
        with self.assertRaises(ValueError):
            discover_system(axis, y, lab.menu, lambda q: lab.read(q.rows[::-1], "reordered"))

    def test_interventional_audit_is_mandatory(self):
        lab = Lab(17000)
        m = discover_system(*lab.opening(), lab.menu, lab.measure).theory
        a, b = lab.audits()
        with self.assertRaises(ValueError):
            m.audit(a, a)
        with self.assertRaises(ValueError):
            m.audit(a, replace(b, sources=a.sources))
        with self.assertRaises(ValueError):
            m.audit(a, lab.read(b.rows[:7], "short", complete=True))

    def test_bad_chain_blocks_release(self):
        lab = Lab(17201, fault="bypass")
        m = discover_system(*lab.opening(), lab.menu, lab.measure).theory
        v = m.audit(*lab.audits())
        self.assertFalse(v.passed)
        with self.assertRaises(Unresolved):
            LivingBook().register(v)


class InheritanceTests(unittest.TestCase):
    def test_stride_matches_subsampling(self):
        original = Shift((-.8, 1.), (.2, .5))
        for d in (1, 2, 3):
            samples = original.values(90)[::d]
            evolved = Shift(stride(original.step, d), tuple(samples[:2].tolist()))
            np.testing.assert_allclose(samples, evolved.values(len(samples)-1), atol=1e-10)
        with self.assertRaises(ValueError):
            stride(original.step, 0)

    def setUp(self):
        self.source = Lab(17600)
        self.book = LivingBook()
        _, self.parent = research(self.source, book=self.book)
        self.key = self.parent.key

    def transfer(self, domain):
        self.lab = Lab(17600, kind="fork", domain=domain, short=True)
        return research(self.lab, book=self.book, parents=(self.key,), policy="evolve",
                        extend=True, select_targets=True, horizon="active")

    def test_unchanged_inputs_rejected(self):
        with self.assertRaises(ValueError):
            self.book.research(*self.source.opening(), self.source.menu, self.source.measure,
                               parents=(self.key,))

    def test_inheritance_without_initial_state(self):
        log, child = self.transfer("double")
        self.assertIn([6, 2], log["operators"])
        self.assertNotEqual(child.model.kernels[-1].shift.initial,
                            self.parent.model.kernels[0].shift.initial)
        self.assertEqual(len(log["selected"][0]), 16)
        self.assertTrue(any(f for x, y, f in log["selected"][0]))

    def test_missing_operator_triggers_request(self):
        log, version = self.transfer("foreign")
        self.assertEqual(log["extensions"], ("missing_operator",))
        self.assertIn("longer_axis", log["questions"])
        self.assertTrue(version.passed)

    def test_distant_disagreement_triggers_request(self):
        log, version = self.transfer("near")
        self.assertEqual(log["extensions"], ("continuation_error",))
        self.assertTrue(all(64 <= i <= 127 for i in log["horizon"]))
        self.assertEqual(len(set(log["horizon"])), 3)
        self.assertTrue(version.passed)

    def test_revoke_rejected_donor_too(self):
        _, child = self.transfer("foreign")
        retired = self.book.withdraw(self.source.source("A", 0).lineage[0])
        self.assertEqual(set(retired), {self.key, child.key})
        with self.assertRaises(Unresolved):
            self.book.active(child.key)

    def test_target_request_order_and_ancestry(self):
        lab = self.source
        axis, _ = lab.opening()
        for source, reverse in ((Source("new"), True), (axis.sources[0], False)):
            def bad(q):
                rows = q.rows[::-1] if reverse else q.rows
                return TargetReadings(lab.setup, rows, source, tuple(lab.goal(rows).tolist()))
            with self.assertRaises(ValueError):
                discover_system(axis, bad, lab.menu, lab.measure)

    def test_never_select_targets_before_rank(self):
        lab = Lab(17202, fault="empty")
        job = discover_system(lab.opening()[0], lambda _: self.fail("target read"),
                              lab.menu, lambda _: self.fail("unexpected intervention"))
        self.assertEqual(job.reason, "no_shared_space")


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.lab = Lab(17300)
        self.book = LivingBook()
        _, self.parent = research(self.lab, book=self.book)
        self.key = self.parent.key
        self.plans = menus(self.lab.seed)
        self.path = locations(self.lab.future)
        self.monitor = LiveMonitor(self.book, self.key, self.path)

    def read(self, b, j, point, *, drift=0., fault=False):
        y = self.lab.goal((setting(*point),))[0]+drift
        if fault and j == 0:
            y += 3.
        return Sample.read(Source(f"independent.{b}.{j}"), [point], [y], mode=self.lab.setup.mode)

    def test_timeline(self):
        first = self.monitor.advance(0, 8, self.plans[0], self.read)
        self.assertEqual(first.rows, self.path[:8])
        with self.assertRaises(ValueError):
            self.monitor.advance(0, 8, self.plans[1], self.read)
        with self.assertRaises(ValueError):
            self.monitor.advance(1, 25, self.plans[1], self.read)
        with self.assertRaises(ValueError):
            self.monitor.advance(1, 8, self.plans[0], self.read)
        self.assertEqual(self.monitor.history, (first,))

    def test_disjoint_from_even_later_outcomes(self):
        with self.assertRaises(ValueError):
            self.monitor.advance(0, 8, self.plans[0]+self.path[-1:],
                                 lambda *args: self.fail("leak"))
        with self.assertRaises(ValueError):
            LiveMonitor(self.book, self.key, [(0, 0)])

    def test_wrong_setting_and_lineage(self):
        with self.assertRaises(ValueError):
            self.monitor.advance(0, 8, self.plans[0], lambda b, j, p: self.read(b, j, (1, 1)))
        with self.assertRaises(ValueError):
            self.monitor.advance(0, 8, self.plans[0],
                                 lambda b, j, p: replace(self.read(b, j, p),
                                                         source=self.lab.source("A", 0)))
        self.assertFalse(self.monitor.history)

    def test_correlated_paths(self):
        with self.assertRaises(ValueError):
            self.monitor.advance(0, 8, self.plans[0], lambda b, j, p: self.read(0, 0, p))

    def test_retired_control_blocks_followup(self):
        first = self.monitor.advance(0, 8, self.plans[0], self.read)
        self.book.withdraw("independent.0.1")
        with self.assertRaises(Unresolved):
            self.monitor.advance(1, 8, self.plans[1], self.read)
        self.assertEqual(self.monitor.history[0], first)

    def test_one_fault_does_not_invert_theory(self):
        check = self.monitor.advance(0, 8, self.plans[0],
                                     lambda *a: self.read(*a, fault=True), adaptive=True)
        self.assertEqual(check.selected, "base")
        self.assertEqual(len(check.readings), 3)

    def test_new_offset_confirmed_then_retained(self):
        stream = LiveMonitor(self.book, self.key, self.path, distinguish=True)
        for i in range(2):
            check = stream.advance(i, 8, self.plans[i], lambda *a: self.read(*a, drift=1.3),
                                   adaptive=True)
            self.assertEqual(check.selected, "offset")
            self.assertAlmostEqual(check.offset, 1.3, delta=.01)
            self.assertEqual(len(check.readings), 3 if i == 0 else 1)
            truth = self.lab.goal(self.lab.future[8*i:8*(i+1)])+1.3
            self.assertLess(rms(check.prediction-truth), .03)

    def test_cannot_correct_on_one_measurement(self):
        stream = LiveMonitor(self.book, self.key, self.path, reserve=0)
        check = stream.advance(0, 8, self.plans[0], lambda *a: self.read(*a, drift=1.3),
                               adaptive=True)
        self.assertEqual(len(check.readings), 1)
        self.assertIsNone(check.selected)
        self.assertEqual(check.prediction, (0.,)*8)

    def test_reserve_and_return(self):
        stream = LiveMonitor(self.book, self.key, self.path, distinguish=True)
        for i, shift in enumerate((0., 1.3, 0., 1.3)):
            stream.advance(i, 8, self.plans[i], lambda *a: self.read(*a, drift=shift), adaptive=True)
        self.assertEqual([d.selected for d in stream.history], ["base", "offset", "base", None])
        self.assertEqual(sum(len(d.readings) for d in stream.history), 8)

    def test_frozen_prediction_never_rewritten(self):
        _, monitor, before, after, y = example()
        self.assertGreater(rms(before-y), .03)
        self.assertLess(rms(np.array(after)-y), .03)
        np.testing.assert_array_equal(before[:16], after[:16])
        self.assertEqual([t.selected for t in monitor.history], ["base", "base", "reverse.2",
                                                                "reverse.2"])

    def test_heldout_path_not_read_in_forecast_generation(self):
        from experiments.u17.prospective import block
        original = Lab.goal
        def guard(world, rows, **kw):
            if set(rows) & set(world.future):
                self.fail("a forecast location was read")
            return original(world, rows, **kw)
        with patch.object(Lab, "goal", guard):
            run = block(17300)
        self.assertEqual(run["cases"]["stable"], run["cases"]["after"])

    def test_independent_third_check(self):
        def unstable(b, j, p):
            return self.read(b, j, p, drift=(2., 2., -2.)[j])
        decision = self.monitor.advance(0, 8, self.plans[0], unstable, adaptive=True)
        self.assertIsNone(decision.selected)


if __name__ == "__main__":
    unittest.main()

"""NumPy contracts for state induction, qualification, routing and recovery."""

import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from experiments.knowledge_core_unification.hmce.active_causality.model import (
    TOLERANCE,
    Candidate,
)
from experiments.knowledge_core_unification.hmce.active_causality.monitor import Monitor
from experiments.knowledge_core_unification.hmce.active_causality.observations import (
    Reading,
    Receipt,
)
from experiments.knowledge_core_unification.hmce.state_discovery.automaton import (
    Belief,
    Machine,
    induce,
)
from experiments.knowledge_core_unification.hmce.state_discovery.effects import (
    compatible,
    confirm,
    discover,
)
from experiments.knowledge_core_unification.hmce.state_discovery.recovery import (
    Interaction,
    Recovery,
)
from experiments.knowledge_core_unification.hmce.state_discovery.sandbox import (
    CONTROLS,
    START,
    Stream,
)


def report(q, value, group="new"):
    return Receipt(group, q, tuple(Reading(str(i), value, q.state) for i in range(3)))


class MachineTests(unittest.TestCase):
    def test_equal_output_is_not_equal_state(self):
        # The two positions with output 0 have different futures.
        trace = [((0,), m) for m in (1, 1, 2) * 5]
        self.assertEqual(induce(trace, 1, 2, limit=2).status, "inconsistent")
        (graph,) = induce(trace, 1, 2).models
        self.assertEqual(len(graph.outputs), 3)
        self.assertEqual(graph.outputs[graph.advance(graph.end, (0,) * 31)], 0)

    def test_missing_is_a_set_not_an_imputed_label(self):
        machine = Machine(((1,), (2,), (0,)), (0, 0, 1), 2)
        b = Belief((machine,))
        self.assertFalse(b.observe(1))
        self.assertEqual(b.states, {(0, 0), (0, 1)})
        self.assertIsNone(b.advance((0,)))
        self.assertTrue(b.observe(3))
        self.assertEqual(len(b.states), 2)
        self.assertTrue(b.observe(2))
        self.assertEqual(b.states, {(0, 2)})

    def test_unvisited_edge_and_budget_exhaustion_block_release(self):
        partial = induce([((0,), 1)] * 5, 2, 1)
        self.assertEqual((partial.models, partial.status), ((), "underidentified"))
        truncated = induce([((0,), 1), ((0,), 2)] * 4, 1, 2, budget=2)
        self.assertEqual(
            (truncated.status, truncated.nodes, truncated.models), ("budget", 2, ())
        )
        with self.assertRaises(ValueError):
            induce([((1,), 1)], 1, 2)

    def test_competing_graphs_must_agree(self):
        first = Machine(((0,), (1,)), (0, 1), 0)
        second = Machine(((1,), (0,)), (0, 1), 0)
        b = Belief((first, second))
        self.assertIsNone(b.advance((0,)))
        b.observe(2)
        self.assertEqual(b.advance((0,)), 0)
        self.assertEqual(len(b.states), 1)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = Stream(7101, "alias")
        cls.prior = s.prior
        cls.h, cls.audit = s.calibrate()
        cls.first = s.next(START)
        cls.reading = s.receipt(cls.first, START)
        cls.law = s.prior.proposal.laws[0]

    def fitted(self):
        return Recovery(self.prior, self.h, controls=CONTROLS)

    def ready(self):
        return self.fitted().review(self.audit)

    def test_verification_before_use_and_immutable_prior(self):
        r = self.fitted()
        self.assertIsNone(r.project(self.first.actions, self.first.request))
        self.assertIs(r.bank[0], self.law)
        r.review(self.audit)
        self.assertEqual((r.states, len(r.bank), r.status), (3, 2, "verified"))
        self.assertEqual([o.rank for o in r.bank], [4, 2])
        self.assertFalse(r.execution_permitted)
        self.assertFalse(self.law.matrix.flags.writeable)
        with self.assertRaises(ValueError):
            r.review(self.audit)

    def test_recover_after_real_monitor_retest(self):
        watch = Monitor((self.prior,))
        q = self.first.request
        with self.assertRaises(ValueError):
            Recovery.after_suspension(watch, self.h, controls=3)
        old = watch.predict(q)
        self.assertEqual(watch.observe(report(q, -old)), "suspect")
        with self.assertRaises(ValueError):
            Recovery.after_suspension(watch, self.h, controls=3)
        self.assertEqual(watch.observe(report(q, old, "retest")), "intermittent")
        r = Recovery.after_suspension(watch, self.h, controls=3).review(self.audit)
        self.assertIsNone(watch.predict(q))
        self.assertIs(r.bank[0], self.law)
        candidates = [r.project((0,) * j, q) for j in range(1, 7)]
        self.assertTrue(
            any(y is not None and np.array_equal(y, old) for y in candidates)
        )
        self.assertIsNone(watch.predict(q))

    def test_branch_locality(self):
        other = replace(self.law, bias=-self.law.bias)
        prior = replace(self.prior, proposal=Candidate(0, (self.law, other)))
        fixed = []
        for t in self.h:
            q = replace(t.receipt.request, condition=(-1, -1, -1))
            fixed.append(replace(t, receipt=replace(t.receipt, request=q)))
        r = Recovery(prior, fixed, controls=3)
        with self.assertRaises(ValueError):
            r.predict((1,), replace(q, condition=(1, -1, -1)))
        with self.assertRaises(ValueError):
            r.predict((1,), replace(q, port=1))
        self.assertIsNone(r.pending)

    def test_freshness_and_disjoint_review(self):
        r = self.fitted()
        old = self.h[0]
        with self.assertRaises(ValueError):
            r.review([old])
        with self.assertRaises(ValueError):
            r.review([replace(old, receipt=replace(old.receipt, group="duplicate"))])
        with self.assertRaises(ValueError):
            Recovery(self.prior, self.h, controls=3, previous=[old.receipt.group])
        with self.assertRaises(ValueError):
            Recovery(replace(self.prior, status="unverified"), self.h, controls=3)
        self.assertEqual(r.review(self.audit).status, "verified")

    def test_wrong_prediction_cannot_be_relabelled_in_review(self):
        r = self.fitted()
        t = self.audit[0]
        q = t.receipt.request
        bad = report(q, np.ones(64))
        r.review([Interaction(t.actions, bad), *self.audit[1:]])
        self.assertEqual(r.status, "failed_review")
        self.assertIsNone(r.predict((0,), q))
        self.assertEqual(r.observe(report(q, q.state, "future")), "unavailable")
        with self.assertRaises(ValueError):
            r.review(self.audit)

    def test_no_evidence_or_unexplained_effect(self):
        q = self.first.request
        self.assertEqual(discover(self.law, [(q.state, None)])[1], "no_evidence")
        self.assertEqual(discover(self.law, [(q.state, np.ones(64))])[1], "unexplained")
        self.assertEqual(confirm(self.law, []), "short_review")
        self.assertEqual(confirm(self.law, [(q.state, q.state)] * 10), "weak_review")

    def test_non_mutating_forecast_and_exact_receipt(self):
        r = self.ready()
        q = self.first.request
        state = r.possibilities
        y = r.project(self.first.actions, q)
        self.assertEqual(r.possibilities, state)
        self.assertLess(np.linalg.norm(y - self.first.target), TOLERANCE)
        self.assertFalse(y.flags.writeable)
        np.testing.assert_array_equal(y, r.predict(self.first.actions, q))
        with self.assertRaises(ValueError):
            r.predict((0,), q)
        with self.assertRaises(ValueError):
            r.acknowledge((0,))
        with self.assertRaises(ValueError):
            r.observe(replace(self.reading, group=self.h[0].receipt.group))
        with self.assertRaises(ValueError):
            r.observe(replace(self.reading, request=replace(q, port=7)))
        r.observe(self.reading)
        self.assertIsNone(r.pending)
        with self.assertRaises(ValueError):
            r.observe(self.reading)

    def test_missing_reading_advances_without_inventing_a_state(self):
        r = self.ready()
        q = self.first.request
        r.predict(self.first.actions, q)
        before = r.possibilities
        self.assertEqual(
            r.observe(replace(self.reading, readings=self.reading.readings[:1])),
            "no_quorum",
        )
        self.assertEqual(before, r.possibilities)
        self.assertEqual(r.resyncs, 0)
        self.assertEqual(compatible(r.bank, q.state, None), 3)

    def test_out_of_chart_or_unseen_law(self):
        r = self.ready()
        q = self.first.request
        outside = replace(q, state=np.ones(64))
        self.assertIsNone(r.predict((0,), outside))
        self.assertEqual(r.observe(report(outside, q.state)), "outside_chart")
        r.predict((0,), q)
        self.assertEqual(r.observe(report(q, np.ones(64), "unseen")), "unknown_effect")
        self.assertIsNone(r.project((0,), q))
        self.assertIs(r.bank[0], self.law)

    def test_active_probe_is_separating_and_has_a_return_path(self):
        r = self.ready()
        q = next(
            t.receipt.request
            for t in self.audit
            if np.linalg.norm(
                r.bank[0].apply(t.receipt.request.state)
                - r.bank[1].apply(t.receipt.request.state)
            )
            > 0.3
        )
        (graph,) = r.induction.models
        ((_, current),) = r.possibilities
        command = next(
            word
            for n in (1, 2, 3)
            for word in product(range(3), repeat=n)
            if graph.outputs[graph.advance(current, word)] == 1
        )
        r.predict(command, q)
        self.assertEqual(r.last_effect, 1)
        self.assertEqual(r.observe(report(q, self.law.apply(q.state))), "resync")
        self.assertEqual(len(r.possibilities), 2)
        plan = r.diagnostic(q)
        self.assertIsNotNone(plan)
        for state in range(3):
            self.assertEqual(graph.advance(state, plan.forward + plan.back), state)
        self.assertIsNone(r.predict(plan.forward, q))
        r.observe(report(q, self.law.apply(q.state), "diagnosis"))
        r.acknowledge(plan.back)
        self.assertEqual(len(r.possibilities), 1)
        self.assertIsNone(r.diagnostic(q))

    def test_no_automatic_acceptance_for_foreign_controls(self):
        r = self.ready()
        for actions in ((), (-1,), (True,), (3,), ["x"]):
            with self.assertRaises(ValueError):
                r.predict(actions, self.first.request)
        self.assertIsNone(r.pending)


class IntegrationTests(unittest.TestCase):
    def test_completed_trace_constraints_preserve_short_exhaustive_solutions(self):
        for observations in product((1, 2, 3), repeat=5):
            trace = [((i % 2,), label) for i, label in enumerate(observations)]
            a, b = [induce(trace, 2, 2, horizon=h, limit=3) for h in (0, 6)]
            self.assertEqual((a.models, a.status), (b.models, b.status))
            self.assertLessEqual(b.nodes, a.nodes)

    def test_qualified_dynamics_generalize_to_long_words_and_returns(self):
        s = Stream(7102, "alias")
        original = s.prior.proposal.laws[0]
        history, audit = s.calibrate()
        model = Recovery(s.prior, history, controls=3).review(audit)
        matched = 0
        previous = None
        for i in range(START, START + 96):
            trial = s.next(i)
            pred = model.predict(trial.actions, trial.request)
            self.assertLess(np.linalg.norm(pred - trial.target), TOLERANCE)
            if previous == "merge" and trial.effect == "spin":
                matched += 1
                self.assertIs(model.bank[model.last_effect], original)
            model.observe(s.receipt(trial, i))
            previous = trial.effect
        self.assertGreater(matched, 0)
        self.assertEqual(model.resyncs, 0)

    def test_persistent_misfit_cannot_reopen_after_every_sample(self):
        s = Stream(7103, "breakdown")
        history, audit = s.calibrate()
        model = Recovery(s.prior, history, controls=3).review(audit)
        self.assertEqual(model.status, "verified")
        for i in range(START, START + 96):
            t = s.next(i)
            model.predict(t.actions, t.request)
            model.observe(s.receipt(t, i))
        self.assertEqual(model.status, "unstable")
        self.assertIsNone(model.project(t.actions, t.request))
        self.assertIs(model.bank[0], s.prior.proposal.laws[0])

    def test_independent_regime_stays_closed(self):
        s = Stream(7101, "iid")
        history, audit = s.calibrate()
        model = Recovery(s.prior, history, controls=3)
        if model.status == "candidate":
            model.review(audit)
        self.assertNotEqual(model.status, "verified")
        self.assertIsNone(model.project((0,), s.next(START).request))

    def test_partial_graph_pruning_recovers_a_budget_limited_world(self):
        s = Stream(7203, "four")
        history, audit = s.calibrate()
        basic = Recovery(s.prior, history, controls=3, horizon=0)
        improved = Recovery(s.prior, history, controls=3)
        self.assertEqual(basic.status, "budget")
        self.assertFalse(basic.induction.models)
        self.assertLess(improved.induction.nodes, basic.induction.nodes)
        self.assertEqual(improved.review(audit).status, "verified")
        self.assertEqual((len(improved.bank), improved.states), (3, 4))

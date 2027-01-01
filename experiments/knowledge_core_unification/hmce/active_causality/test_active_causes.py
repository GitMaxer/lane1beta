"""Small CPU invariants without assets, torch, checkpoints or network access."""

import unittest
from dataclasses import replace

import numpy as np

from experiments.knowledge_core_unification.hmce.active_causality.diagnosis import (
    challenge,
)
from experiments.knowledge_core_unification.hmce.active_causality.learner import (
    Explorer,
    review,
)
from experiments.knowledge_core_unification.hmce.active_causality.model import (
    Chart,
    Search,
)
from experiments.knowledge_core_unification.hmce.active_causality.monitor import Monitor
from experiments.knowledge_core_unification.hmce.active_causality.observations import (
    CONDITIONS,
    Reading,
    Receipt,
    Request,
)
from experiments.knowledge_core_unification.hmce.active_causality.world import (
    LEVELS,
    World,
)

I = np.eye(64)
C = CONDITIONS[0]


def report(group, q, out=None, drift=None):
    value = q.state if out is None else out
    d = I[55] * 0.4 if drift is None else drift
    return Receipt(
        group, q, tuple(Reading(str(i), value + d, q.state + d) for i in range(3))
    )


def missing(group, q):
    return Receipt(group, q, tuple(Reading(str(i), I[i], I[21]) for i in range(3)))


class EvidenceTests(unittest.TestCase):
    def test_signals_are_finite_immutable_and_may_vanish(self):
        x = I[0].copy()
        q = Request(1, x, C)
        x[:] = 0
        self.assertEqual(q.state[0], 1)
        with self.assertRaises(ValueError):
            q.state.flags.writeable = True
        for bad in (I[0, :20], np.full(64, np.nan), I[:1]):
            with self.assertRaises(ValueError):
                Request(0, bad, C)
        for cond in ((True, 1, 1), (0, 1, 1), [1, 1, 1]):
            with self.assertRaises(ValueError):
                Request(0, x, cond)
        self.assertTrue(np.all(Request(0, x, C).state == 0))

    def test_omission_cancels_matched_disturbance(self):
        q = Request(0, I[0], C)
        for drift in (I[4], 2 * I[5], -I[9]):
            r = report("a", q, I[2], drift)
            np.testing.assert_array_equal(r.estimate()[0], I[2])
            self.assertFalse(np.array_equal(r.estimate(mode="treated")[0], I[2]))

    def test_duplicate_witnesses_are_not_independent(self):
        q = Request(0, I[0], C)
        ok = report("r", q, I[1])
        bad = Reading("faulty", I[3], I[0])
        repeated = replace(ok, readings=ok.readings[:2] + (bad,) * 5)
        y, discord = repeated.estimate()
        self.assertTrue(discord)
        np.testing.assert_array_equal(y, I[1])
        np.testing.assert_array_equal(repeated.estimate(mode="copies")[0], I[3])
        self.assertIsNone(replace(ok, readings=(bad,) * 6).estimate()[0])

    def test_inconsistent_lineage_and_missing_quorum(self):
        q = Request(0, I[0], C)
        r = report("r", q)
        contradictory = replace(r.readings[0], treated=I[1])
        self.assertIsNone(
            replace(
                r, readings=(r.readings[0], contradictory, r.readings[1])
            ).estimate()[0]
        )
        self.assertIsNone(missing("g", q).estimate()[0])

    def test_nontransitive_sensor_consensus_refuses(self):
        q = Request(0, I[0], C)
        # Center is close to each endpoint; endpoints disagree.
        rows = [Reading(str(i), I[0] + f*I[5], I[0]) for i,f in enumerate((0.,.04,.08))]
        for order in (rows, rows[::-1], rows[1:]+rows[:1]):
            self.assertIsNone(Receipt("star", q, tuple(order)).estimate()[0])

    def test_one_use_and_exact_request(self):
        w = World(33)
        agent = Explorer(w.state[w.train], 8)
        q = agent.ask()
        r = w.sample(q, "g")
        with self.assertRaises(ValueError):
            w.sample(q, "g")
        with self.assertRaises(ValueError):
            agent.tell(replace(r, request=replace(q, port=7)))
        self.assertEqual(len(agent.log), 0)
        agent.tell(r)
        with self.assertRaises(ValueError):
            agent.observe(r)
        with self.assertRaises(ValueError):
            agent.observe(report("foreign", w.request(0, w.test[0], C)))

    def test_acquisition_and_review_never_mix(self):
        w = World(34)
        e = Explorer(w.state[w.train], 8)
        with self.assertRaises(ValueError):
            review(e, w.state[w.train], w.sample)
        with self.assertRaises(ValueError):
            w.sample(w.request(0, w.review[0], C), "misuse")
        with self.assertRaises(ValueError):
            w.sample(w.request(0, w.test[0], C), "test", audit=True)
        e.ask()
        with self.assertRaises(ValueError):
            review(e, w.state[w.review], w.sample)
        with self.assertRaises(ValueError):
            e.ask()


class DiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World(4701)
        w = cls.w
        cls.e = Explorer(w.state[w.train], 8, seed=5020, policy="hybrid").run(
            w.sample, 96
        )
        cls.v = review(cls.e, w.state[w.review], w.sample, reserve=96 - len(cls.e.log))

    def test_anonymous_operators_on_unseen_states(self):
        w = self.w
        self.assertEqual(self.e.chart.dim, 4)
        self.assertLessEqual(len(w.used), 192)
        for i, v in enumerate(self.v):
            self.assertFalse(v.execution_permitted)
            if w.names[i] == "latent":
                self.assertIsNone(v.predict(w.state[w.test[0]], C))
                self.assertEqual(v.status, "conflict")
                continue
            self.assertEqual(v.status, "verified")
            for c in CONDITIONS:
                z = w.state[w.test[0]]
                t = w.state[w.step(i, w.test[0], c)]
                self.assertLess(np.linalg.norm(v.predict(z, c) - t), 0.085)
                self.assertEqual(v.proposal.law(c).rank, w.truth_rank(i, c))

    def test_rank_loss_keeps_forward_but_refuses_inverse(self):
        w = self.w
        for i, name in enumerate(w.names):
            if name == "latent":
                continue
            for c in CONDITIONS:
                v = self.v[i]
                x = w.state[w.test[4]]
                y = v.predict(x, c)
                back = v.predict(y, c, inverse=True)
                if w.truth_rank(i, c) < 4:
                    self.assertIsNone(back)
                    self.assertGreater(v.collisions, 0)
                else:
                    np.testing.assert_allclose(back, x, atol=1e-8)

    def test_total_reset_erases_distinct_histories(self):
        w = self.w
        v = self.v[w.names.index("reset")]
        x, z = w.state[w.test[:2]]
        self.assertGreater(np.linalg.norm(x - z), 0.1)
        np.testing.assert_allclose(v.predict(x, C), v.predict(z, C))
        self.assertEqual(v.proposal.law(C).rank, 0)
        self.assertIsNone(v.predict(I[60], C))

    def test_rank_deficient_training_is_not_erasure(self):
        chart = Chart.learn(self.w.state[self.w.train])
        q = Request(0, self.w.state[0], C)
        rows = [(replace(q, condition=cond), I[0]) for cond in CONDITIONS]
        search = Search(chart, rows)
        self.assertIsNone(search.candidate)
        self.assertEqual(search.status, "exploring")

    def test_budget_and_unusable_receipts(self):
        w = self.w
        e = Explorer(w.state[w.train], 8, policy="hybrid")
        e.run(lambda q, group: missing(group, q), 20)
        self.assertEqual(len(e.log), 20)
        self.assertTrue(all(not r for r in e.rows))
        self.assertTrue(all(m.candidate is None for m in e.models))
        with self.assertRaises(ValueError):
            e.run(None, -1)

    def test_only_missing_audits_may_retry(self):
        w = self.w
        e = Explorer(w.state[w.train], 1, policy="hybrid")
        e.run(lambda q, group: report(group, q), 18)

        def sample(q, group, *, audit):
            if group == "review-0-0":
                return missing(group, q)
            if group == "review-0-1":
                return report(group, q, -q.state)
            return report(group, q)

        v = review(e, w.state[w.review], sample, reserve=6)[0]
        self.assertEqual((v.status, v.retries), ("failed_prediction", 1))
        self.assertIsNone(v.predict(I[3], C))

    def test_deterministic_feedback_and_context_split(self):
        w = World(4701)
        other = Explorer(w.state[w.train], 8, seed=5020, policy="hybrid").run(
            w.sample, 96
        )
        self.assertEqual(
            [r.request.key for r, *_ in self.e.log],
            [r.request.key for r, *_ in other.log],
        )
        for name in ("fork", "switch"):
            i = w.names.index(name)
            self.assertEqual(self.v[i].proposal.gate, w.gates[i])
        self.assertTrue(any(why == "retest" for _, why, *_ in self.e.log))

    def test_intervention_breaks_confounding(self):
        seed = 1901
        i = World(seed).names.index("latent")
        linked = challenge(seed, i, "linked", True, 8)
        active = challenge(seed, i, "active", True, 1)
        self.assertEqual((linked["initial_tie"], linked["opened"]), (1, 0))
        self.assertEqual((active["separated"], active["correct_gate"]), (1, 1))
        self.assertEqual(active["correct"], active["queries"])
        self.assertEqual(challenge(seed, i, "active", False, 8)["opened"], 0)

    def test_late_conflict_suspends_only_affected_branch(self):
        w = self.w
        i = w.names.index("switch")
        watch = Monitor(self.v, previous=w.used)
        q = w.request(i, w.test[0], C)
        other = replace(q, condition=CONDITIONS[-1])
        first = watch.predict(q)
        self.assertIsNotNone(first)
        self.assertEqual(watch.observe(report("late", q, first + I[0])), "suspect")
        self.assertIsNone(watch.predict(q))
        self.assertIsNotNone(watch.predict(other))
        with self.assertRaises(ValueError):
            watch.observe(report("late2", other))
        self.assertEqual(watch.observe(report("late2", q, first)), "intermittent")
        self.assertIsNone(watch.predict(q))
        np.testing.assert_array_equal(self.v[i].predict(q.state, C), first)
        with self.assertRaises(ValueError):
            watch.observe(report("late", q))

    def test_held_states_are_fresh(self):
        w = self.w
        np.testing.assert_array_equal(
            np.sort(np.r_[w.train, w.review, w.test]), np.arange(len(LEVELS))
        )
        self.assertTrue(all(r.request.state.tobytes() in w.ids for r, *_ in self.e.log))
        self.assertTrue(
            all(w.ids[r.request.state.tobytes()] in w.train for r, *_ in self.e.log)
        )

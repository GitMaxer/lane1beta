import hashlib
import json
import unittest
from dataclasses import replace
from neuroenergetic_arbitration import Config, context_of
from neuroenergetic_meta_memory import Domain, _canonical, _digest
from neuroenergetic_consolidation import (ConsolidationBook, ConsolidationPolicy,
                                          load_book)

D = Domain("ref", "injected", "test", "1", "selected")
C = Config(global_exploration=48, per_context_exploration=12)
P = ConsolidationPolicy(overhead_ns=0)
T = 10**12
A = context_of(32, 2, 3, 64, .9, .7, .8)
B = context_of(32, 2, 3, 64, .1, .9, .4)
U = context_of(32, 2, 3, 64, 0, .9, .9)
X = context_of(128, 2, 3, 64, 0, .9, .9)
GOOD = dict(always=1000, periodic=600, reserved=1200, full=1300)
BAD = dict(always=1000, periodic=1300, reserved=1200, full=1500)


def graph(n):
    return hashlib.sha256(str(n).encode()).hexdigest()


def drive(arb, context, count, costs=GOOD, ticks=64):
    rows = []
    for _ in range(count):
        d = arb.choose(context, ticks)
        arb.observe(d, costs[d.mode]*ticks)
        rows.append(d)
    return rows


def train(book, n, context, count=16, costs=GOOD):
    a = book.start(graph(n), now_ns=T+n)
    rows = drive(a, context, count, costs)
    a.finish()
    return a, rows


class TestConsolidation(unittest.TestCase):
    def book(self, config=C, policy=P):
        return ConsolidationBook(D, config, policy)

    def test_selected_probe_then_lease(self):
        b = self.book()
        a, rows = train(b, 1, A, 12)
        self.assertEqual([x.mode for x in rows[:3]], ["always"]*3)
        self.assertEqual([x.reason for x in rows[3:5]], ["consolidation_probe_discovery"]*2)
        self.assertEqual(rows[5].reason, "consolidation_lease")
        self.assertEqual(b.exploration, 2)
        self.assertEqual(b.validations, 0)
        self.assertTrue(next(iter(b.records.values())).positive)

    def test_exact_prior_requires_two_real_target_probes(self):
        b = self.book()
        train(b, 1, A)
        b, reason = load_book(b.dump(), D, C, P, now_ns=T+2)
        self.assertEqual(reason, "loaded")
        _, rows = train(b, 2, A, 8)
        self.assertEqual([x.reason for x in rows[3:5]], ["consolidation_probe_exact"]*2)
        self.assertEqual(b.exploration, 2)
        self.assertEqual(b.validations, 2)

    def test_hierarchy_requires_independent_graphs_and_contexts(self):
        b = self.book()
        train(b, 1, A)
        _, r = train(b, 2, B, count=5)
        self.assertEqual(r[3].reason, "consolidation_probe_discovery")
        _, r = train(b, 3, U, count=7)
        self.assertEqual(r[3].reason, "consolidation_probe_hierarchy")
        self.assertEqual(r[4].reason, "consolidation_probe_hierarchy")
        self.assertEqual(r[5].reason, "consolidation_lease")
        self.assertEqual(b.exploration, 4)
        self.assertEqual(b.validations, 2)

    def test_single_graph_multiple_contexts_not_independent(self):
        b = self.book()
        a = b.start(graph(1), now_ns=T)
        drive(a, A, 5)
        drive(a, B, 5)
        a.finish()
        _, rows = train(b, 2, U, 6)
        self.assertEqual(rows[3].reason, "consolidation_probe_discovery")

    def test_same_context_multiple_graphs_not_hierarchy(self):
        b = self.book()
        train(b, 1, A, 5)
        train(b, 2, A, 5)
        _, rows = train(b, 3, U, 6)
        self.assertEqual(rows[3].reason, "consolidation_probe_discovery")

    def test_no_geometry_transfer(self):
        b = self.book()
        train(b, 1, A, 5)
        train(b, 2, B, 5)
        _, rows = train(b, 3, X, 6)
        self.assertEqual(rows[3].reason, "consolidation_probe_discovery")

    def test_negative_vote_inhibits_exact_and_broad(self):
        b = self.book()
        train(b, 1, A, 5)
        train(b, 2, B, 5)
        a, rows = train(b, 3, U, 5, BAD)
        self.assertEqual(rows[3].reason, "consolidation_probe_hierarchy")
        self.assertEqual(a.events[-1]["reason"], "probe_rejected")
        _, rows = train(b, 4, U, 9)
        self.assertNotIn("periodic", [d.mode for d in rows])
        # Exact positive votes on A remain eligible; broad conflicting
        # evidence does not confer an unseen-context lease.
        z = context_of(32, 2, 3, 64, .1, .7, .8)
        _, rows = train(b, 5, z, 5)
        self.assertEqual(rows[3].reason, "consolidation_probe_discovery")

    def test_lease_drift_is_immediate_inhibitory_receipt(self):
        b = self.book()
        a = b.start(graph(1), now_ns=T)
        drive(a, A, 5)
        rows = drive(a, A, 2, BAD)
        self.assertEqual(rows[0].reason, "consolidation_lease")
        self.assertEqual(rows[1].mode, "always")
        self.assertEqual(a.drift_resets, 1)
        self.assertFalse(next(iter(b.records.values())).positive)
        a.finish()

    def test_lease_is_bounded(self):
        b = self.book(policy=replace(P, lease_visits=2))
        _, rows = train(b, 1, A, 9)
        self.assertEqual(sum(r.reason == "consolidation_lease" for r in rows), 2)
        self.assertEqual(rows[7].mode, "always")

    def test_overhead_guard_rejects_small_gain(self):
        b = self.book(policy=replace(P, overhead_ns=10**6))
        a, rows = train(b, 1, A, 7)
        self.assertNotIn("consolidation_lease", [r.reason for r in rows])
        self.assertEqual(a.events[0]["reason"], "probe_rejected")

    def test_validation_with_exhausted_discovery(self):
        c = replace(C, global_exploration=2, per_context_exploration=2)
        b = self.book(config=c)
        train(b, 1, A, 5)
        b, _ = load_book(b.dump(), D, c, P, now_ns=T+2)
        _, rows = train(b, 2, A, 8)
        self.assertEqual(rows[3].reason, "consolidation_probe_exact")
        self.assertEqual(b.exploration, 2)
        self.assertEqual(b.validations, 2)

    def test_both_ledger_caps_and_incomplete_probe(self):
        c = replace(C, global_exploration=2, per_context_exploration=2)
        p = replace(P, max_validations=2, per_context_validations=2)
        b = self.book(config=c, policy=p)
        train(b, 1, A, 5)
        train(b, 2, A, 4)  # one real probe, no vote
        self.assertEqual(len(b.records), 1)
        b, _ = load_book(b.dump(), D, c, p, now_ns=T+3)
        _, r = train(b, 3, A, 8)
        self.assertTrue(all(d.mode == "always" for d in r))
        self.assertEqual((b.exploration, b.validations), (2, 1))

    def test_ttl_and_logical_age_preserve_ledger(self):
        p = replace(P, ttl_seconds=1, max_sessions_age=1)
        b = self.book(policy=p)
        train(b, 1, A, 5)
        data = b.dump()
        expired, why = load_book(data, D, C, p, now_ns=T+2*10**9)
        self.assertEqual(why, "no_fresh_evidence")
        self.assertEqual(expired.exploration, 2)
        self.assertEqual(len(expired.records), 0)
        train(b, 2, X, 1)
        train(b, 3, X, 1)
        self.assertEqual(len(b.records), 0)
        self.assertEqual(b.exploration, 2)

    def test_bounded_context_and_evidence_capacity(self):
        c = replace(C, max_contexts=2)
        p = replace(P, max_records=1)
        b = self.book(config=c, policy=p)
        train(b, 1, A, 5)
        train(b, 2, B, 5)
        _, r = train(b, 3, U, 8)
        self.assertTrue(all(d.mode == "always" for d in r))
        self.assertEqual(len(b.records), 1)
        self.assertEqual(b.exploration, 4)
        b, why = load_book(b.dump(), D, c, p, now_ns=T+4)
        self.assertEqual(why, "loaded")
        self.assertEqual(b.exploration, 4)

    def test_invalid_checksums_policy_domain_and_ledger(self):
        b = self.book()
        train(b, 1, A, 5)
        data = b.dump()
        self.assertEqual(load_book(data, D, C, replace(P, lease_visits=99), now_ns=T+2)[1], "policy_mismatch")
        self.assertEqual(load_book(data, replace(D, threads="other"), C, P, now_ns=T+2)[1], "domain_mismatch")
        self.assertEqual(load_book(data, D, C, P, now_ns=T)[1], "invalid_memory")
        env = json.loads(data)
        env["payload"]["exploration"] = 0
        self.assertEqual(load_book(_canonical(env), D, C, P, now_ns=T+2)[1], "checksum_mismatch")
        env["sha256"] = _digest(env["payload"])
        self.assertEqual(load_book(_canonical(env), D, C, P, now_ns=T+2)[1], "invalid_memory")

    def test_same_graph_overwrites_one_vote_and_parent(self):
        b = self.book()
        train(b, 1, A, 5)
        data = b.dump()
        b, _ = load_book(data, D, C, P, now_ns=T+2)
        a = b.start(graph(1), now_ns=T+2)
        drive(a, A, 5)
        a.finish()
        self.assertEqual(len(b.records), 1)
        self.assertEqual(json.loads(b.dump())["payload"]["parent"], json.loads(data)["sha256"])
        self.assertEqual(b.validations, 2)

    def test_serial_and_lifecycle_contract(self):
        b = self.book()
        a = b.start(graph(1), now_ns=T)
        with self.assertRaises(ValueError):
            b.start(graph(2), now_ns=T)
        with self.assertRaises(ValueError):
            a.observe(None, 1)
        d = a.choose(A, 64)
        with self.assertRaises(ValueError):
            a.choose(A, 64)
        with self.assertRaises(ValueError):
            a.finish()
        with self.assertRaises(ValueError):
            b.dump()
        with self.assertRaises(ValueError):
            a.observe(replace(d), 100)
        a.observe(d, 100)
        a.finish()
        with self.assertRaises(ValueError):
            a.choose(A, 64)

    def test_short_horizon_never_probes(self):
        b = self.book()
        a = b.start(graph(1), now_ns=T)
        ctx = context_of(32, 2, 3, 4, .9, .7, .8)
        self.assertTrue(all(d.mode == "always" for d in drive(a, ctx, 20, ticks=4)))
        a.finish()
        self.assertEqual(b.exploration, 0)


if __name__ == "__main__":
    unittest.main()

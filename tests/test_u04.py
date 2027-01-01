from dataclasses import replace
import unittest
import numpy as np
from experiments.u04.worlds import synthetic, hide_local
from hkb import Map
from hkb.bridges import Balance
from hkb.topology import LawBook, Region, resolve
from hkb.partition import PartitionBook
from hkb.value import Candidates, Research


class Structures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = synthetic(4013, "overlap")
        cls.d = d
        cls.dev, cls.test = d.destinations["C"]
        cls.b = LawBook(d.world, d.train, d.core)
        cls.ed = cls.b.validate(d.world, d.witness, cls.dev)

    def test_overlap_requires_both(self):
        b = self.b
        self.assertEqual(len(b.contacts), 1)
        link = b.contacts[0]
        self.assertGreater(link.shared, 0)
        self.assertEqual(b.rules[link.junction].parents, (link.left, link.right))
        y, conflict = b.predict(self.d.world, self.test, self.ed)
        self.assertFalse(conflict.any())
        np.testing.assert_array_equal(y, self.d.truth["C"])
        plain = b.compare(self.d.world, self.test, self.ed, junctions=False)[0]
        self.assertGreater(int((plain != y).sum()), 0)
        i = int(np.flatnonzero(y != plain)[0])
        trace = b.explain(self.d.world, self.test, self.ed, i)
        self.assertEqual(trace["decisive"], [link.junction])
        self.assertEqual(len(trace["matched"]), 3)
        self.assertEqual(trace["origin"], "inferred")
        self.assertTrue(trace["coordinates"][0])
        self.assertTrue(all(self.d.world.records[k].role != "response" for k in trace["evidence"]))

    def test_suspend_reversible(self):
        earlier = self.ed.key
        after = self.b.suspend(self.ed, 0, "source challenged")
        self.assertEqual(after.active, (1,))
        self.assertEqual(after.parent, earlier)
        self.assertEqual(after.decision[2].state, "blocked")
        self.assertNotEqual(after.key, earlier)
        self.assertEqual(self.ed.key, earlier)
        self.assertEqual(self.ed.active, (0, 1, 2))
        with self.assertRaises(ValueError):
            self.b.suspend(after, 2, "already blocked")
        with self.assertRaises(ValueError):
            self.b.suspend(self.ed, 0, " ")

    def test_incomparable_conflict_has_no_iteration_priority(self):
        def region(term, label):
            return Region(term, label, (), 1, Balance(1, 1, 0), ())
        a, b, c = (0, "a"), (1, "b"), (2, "c")
        rules = [region((a,), 1), region((b, c), 2), region((a, b, c), 2)]
        base = np.array([0, 0, 0])
        masks = [np.array([1, 1, 0], bool), np.array([0, 1, 1], bool), np.array([0, 1, 0], bool)]
        for order in ((0, 1), (1, 0)):
            out, unsure = resolve(base, rules, order, masks)
            np.testing.assert_array_equal(out, [1, 0, 2])
            np.testing.assert_array_equal(unsure, [False, True, False])
        y, flagged = resolve(base, rules, (2, 1, 0), masks)
        np.testing.assert_array_equal(y, [1, 2, 2])
        self.assertFalse(flagged.any())

    def test_stale_malformed_or_wrong_scope(self):
        t = self.test
        for bad in (self.dev, replace(t, version="stale"), replace(t, evidence=()),
                    replace(t, records=t.records[::-1]), replace(t, queries=t.queries[::-1])):
            with self.assertRaises(ValueError):
                self.b.predict(self.d.world, bad, self.ed)
        with self.assertRaises(ValueError):
            self.b.predict(self.d.world, t, replace(self.ed, note="forged"))
        with self.assertRaises(ValueError):
            self.b.predict(self.d.world.revise(retract=["B.dev.0.out"]), t, self.ed)

    def test_witness_only_is_provisional(self):
        replica = self.b.validate(self.d.world, self.d.witness)
        with self.assertRaises(ValueError):
            self.b.predict(self.d.world, self.test, replica)
        self.assertTrue(self.b.compare(self.d.world, self.test, replica)[0].size)

    def test_repeated_source_and_forged_evidence(self):
        d = self.d
        with self.assertRaises(ValueError):
            self.b.validate(d.world, d.witness, d.witness)
        with self.assertRaises(ValueError):
            self.b.validate(d.world, replace(d.witness, labels=d.witness.labels[::-1]), self.dev)
        w = Map(d.world.entities, d.world.roles, tuple(
            replace(f, source="A") if f.scope == "C" and f.role == "b" else f
            for f in d.world.facts))
        train, witness, dev = [p.view.extract(w, p.queries, training=True)
                               for p in (d.train, d.witness, self.dev)]
        for model in (LawBook, PartitionBook):
            with self.assertRaises(ValueError):
                model(w, train, d.core).validate(w, witness, dev)

    def test_noisy_and_failed_confirmation(self):
        for case in ("noise", "bad_witness"):
            d = synthetic(4051, case)
            for model in (LawBook, PartitionBook):
                b = model(d.world, d.train, d.core)
                self.assertFalse(b.validate(d.world, d.witness, d.destinations["C"][0]).active)

    def test_invalid_depth(self):
        for depth in (False, 0, -1, 10):
            with self.assertRaises(ValueError):
                LawBook(self.d.world, self.d.train, 2, depth=depth)

    def test_address_order_independence(self):
        t = self.d.train
        rev = t.view.extract(self.d.world, t.queries[::-1], training=True)
        other = LawBook(self.d.world, rev, 2)
        self.assertEqual(self.b.rules, other.rules)
        self.assertEqual(self.b.contacts, other.contacts)


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = synthetic(4013)
        cls.d = d
        cls.dev, cls.test = d.destinations["C"]
        cls.b = PartitionBook(d.world, d.train, d.core)
        cls.e = cls.b.validate(d.world, d.witness, cls.dev)

    def test_nested_exception_gates(self):
        self.assertEqual(self.e.active, (0, 1, 2))
        self.assertEqual([r.depth for r in self.b.rules], [1, 2, 3])
        self.assertEqual(self.b.rules[2].parents, (1,))
        for entry in self.e.decision:
            for stat in (entry.training, entry.witness, entry.local):
                self.assertTrue(stat.passed)
                self.assertEqual(stat.spoiled, 0)
        y, flags = self.b.predict(self.d.world, self.test, self.e)
        np.testing.assert_array_equal(y, self.d.truth["C"])
        self.assertFalse(flags.any())

    def test_reopening_coverage_checks_parent_again(self):
        # The middle rule covers 22/22 until 16 exceptional cases return.
        after = self.b.suspend(self.e, 2, "recheck")
        self.assertEqual(self.e.decision[1].local, Balance(22, 22, 0))
        self.assertEqual(after.decision[1].local, Balance(38, 22, 16))
        self.assertEqual(after.active, (0,))
        self.assertEqual(after.decision[1].state, "local_failed")
        self.assertEqual(after.parent, self.e.key)
        self.assertEqual(self.e.active, (0, 1, 2))

    def test_branch_cut(self):
        cut = self.b.suspend(self.e, 0, "cut")
        self.assertEqual([r.state for r in cut.decision], ["suspended", "blocked", "blocked"])
        plain = self.b.compare(self.d.world, self.test, self.e, depth=0)[0]
        np.testing.assert_array_equal(plain, self.b.predict(self.d.world, self.test, cut)[0])

    def test_fail_closed_after_revision(self):
        with self.assertRaises(ValueError):
            self.b.validate(self.d.world, self.d.witness, self.test)
        with self.assertRaises(ValueError):
            self.b.suspend(replace(self.e, parent="forged"), 1, "bad")


class InformationValue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = synthetic(4013)
        cls.hidden = hide_local(cls.s)
        cls.w = cls.hidden.world
        dev = cls.hidden.destinations["C"][0]
        cls.p = dev.view.extract(cls.w, dev.queries[:10])
        rows = ("0010111010", "0000000101", "1111111001", "0100111011", "1111011111", "0100110000")
        cls.votes = {str(i): list(map(int, row)) for i, row in enumerate(rows)}
        cls.pool = Candidates(cls.w, cls.p, cls.votes)

    def test_dev_answers_are_physically_absent(self):
        for q in self.hidden.destinations["C"][0].queries:
            self.assertFalse(self.w.lookup(q.scope, q.subject, "response"))
        self.assertFalse(self.hidden.truth)
        with self.assertRaises(ValueError):
            Candidates(self.s.world, self.s.destinations["C"][0], self.votes)

    def test_risk_by_explicit_conditioning(self):
        pool = self.pool
        prior = np.arange(1, len(pool.names)+1, dtype=float)
        prior /= prior.sum()
        gains, _ = pool.utility(prior)
        for i, likelihood in enumerate(pool.channel):
            future = 0.
            for row in likelihood:
                p = float(row @ prior)
                posterior = row*prior/p
                future += p * min(pool.loss @ posterior)
            self.assertAlmostEqual(gains[i], min(pool.loss @ prior)-future, places=10)

    def test_disagreement_is_not_always_decisive(self):
        value = Research(self.pool, 1, 12, "value").ask()
        entropy = Research(self.pool, 1, 12, "entropy").ask()
        self.assertIn(value.index, (0, 3))
        self.assertIn(entropy.index, (2, 8))
        self.assertGreater(value.gain, entropy.gain)
        self.assertAlmostEqual(value.gain, 1/60)

    def test_identical_predictions_share_prior(self):
        pool = Candidates(self.w, self.p, dict(self.votes, copy=self.votes["2"]))
        self.assertEqual(pool.names, self.pool.names)
        with self.assertRaises(ValueError):
            pool.loss[0, 0] = 3

    def test_budget_and_replay(self):
        for policy in Research.policies:
            session = Research(self.pool, 3, 10, policy)
            while (q := session.ask()) is not None:
                self.assertEqual(q, session.ask())
                session.observe(self.w, q, "yes")
                self.assertAlmostEqual(sum(session.posterior), 1.)
                with self.assertRaises(ValueError):
                    session.observe(self.w, q, "yes")
            self.assertEqual(len({q.index for q, _ in session.history}), 3)
            self.assertIsNone(session.ask())
        self.assertIsNone(Research(self.pool, 0, 1).ask())

    def test_order_and_snapshot(self):
        s = Research(self.pool, 2, 43)
        q = s.ask()
        before = s.posterior
        for w, req, value in ((self.w, q, "other"), (self.s.world, q, "yes"),
                              (self.w, replace(q, index=77), "yes")):
            with self.assertRaises(ValueError):
                s.observe(w, req, value)
        self.assertEqual(s.posterior, before)
        s.observe(self.w, q, "yes")
        self.assertNotEqual(s.posterior, before)

    def test_input_validation(self):
        for votes in ({}, {"a": [0]}, {"a": [4]*10}, {"a": [.4]*10}):
            with self.assertRaises(ValueError):
                Candidates(self.w, self.p, votes)
        for budget in (True, 11, -1):
            with self.assertRaises(ValueError):
                Research(self.pool, budget, 1)

from dataclasses import replace
import unittest
from hkb.audit import SeparateAudit, supported, tail, replicate
from hkb.bridges import Balance
from hkb.frontier import Search
from hkb.registry import LawRecord
from tests.test_u05 import scenario


class IndependentSampling(unittest.TestCase):
    def setUp(self):
        self.study, self.f, self.answer = scenario()
        self.plan = SeparateAudit(self.f, 2, 6100)

    def test_exact_regression(self):
        self.assertEqual(tail(8, 6), 37/256)
        self.assertTrue(Balance(8, 6, 2).passed)
        self.assertFalse(supported(Balance(8, 6, 2)))
        self.assertTrue(supported(Balance(8, 7, 1)))
        self.assertFalse(supported(Balance(7, 7, 0)))
        self.assertEqual(tail(0, 0), 1)
        with self.assertRaises(ValueError):
            tail(5, 6)

    def test_draw_precedes_search_but_labels_follow_it(self):
        for policy in Search.policies:
            requests = []

            def answer(k, j):
                requests.append((k, j))
                return self.answer(k, j)

            search, audit = self.plan.collect(policy, 16, 6100, answer)
            self.assertEqual(tuple(requests[-4:]), self.plan.reserved)
            self.assertEqual(len(set(requests)), 16)
            self.assertEqual(len(search), 12)
            self.assertEqual(len(audit), 4)

    def test_channels_cannot_overlap_or_cross(self):
        search, audit = self.plan.collect("directed", 16, 6100, self.answer)
        for args in ((search+audit[:1], audit), (search, audit[::-1]),
                     (search, audit[1:]), (search[:1]*2, audit), ((), audit)):
            with self.assertRaises(ValueError):
                self.plan.review(*args)

    def test_separate_statistical_effects(self):
        search, audit = self.plan.collect("directed", 16, 6100, self.answer)
        rev = self.plan.review(search, audit).proposed
        self.assertEqual(rev.active, (0, 1))
        # Change only audit labels. Child fits on both panels must stay identical.
        edited = tuple((k, j, 1-y) for k, j, y in audit)
        alternate = self.plan.review(search, edited).proposed
        self.assertEqual(rev.decision[1], alternate.decision[1])
        self.assertNotEqual(rev.decision[0], alternate.decision[0])
        self.assertNotEqual(rev.key, alternate.key)
        record = LawRecord.conditional(self.f, rev, 1)
        self.assertEqual(record.domain, ("C", "active"))
        self.assertEqual(record.sources, ("A", "B", "C"))
        with self.assertRaises(ValueError):
            LawRecord.conditional(self.f, replace(rev, plan="other"), 1)

    def test_extra_search_rows_do_not_change_parent_counts(self):
        search, audit = self.plan.collect("directed", 16, 6100, self.answer)
        base = self.plan.review(search, audit).proposed
        seen = {(k, j) for k, j, y in search+audit}
        mask = self.f.sources[0].blind[1][0] & ~self.f.sources[0].blind[1][1]
        additional = tuple((0, j, 0) for j in range(len(mask)) if mask[j] and (0, j) not in seen)
        self.assertGreater(len(additional), 25)
        # A mixed review would revoke the parent under this targeted distribution.
        self.assertNotIn(0, self.f.review(search+additional).active)
        split = self.plan.review(search+additional, audit).proposed
        self.assertEqual(split.decision, base.decision)

    def test_replication_is_one_shot(self):
        logs = self.plan.collect("directed", 16, 6100, self.answer)
        requests = []

        def measure(k, j):
            self.assertNotIn((k, j), {(u, i) for u, i, _ in logs[0]+logs[1]})
            requests.append((k, j))
            return self.answer(k, j)

        original, final, checks = replicate(self.plan, *logs, 6100, measure)
        self.assertEqual(final.active, (0, 1))
        self.assertEqual(len(checks), 5)
        self.assertEqual(len(set(requests)), 5)
        again, stopped, other = replicate(self.plan, *logs, 6100, lambda k, j: "yes")
        self.assertEqual(original, again)
        self.assertEqual(stopped, self.f.initial)
        self.assertEqual([x[:2] for x in checks], [x[:2] for x in other])

    def test_no_candidate_no_recheck(self):
        _, f, measure = scenario("absent")
        plan = SeparateAudit(f, 2, 6100)
        logs = plan.collect("directed", 16, 6100, measure)
        _, rev, checks = replicate(plan, *logs, 6100, lambda *args: self.fail())
        self.assertEqual(checks, ())
        self.assertEqual(rev.active, f.initial.active)

    def test_invalid_budget_or_reserved_identity(self):
        for n in (False, 0, 161):
            with self.assertRaises(ValueError):
                SeparateAudit(self.f, n, 5)
        with self.assertRaises(ValueError):
            self.plan.collect("random", 4, 6100, self.answer)
        with self.assertRaises(ValueError):
            Search(self.f, "random", 320, 6100, reserved=self.plan.reserved)
        for item in (((0, 0), (0, 0)), ((1, -1),), ((2, 0),)):
            with self.assertRaises(ValueError):
                Search(self.f, "directed", 12, 6100, reserved=item)


class BroadChanges(unittest.TestCase):
    def make(self, previously_active, per_side):
        from experiments.u05.worlds import panels
        from hkb.frontier import Source, Frontier
        from hkb.partition import PartitionBook

        def rows(n, affected, positives):
            return [((j % 2, int(j < affected)), int(j < positives)) for j in range(n)]

        blocks = {("A", "dev"): rows(200, 80, 80), ("C", "test"): rows(100, 50, 50)}
        for k in ("B", "C"):
            blocks[k, "dev"] = rows(120, 60, 39 if previously_active else 38)
            blocks[k, "pool"] = rows(100, 50, 0 if previously_active else 50)
        s, dev, pools, labels = panels(("u", "a"), 1, ("no", "yes"), blocks, "A", "B",
                                      ("C",), "response")
        book = PartitionBook(s.world, s.train, 1, depth=1)
        f = Frontier(*(Source(book, s.world, dev[k], pools[k]) for k in ("B", "C")))
        plan = SeparateAudit(f, per_side, 6200)
        logs = plan.collect("random", 32, 6200, lambda k, j: labels[("B", "C")[k]][j])
        return f, plan.review(*logs)

    def test_strong_audit_reinstates_root(self):
        f, d = self.make(False, 8)
        self.assertEqual(f.initial.active, ())
        self.assertEqual(d.roots, "verified")
        self.assertEqual(d.applied.active, (0,))

    def test_strong_audit_can_withdraw(self):
        f, d = self.make(True, 8)
        self.assertEqual(f.initial.active, (0,))
        self.assertEqual(d.roots, "verified")
        self.assertEqual(d.applied.active, ())

    def test_small_audit_withholds_change(self):
        f, d = self.make(True, 2)
        self.assertEqual(d.proposed.active, ())
        self.assertEqual(d.roots, "deferred")
        self.assertEqual(d.applied, f.initial)

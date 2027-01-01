from dataclasses import replace
import json
import unittest
import numpy as np
from experiments.u05.worlds import control
from experiments.u05.acquire import trial, audit, coverage
from hkb.bridges import Balance
from hkb.core import Fact
from hkb.exchange import Teacher, Exchange, prompt
from hkb.frontier import Source, Gap, Frontier, Search, outcome
from hkb.partition import PartitionBook


def scenario(mode="true"):
    s, dev, pools, labels = control(mode)
    book = PartitionBook(s.world, s.train, s.core)
    f = Frontier(*(Source(book, s.world, dev[k], pools[k]) for k in ("B", "C")))
    return s, f, lambda side, j: labels[("B", "C")[side]][j]


class Frontiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.f, measure = scenario()
        cls.test = cls.s.destinations["C"][1]
        cls.revs, cls.focus = trial(cls.f, "directed", 5100, measure)

    def test_exact_zero_budget(self):
        old = self.f.book.validate(self.s.world, self.s.witness, self.s.destinations["C"][0])
        self.assertEqual(self.f.initial.decision, old.decision)
        self.assertEqual(self.f.deferred, (1,))
        self.assertEqual(self.focus, [0, 8, 8, 8])
        self.assertEqual([len(r.measurements) for r in self.revs], [0, 8, 16, 32])

    def test_directed_requests_discriminate_and_stop(self):
        f = self.f
        before = f.initial
        self.assertEqual([g.need for g in f.gaps(1)], [4, 4])
        after = self.revs[1]
        for side, j, y in after.measurements:
            self.assertTrue(f.targets[1][side][j])
        self.assertEqual([g.need for g in f.gaps(1, after)], [0, 0])
        self.assertEqual([g.available for g in f.gaps(1, after)], [8, 8])
        self.assertEqual(before.active, (0,))
        self.assertEqual(after.active, (0, 1))

    def test_fast_review_equals_rebuilt_map(self):
        s, f = self.s, self.f
        # Independently insert only the measured labels in a new snapshot.
        rev = self.revs[2]
        facts, queries = [], [list(s.witness.queries), list(s.destinations["C"][0].queries)]
        for side, j, y in rev.measurements:
            q = f.sources[side].pool.queries[j]
            queries[side].append(q)
            facts.append(Fact(q.subject+".out", q.scope, q.subject, "response",
                              q.candidates[y], q.scope))
        w = s.world.revise(add=facts)
        train, witness, dev = [s.train.view.extract(w, qs, training=True)
                               for qs in [s.train.queries, *queries]]
        expected = PartitionBook(w, train, s.core).validate(w, witness, dev)
        self.assertEqual(rev.decision, expected.decision)

    def test_no_pool_is_not_a_rejection(self):
        s, f, measure = scenario("absent")
        self.assertEqual(coverage(f)[0]["status"], "absent")
        revs, cost = trial(f, "directed", 5100, measure)
        self.assertEqual(cost[-1], 0)
        self.assertEqual(outcome(revs[-1].decision[1]), "few")

    def test_insufficient_and_conflicting_are_independent(self):
        gap = Gap(1, "local", Balance(5, 3, 2), 2)
        self.assertTrue(gap.mixed)
        self.assertEqual(gap.coverage, "partial")
        self.assertEqual(replace(gap, available=3).coverage, "reachable")
        _, f, _ = scenario("mixed")
        self.assertTrue(all(g.mixed for g in f.gaps(1)))

    def test_reversed_rejected(self):
        s, f, measure = scenario("reversed")
        revs, _ = trial(f, "directed", 5100, measure)
        self.assertEqual(outcome(revs[1].decision[1]), "rejected")
        self.assertEqual(revs[1].active, (0,))
        self.assertEqual(revs[1].decision[1].witness.spoiled, 8)

    def test_false_admission_and_low_support_are_separate(self):
        prepared = self.f._prepare_test(self.s.world, self.test)
        truth = self.s.truth["C"]
        for y, state in ((truth, "confirmed"), (1-truth, "false")):
            result = audit(self.f, prepared, y, (0, 1))
            self.assertEqual(result[state], 1)
            self.assertEqual(result["harmful"], int(state == "false"))
        base, masks = prepared
        result = audit(self.f, (base[:7], [m[:7] for m in masks]), truth[:7], (0, 1))
        self.assertEqual(result["uncertain"], 1)
        self.assertEqual(result["false"], 0)

    def test_diff_and_rollback(self):
        f, s = self.f, self.s
        a, b = self.revs[:2]
        old = f.predict(s.world, self.test, a)[0]
        split = f.compare(s.world, self.test, a, b)
        merge = f.compare(s.world, self.test, b, a)
        self.assertEqual(split["events"], [(1, "split")])
        self.assertEqual(merge["events"], [(1, "merge")])
        self.assertEqual(len(split["changed"]), 12)
        self.assertEqual(merge["changed"], [(k, v, u, b, a) for k, u, v, a, b in split["changed"]])
        np.testing.assert_array_equal(f.predict(s.world, self.test, a)[0], old)
        np.testing.assert_array_equal(f.predict(s.world, self.test, b)[0], s.truth["C"])

    def test_root_guard_preserves_evidence(self):
        f = self.f
        self.assertEqual(f.guard_roots(self.revs[1]).applied, self.revs[1])
        # A nonrepresentative stream can overturn the whole root.
        flip = [(0, int(j), 0) for j in np.flatnonzero(f.sources[0].blind[1][0])[:40]]
        alternative = f.review(flip)
        result = f.guard_roots(alternative)
        self.assertEqual(result.roots, "removed")
        self.assertEqual(result.proposed.measurements, tuple(flip))
        self.assertEqual(result.applied, f.initial)
        diff = f.compare(self.s.world, self.test, alternative, f.initial)
        self.assertIn((0, "expand"), diff["events"])
        with self.assertRaises(ValueError):
            f.guard_roots(replace(alternative, plan="wrong"))

    def test_invalid_budget_unsolicited_and_stale_answers(self):
        for budget in (-1, 321, True):
            with self.assertRaises(ValueError):
                Search(self.f, "random", budget, 0)
        t = Search(self.f, "random", 1, 5100)
        q = t.ask()
        self.assertIs(q, t.ask())
        for bad, label in ((None, "no"), (replace(q, step=42), "no"), (q, "missing")):
            with self.assertRaises(ValueError):
                t.observe(bad, label)
        t.observe(q, "no")
        self.assertIsNone(t.ask())
        with self.assertRaises(ValueError):
            t.observe(q, "no")
        with self.assertRaises(ValueError):
            prompt(t)

    def test_duplicate_or_invalid_measurement(self):
        for samples in ([(0, 4, 0), (0, 4, 1)], [(1, -1, 0)], [(1, 2, True)],
                        [(2, 0, 1)], [(0, 1, 2)]):
            with self.assertRaises(ValueError):
                self.f.review(samples)

    def test_unissued_wrong_scope_modified_or_reused_audit(self):
        with self.assertRaises(ValueError):
            self.f.predict(self.s.world, self.test, replace(self.revs[1], measurements=()))
        for p in (replace(self.test, records=()), self.f.sources[0].pool, self.f.sources[1].pool,
                  self.s.destinations["C"][0]):
            with self.assertRaises(ValueError):
                self.f.predict(self.s.world, p, self.revs[1])

    def test_reused_and_modified_sources(self):
        a, b = self.f.sources
        with self.assertRaises(ValueError):
            Frontier(a, a)
        for p in (replace(a.pool, labels=(0,)), replace(a.pool, records=()), b.pool):
            with self.assertRaises(ValueError):
                Source(self.f.book, self.s.world, self.s.witness, p)
        with self.assertRaises(ValueError):
            Source(self.f.book, self.s.world, self.s.train, a.pool)

    def test_frozen_search_inputs(self):
        src = self.f.sources[0]
        for x in (src.patterns, src.group, src.blind[0], src.dev[2],
                  self.f.targets[1][0], src.changes(1, (0, 1))[2]):
            with self.assertRaises(ValueError):
                x.flat[0] = 1

    def test_history_roundtrip(self):
        previous = self.revs[2]
        replay = self.f.review(json.loads(json.dumps(previous.measurements)))
        self.assertEqual(previous, replay)
        self.assertEqual(previous.key, replay.key)

    def test_blind_cases_and_reproducibility(self):
        for src in self.f.sources:
            self.assertFalse(src.pool.labels)
            self.assertTrue(all(not self.s.world.lookup(q.scope, q.subject, "response")
                                for q in src.pool.queries))
        for policy in Search.policies:
            t = Search(self.f, policy, 320, 5111)
            while (q := t.ask()) is not None:
                t.observe(q, "yes")
            self.assertEqual(len({(side, j) for side, j, _ in t.history}), 320)
            self.assertEqual(t.history[0][:2], (Search(self.f, policy, 1, 5111).ask().side,
                                                Search(self.f, policy, 1, 5111).ask().row))


class Distillation(unittest.TestCase):
    def setUp(self):
        self.s, f, _ = scenario()
        self.search = Search(f, "directed", 8, 5100)
        self.q = prompt(self.search)
        self.teachers = [Teacher(k, "v1", "fixture", groups) for k, groups in
                         (("A", ("a",)), ("B", ("a", "b")), ("C", ("b",)), ("D", ("d",)))]
        self.batch = Exchange([self.q], self.teachers)

    def reply(self, i, value):
        t = self.teachers[i]
        packet = json.loads(self.batch.export(t))
        packet["answers"][self.q.key] = value
        self.batch.collect(t, json.dumps(packet))

    def test_blind_prompt(self):
        self.assertEqual(self.q, prompt(self.search))
        self.assertEqual(self.q.choices, ("no", "yes"))
        self.assertEqual(set(vars(self.q)), {"key", "scope", "relation", "inputs",
                                              "choices", "question"})
        self.assertNotIn("yes", self.q.question)
        self.assertNotIn("no", self.q.question)

    def test_transitive_lineage_and_conflict(self):
        self.reply(2, "yes")
        self.reply(0, "yes")
        self.assertEqual(self.batch.status(self.q.key)["groups"], 1)
        self.reply(1, None)
        self.reply(3, "no")
        self.assertEqual(self.batch.status(self.q.key),
                         dict(groups=2, state="conflict", answers=["no", "yes"], pending=0))
        self.assertEqual(len(self.batch.candidates), 4)
        self.assertFalse(self.search.history)
        self.assertEqual(self.search.revision(), self.search.frontier.initial)

    def test_multiple_questions_and_abstention(self):
        q2 = prompt(Search(self.search.frontier, "entropy", 1, 5100))
        t = self.teachers[0]
        b = Exchange([self.q, q2], [t])
        payload = json.loads(b.export(t))
        payload["answers"][q2.key] = "yes"
        b.collect(t, json.dumps(payload))
        self.assertEqual(b.status(self.q.key)["state"], "unknown")
        self.assertEqual(b.status(q2.key)["state"], "candidate")

    def test_bad_reply_is_atomic(self):
        t = self.teachers[0]
        for key in ("source", "questions", "batch", "answers", "extra"):
            data = json.loads(self.batch.export(t))
            data[key] = {}
            with self.assertRaises(ValueError):
                self.batch.collect(t, json.dumps(data))
        with self.assertRaises(ValueError):
            self.reply(0, "invalid")
        with self.assertRaises(ValueError):
            self.batch.collect(t, '{"schema":1,"schema":2}')
        self.assertFalse(self.batch.candidates)
        self.reply(0, "yes")
        with self.assertRaises(ValueError):
            self.reply(0, "yes")

    def test_provenance_required(self):
        with self.assertRaises(ValueError):
            Teacher("x", "1", "fixture", ())
        with self.assertRaises(ValueError):
            Exchange([self.q], [*self.teachers, self.teachers[0]])
        with self.assertRaises(ValueError):
            self.batch.export(replace(self.teachers[0], release="latest"))

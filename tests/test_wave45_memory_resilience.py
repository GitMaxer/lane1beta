"""Pure control tests: queue receipt coverage is not semantic memory."""
import copy
import random
import unittest

from test_wave44_memory_consolidation import entry
from test_wave43_self_education import corpus_fixture
from ziwago.scco.replay_balance import event_identity
from ziwago.scco.replay_resilience import plan_admission, queue_coverage, resilient_order
from tools.probes.memory_consolidation import RESILIENCE_ARMS, RetentionCase, retention_screen
from tools.probes.memory_resilience import prepare_pressure


def admitted(queue, item, capacity):
    keep, report = plan_admission(queue, item, capacity)
    pool = [*queue, item]
    return [pool[i] for i in keep], report


class AdmissionTests(unittest.TestCase):
    def test_long_event_cannot_evict_rare_events_if_capacity_sufficient(self):
        arrivals = [entry("rare1", 1.), entry("rare2", 2.)] + [
            entry("long", 50.+i, offset=i) for i in range(12)]
        fifo = protected = []
        rejected = 0
        for item in arrivals:
            fifo = [*fifo, item][-3:]
            protected, report = admitted(protected, item, 3)
            rejected += not report["incoming_admitted"]
        self.assertEqual(queue_coverage(fifo)["distinct_events"], 1)
        self.assertEqual(queue_coverage(protected)["distinct_events"], 3)
        self.assertEqual({event_identity(e) for e in protected}, {"rare1", "rare2", "long"})
        self.assertEqual(protected[-1]["priority"], 61.)
        self.assertEqual(rejected, 0)  # each higher priority replaces an older sibling

    def test_reject_weak_sibling_without_evicting_anything(self):
        q = [entry("a", 9.), entry("b", 1.), entry("c", 1.)]
        before = copy.deepcopy(q)
        keep, r = plan_admission(q, entry("a", 5.), 3)
        self.assertEqual(keep, [0, 1, 2])
        self.assertFalse(r["incoming_admitted"])
        self.assertEqual(r["evicted_existing"], 0)
        self.assertEqual(r["lost_preexisting_events"], 0)
        self.assertEqual(q, before)

    def test_rank_per_event_then_priority_newest_stable_order(self):
        q = [entry("a", 10.), entry("a", 8.), entry("b", 2.), entry("b", 2., 4)]
        keep, r = plan_admission(q, entry("c", 1.), 4)
        self.assertEqual(keep, [0, 1, 3, 4])
        self.assertEqual(r["distinct_events_after"], 3)
        keep, r = plan_admission(q[:1] + [entry("b", 2.)], entry("c", 1.), 2)
        self.assertEqual(keep, [0, 1])
        self.assertEqual(r["unrepresented_pool_events"], 1)
        self.assertFalse(r["incoming_admitted"])

    def test_legacy_relegated_only_on_overflow_and_fifo_if_all_legacy(self):
        q = [{"priority": 999.}, entry("a", 1.)]
        keep, r = plan_admission(q, entry("b", .1), 3)
        self.assertEqual(keep, [0, 1, 2])
        keep, r = plan_admission(q, entry("b", .1), 2)
        self.assertEqual(keep, [1, 2])
        self.assertEqual(r["evicted_legacy"], 1)
        keep, _ = plan_admission([{"priority": 100.}, {"priority": 20.}], {"priority": 0.}, 2)
        self.assertEqual(keep, [1, 2])

    def test_exact_capacity_shrink_and_admission_accounting_randomized(self):
        rng = random.Random(45)
        for _ in range(400):
            q = [entry(rng.choice("abcde"), rng.randrange(10)) if rng.randrange(4)
                 else {"priority": rng.randrange(10)} for _ in range(rng.randrange(16))]
            item = entry(rng.choice("abcde"), rng.randrange(10))
            capacity = rng.randrange(1, 12)
            pool = [*q, item]
            keep, report = plan_admission(q, item, capacity)
            self.assertEqual(keep, sorted(set(keep)))
            self.assertEqual(len(keep), min(capacity, len(pool)))
            self.assertEqual(report["evicted_existing"], len(q) - sum(i < len(q) for i in keep))
            expected = min(capacity, queue_coverage(pool)["distinct_events"])
            self.assertEqual(report["distinct_events_after"], expected)

    def test_invalid_priorities_and_capacity_fail_without_mutation(self):
        q = [entry("a", 1.)]
        for p in (True, float("nan"), -1., 10**400):
            with self.assertRaises(ValueError):
                plan_admission(q, entry("b", p), 1)
        for n in (False, 0, -1):
            with self.assertRaises(ValueError):
                plan_admission(q, entry("b"), n)
        self.assertEqual(q, [entry("a", 1.)])

    def test_one_scan_cooldown_does_not_change_quota_or_priority(self):
        q = [entry("a", 9.), entry("a", 8.), entry("b", 1.)]
        before = copy.deepcopy(q)
        order, report = resilient_order(q, {}, "a")
        self.assertEqual(order, [2])
        self.assertEqual(report["retry_deferred_records"], 2)
        self.assertEqual(resilient_order(q, {})[0], [0, 1, 2])
        self.assertEqual(resilient_order(q, {"b": 2}, "a")[0], [])
        self.assertEqual(q, before)
        with self.assertRaises(ValueError):
            resilient_order(q, {}, 1)


class PressureTests(unittest.TestCase):
    def test_pressure_plan_train_only_pinned_and_ordered(self):
        corpus = corpus_fixture()
        sha = corpus.manifest["records_sha256"]
        train = corpus.shard("train")
        ids = [train[0].key, train[1].key]
        plan = prepare_pressure(corpus, ids, expected_corpus_sha256=sha)
        reverse = prepare_pressure(corpus, ids[::-1], expected_corpus_sha256=sha)
        self.assertEqual([p.key for p in plan.pairs], ids)
        self.assertNotEqual(plan.sha256, reverse.sha256)
        self.assertEqual(plan.pairs[0].prompt_ids, train[0].raw.prompt_ids)
        with self.assertRaises(ValueError):
            prepare_pressure(corpus, [ids[0], corpus.shard("dev")[0].key], expected_corpus_sha256=sha)
        with self.assertRaises(ValueError):
            prepare_pressure(corpus, ids, expected_corpus_sha256="b"*64)
        with self.assertRaises(ValueError):
            prepare_pressure(corpus, ids, expected_corpus_sha256=sha, max_positions=1)

    def test_resilient_retention_never_hides_single_loss_or_missing_arm(self):
        cases = (RetentionCase("a", "f1", "One", ("X",)),
                 RetentionCase("b", "f2", "Two", ("Y",)))
        base = {"a": "correct", "b": "correct"}
        arms = {a: dict(base) for a in RESILIENCE_ARMS}
        report = retention_screen(cases, base, arms, candidate_arm="resilient")
        self.assertEqual(report["status"], "NO_OBSERVED_RESILIENT_FORGETTING")
        self.assertFalse(report["release_permitted"])
        arms["resilient"]["b"] = "incorrect"
        self.assertEqual(retention_screen(cases, base, arms, candidate_arm="resilient")["status"],
                         "RETENTION_REGRESSION")
        del arms["balanced"]
        with self.assertRaises(ValueError):
            retention_screen(cases, base, arms, candidate_arm="resilient")


if __name__ == "__main__":
    unittest.main()

"""Pure Wave46 contracts; generated fixtures do not establish learned recall."""
import copy
import random
import unittest

from test_wave44_memory_consolidation import entry
from ziwago.scco.replay_homeostasis import plan_scan
from tools.probes.memory_consolidation import HOMEOSTASIS_ARMS, RetentionCase
from tools.probes.memory_homeostasis import natural_cycle, screen_cycles, summarize_acquisition


def plan(queue, capacity=4, atp=(.95,), ado=(0.,), elapsed=160):
    return plan_scan(queue, capacity, atp, ado, .2, 40, elapsed)


class GovernorTests(unittest.TestCase):
    def test_pressure_controls_cadence_without_mutation(self):
        full = [entry(c) for c in "abcd"]
        sparse = full[:1]
        duplicate = [entry("a", i+1) for i in range(4)]
        before = copy.deepcopy(full)
        self.assertEqual(plan(full, elapsed=40).interval_ms, 40)
        self.assertTrue(plan(full, elapsed=40).permitted)
        self.assertEqual(plan(sparse, elapsed=40).reason, "cadence_hold")
        self.assertEqual(plan(sparse, elapsed=80).interval_ms, 80)
        self.assertTrue(plan(sparse, elapsed=80).permitted)
        self.assertEqual(plan(duplicate).interval_ms, 80)
        self.assertEqual(plan(sparse, capacity=8).interval_ms, 160)
        self.assertEqual(full, before)

    def test_weakest_paired_zone_not_independent_extrema(self):
        q = [entry(c) for c in "abcd"]
        r = plan(q, atp=(.4, .9), ado=(0., .35))
        self.assertAlmostEqual(r.release_min, .4)
        self.assertEqual(r.interval_ms, 80)
        self.assertTrue(r.permitted)
        blocked = plan(q, atp=(.4, .9), ado=(.35, 0.))
        self.assertEqual(blocked.reason, "energy_hold")
        self.assertEqual(blocked.release_min, .2)
        self.assertFalse(plan(q, atp=(.1,), elapsed=100000).permitted)

    def test_legacy_or_empty_never_earns_replay(self):
        for q in ([], [{"priority": 999.}] * 4):
            self.assertEqual(plan(q).reason, "no_addressed_receipts")
            self.assertFalse(plan(q).permitted)
        self.assertEqual(plan([entry("a")] + [{"priority": 999.}]*7, capacity=8).interval_ms, 160)

    def test_invalid_measurements_and_clocks_fail_closed(self):
        q = [entry("a")]
        for atp, ado in (((), ()), ((.5,), ()), ((float("nan"),), (0.,)),
                         ((True,), (0.,)), ((-1.,), (0.,)), ((.5,), (1.01,))):
            with self.assertRaises(ValueError):
                plan(q, atp=atp, ado=ado)
        for capacity in (0, True):
            with self.assertRaises(ValueError):
                plan(q, capacity=capacity)
        for elapsed in (float("inf"), True, float("nan")):
            with self.assertRaises(ValueError):
                plan(q, elapsed=elapsed)
        self.assertFalse(plan(q, elapsed=-1).permitted)

    def test_monotonic_bounded_stride_across_randomized_inputs(self):
        rng = random.Random(46)
        q = [entry(c) for c in "abcdefgh"]
        for _ in range(512):
            e, a = rng.random(), rng.random()
            lo = plan(q, capacity=8, atp=(e,), ado=(a,))
            hi = plan(q, capacity=8, atp=((e+1)/2,), ado=(a/2,))
            self.assertLessEqual(hi.interval_ms, lo.interval_ms)
            if lo.permitted:
                self.assertTrue(hi.permitted)
            self.assertIn(lo.interval_ms, (40, 80, 160))
            self.assertGreaterEqual(hi.release_min, lo.release_min)


def transitions():
    return [dict(event="transition", **{"from": a, "to": b}, provenance=p, time_ms=t)
            for a, b, p, t in (("awake", "nrem", "requested", 0.),
                               ("nrem", "rem", "natural", 3.),
                               ("rem", "awake", "natural", 5.))]


def comparison():
    cases = (RetentionCase("a", "f1", "A", ("X",)),
             RetentionCase("b", "f2", "B", ("Y",)))
    correct = {k: {"status": "correct"} for k in ("a", "b")}
    arms = {}
    for a in HOMEOSTASIS_ARMS:
        attempts = 0 if a == "no_replay" else 1
        audit = {"events": attempts, "consumed_without_transfer": 0,
                 "changes_outside_cue": 0, "sum_error_max": 0.}
        rows = [dict(cycle=i+1, natural_cycle=True, physical_ticks=8,
                     replay_attempts=attempts, audit=copy.deepcopy(audit),
                     recall=copy.deepcopy(correct), balance={"positive_captures": attempts},
                     qualification={"scans": attempts},
                     homeostasis={"checks": 2, "reasons": {"scan": 1, "cadence_hold": 1}}
                     if a == "homeostatic" else {}) for i in range(2)]
        arms[a] = {"cycles": rows}
    return cases, correct, arms


class CycleTests(unittest.TestCase):
    def test_natural_phases_not_forced_or_skipped(self):
        ticks = {"nrem": 2, "rem": 2, "awake": 3}
        self.assertTrue(natural_cycle(transitions(), ticks, "awake"))
        bad = transitions()
        bad[-1]["provenance"] = "requested"
        self.assertFalse(natural_cycle(bad, ticks, "awake"))
        self.assertFalse(natural_cycle(transitions()[::2], ticks, "awake"))
        self.assertFalse(natural_cycle(transitions(), {"nrem": 4, "awake": 3}, "awake"))
        self.assertFalse(natural_cycle(transitions(), ticks, "nrem"))
        self.assertFalse(natural_cycle(transitions()+transitions(), ticks, "awake"))

    def test_each_cycle_retention_not_only_final(self):
        cases, base, arms = comparison()
        result = screen_cycles(cases, base, arms, 2)
        self.assertEqual(result["status"], "NO_OBSERVED_HOMEOSTATIC_FORGETTING")
        self.assertFalse(result["release_permitted"])
        arms["homeostatic"]["cycles"][0]["recall"]["a"]["status"] = "incorrect"
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"], "RETENTION_REGRESSION")
        self.assertEqual(arms["homeostatic"]["cycles"][1]["recall"]["a"]["status"], "correct")

    def test_incomplete_or_unmatched_cycles_do_not_pass(self):
        cases, base, arms = comparison()
        arms["resilient"]["cycles"].pop()
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"],
                         "INCONCLUSIVE_INCOMPLETE_NATURAL_CYCLES")
        arms["resilient"]["cycles"][0]["physical_ticks"] = 7
        with self.assertRaises(ValueError):
            screen_cycles(cases, base, arms, 2)

    def test_no_intervention_missing_audit_or_missing_recall_never_pass(self):
        cases, base, arms = comparison()
        for row in arms["homeostatic"]["cycles"]:
            row["homeostasis"] = {"checks": 2, "reasons": {"scan": 1, "no_addressed_receipts": 1}}
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"],
                         "INCONCLUSIVE_NO_HOMEOSTATIC_INTERVENTION")
        arms["homeostatic"]["cycles"][0]["recall"]["a"]["status"] = "unavailable"
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"], "INCONCLUSIVE_MISSING_RECALL")
        arms["homeostatic"]["cycles"][1]["audit"] = {}
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"], "INVALID_TRANSFER_AUDIT")

    def test_missing_controls_and_accounting_detected(self):
        cases, base, arms = comparison()
        arms["homeostatic"]["cycles"][0]["qualification"]["scans"] = 0
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"], "INVALID_HOMEOSTASIS_ACCOUNTING")
        arms["no_replay"]["cycles"][0]["replay_attempts"] = 1
        self.assertEqual(screen_cycles(cases, base, arms, 2)["status"], "INVALID_REPLAY_CONTROL")

    def test_acquisition_not_unavailable_or_generalization(self):
        status = lambda x: {"status": x}
        baseline = {"old": status("correct"), "new": status("incorrect"), "unknown": status("unavailable")}
        after = {k: status("correct") for k in baseline}
        arms = {a: {"train_recall_after_pressure": after,
                    "cycles": [{"cycle": 1, "train_recall": after},
                               {"cycle": 2, "train_recall": {**after, "new": status("unavailable")}}]}
                for a in HOMEOSTASIS_ARMS}
        r = summarize_acquisition(baseline, arms)["homeostatic"]
        self.assertEqual(r["acquired_after_pressure"], ["new"])
        self.assertEqual(r["cycles"][0]["acquired_then_retained"], ["new"])
        self.assertEqual(r["cycles"][1]["acquired_but_unavailable"], ["new"])


if __name__ == "__main__":
    unittest.main()

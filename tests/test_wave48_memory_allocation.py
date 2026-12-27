"""Pure allocation and post-decode diagnostic contracts, not native evidence."""
import copy
import random
import unittest

from test_wave44_memory_consolidation import entry
from test_wave47_memory_stress import observation_fixture
from tools.probes.eos_diagnostics import diagnose_eos
from tools.probes.memory_stress import stress_profile, stress_status
from ziwago.scco.replay_allocation import awake_epoch, plan_allocation, allocation_coverage
from ziwago.scco.replay_balance import event_identity
from ziwago.scco.replay_resilience import plan_admission, queue_coverage


def stamped(event, priority=1., epoch=10.):
    return {**entry(event, priority), "allocation_awake_epoch": epoch}


class AllocationTests(unittest.TestCase):
    def test_both_priority_extremes(self):
        for old, new in ((100., 1.), (1., 100.)):
            q = [stamped("old-a", old, -1), stamped("old-b", old, -1)]
            for name in ("new-a", "new-b"):
                item = stamped(name, new)
                keep, report = plan_allocation(q, item, 2, 10.)
                q = [([*q, item])[i] for i in keep]
                self.assertEqual(report["allocation"]["fresh_kept"], 1)
                self.assertEqual(report["allocation"]["carried_kept"], 1)
            self.assertEqual({event_identity(e) for e in q}, {"old-b", "new-b"})
        q = [stamped("a", 9., -1), stamped("b", 8., -1)]
        self.assertEqual(plan_admission(q, stamped("c", 1.), 2)[0], [0, 1])

    def test_proportional_share_and_demand_limits(self):
        q = [stamped(str(i), 1., -1) for i in range(4)]
        q += [stamped(str(i), 2.) for i in range(4, 8)]
        r = plan_allocation(q, stamped("8"), 8, 10.)[1]["allocation"]
        self.assertEqual((r["fresh_quota"], r["fresh_kept"], r["carried_kept"]), (5, 5, 3))
        q = [stamped(str(i), 1., -1) for i in range(8)]
        r = plan_allocation(q, stamped("new"), 8, 10.)[1]["allocation"]
        self.assertEqual((r["fresh_kept"], r["carried_kept"]), (1, 7))

    def test_mixed_event_preserves_fresh_identity_and_legacy_unknown(self):
        q = [entry("other", 100.), stamped("mixed", 100., -1)]
        incoming = stamped("mixed", 1.)
        keep, r = plan_allocation(q, incoming, 2, 10.)
        self.assertEqual(keep, [0, 2])
        self.assertEqual(allocation_coverage([q[0], incoming], 10.),
                         {"awake_epoch": 10., "fresh_events": 1, "carried_events": 1})
        self.assertFalse(r["allocation"]["reservation_applied"])

    def test_capacity_one_reports_impossibility(self):
        keep, r = plan_allocation([stamped("old", 9., -1)], stamped("new"), 1, 10.)
        self.assertEqual(keep, [0])
        self.assertTrue(r["allocation"]["both_cohorts_infeasible"])

    def test_wake_timestamp_not_list_index(self):
        wake = {"event": "transition", "from": "rem", "to": "awake", "time_ms": 10.}
        history = [{"event": "request", "to": "awake"}] * 40 + [wake]
        self.assertEqual(awake_epoch(history), awake_epoch(history[-2:]))
        self.assertEqual(awake_epoch(history[:-1]), -1)
        self.assertEqual(awake_epoch(history + [{**wake, "time_ms": 50.}]), 50.)

    def test_invalid_inputs(self):
        for epoch in (True, float("nan"), -2., 11., 10**400):
            q = [stamped("old", 1., epoch)]
            with self.assertRaises(ValueError):
                plan_allocation(q, stamped("new"), 2, 10.)
        with self.assertRaises(ValueError):
            plan_allocation([], entry("new"), 2, 10.)
        with self.assertRaises(ValueError):
            plan_allocation([], stamped("new", float("inf")), 2, 10.)

    def test_randomized_conservation_and_determinism(self):
        rng = random.Random(48)
        for _ in range(600):
            q = [stamped(rng.choice("abcdef"), rng.randrange(10), rng.choice((-1, 5., 10.)))
                 if rng.randrange(4) else {"priority": rng.randrange(10)}
                 for _ in range(rng.randrange(16))]
            item = stamped(rng.choice("abcdef"), rng.randrange(10))
            capacity = rng.randrange(1, 12)
            pool = [*q, item]
            before = copy.deepcopy(pool)
            keep, report = plan_allocation(q, item, capacity, 10.)
            self.assertEqual((keep, report), plan_allocation(q, item, capacity, 10.))
            self.assertEqual(pool, before)
            self.assertEqual(keep, sorted(set(keep)))
            self.assertEqual(len(keep), min(capacity, len(pool)))
            self.assertEqual(report["evicted_existing"], len(q) - sum(i < len(q) for i in keep))
            self.assertEqual(report["distinct_events_after"],
                             min(capacity, queue_coverage(pool)["distinct_events"]))
            a = report["allocation"]
            actual = allocation_coverage([pool[i] for i in keep], 10.)
            self.assertEqual((actual["fresh_events"], actual["carried_events"]),
                             (a["fresh_kept"], a["carried_kept"]))
            if capacity >= 2 and a["fresh_candidates"] and a["carried_candidates"]:
                self.assertGreater(a["fresh_kept"], 0)
                self.assertGreater(a["carried_kept"], 0)


class DiagnosticTests(unittest.TestCase):
    def test_eos_reasons_distinct(self):
        out = {"main_beam_entered": True, "generation_route": "beam_decoder",
               "generation_finish_reason": "learned_eos", "eos_selected": True,
               "selected_surface_token_ids": [], "selected_decoder_decision_token_ids": [0]}
        cases = (({}, "premature_eos_empty"), ({"main_beam_entered": False}, "no_native_beam"),
                 ({"generation_finish_reason": "no_mesh_event"}, "no_mesh_event"),
                 ({"generation_finish_reason": "empty_distribution"}, "empty_distribution"),
                 ({"eos_selected": False}, "unverified_eos_commitment"),
                 ({"selected_surface_token_ids": [1]}, "early_eos_shorter_than_all_accepted"),
                 ({"selected_surface_token_ids": [1, 2]}, "valid_eos_correct"),
                 ({"selected_surface_token_ids": [2, 1]}, "committed_eos_nonmatching"))
        for change, expected in cases:
            self.assertEqual(diagnose_eos({**out, **change}, ((1, 2),), 0, 1)["classification"], expected)
        self.assertEqual(diagnose_eos(out, ((1, 2),), 0, 0)["classification"], "no_physical_ticks")

    def test_six_arm_screen_uses_allocated_candidate(self):
        plan, cases, base, train, arms = observation_fixture()
        arms["allocated"] = copy.deepcopy(arms["homeostatic"])
        arms["allocated"]["cycles"][0]["protected_after_pressure"]["old"]["status"] = "incorrect"
        p = stress_profile(plan, cases, base, train, arms, candidate_arm="allocated")
        self.assertEqual(p["stage_matches"][0]["observed_arms"], 6)
        self.assertEqual(stress_status({"status": "NO_OBSERVED_ALLOCATED_FORGETTING",
                                       "matched_natural_cycles": True}, p, candidate_arm="allocated"),
                         "RETENTION_REGRESSION_OBSERVED")

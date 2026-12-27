"""Pure Wave44–48 queue receipt and EOS diagnostics. No native learning claim."""
import copy
import random
import unittest

from tools.probes.eos_diagnostics import diagnose_eos
from ziwago.scco.replay_allocation import awake_epoch, plan_allocation, allocation_coverage
from ziwago.scco.replay_balance import balanced_order, event_identity, nrem_bout_marker
from ziwago.scco.replay_resilience import plan_admission, queue_coverage, resilient_order
from ziwago.scco.replay_homeostasis import plan_scan


def entry(event, priority=1., offset=0):
    return {"priority": priority, "learning_receipt": {
        "event_id": event, "pair_id": "pair", "loss_status": "scored", "loss": 1.,
        "target_position": 0, "target_token_id": 7, "prefix_ids": [],
        "window_offset": offset, "event_position": offset,
    }}


class BalanceTests(unittest.TestCase):
    def test_round_robin_priority_and_quota_without_mutation(self):
        q = [entry("a", 9.), entry("a", 8., 4), entry("b", 1.), entry("b", 1., 5),
             {"priority": 99.}]
        before = copy.deepcopy(q)
        self.assertEqual(balanced_order(q, {})[0], [0, 1, 2, 3])
        self.assertEqual(balanced_order(q, {"a": 1})[0], [2, 3, 0, 1])
        order, counts = balanced_order(q, {"a": 2})
        self.assertEqual(order, [2, 3])
        self.assertEqual(counts, {"eligible_records": 2, "legacy_or_invalid_receipts": 1,
                                  "quota_deferred_records": 2})
        self.assertEqual(q, before)

    def test_invalid_receipts_never_manufacture_identity(self):
        for mutation in ({"event_position": 8}, {"loss": float("nan")}, {"pair_id": ""},
                         {"prefix_ids": [2]}, {"loss_status": "eventless"}, {"target_token_id": True}):
            e = entry("a")
            e["learning_receipt"].update(mutation)
            self.assertIsNone(event_identity(e))
            self.assertEqual(balanced_order([e], {})[0], [])
        self.assertEqual(event_identity(entry("whole-event", offset=91)), "whole-event")

    def test_invalid_priorities_and_counters(self):
        for priority in (float("nan"), -1, True):
            with self.assertRaises(ValueError):
                balanced_order([entry("a", priority)], {})
        for counts in ({"a": -1}, {"a": 3}, {"a": True}, {"": 1}):
            with self.assertRaises(ValueError):
                balanced_order([entry("a")], counts)

    def test_request_in_same_bout_does_not_reset(self):
        phases = [{"event": "transition", "from": "awake", "to": "nrem"},
                  {"event": "sleep_request", "from": "nrem", "to": "nrem"}]
        self.assertEqual(nrem_bout_marker(phases), 0)
        phases += [{"event": "transition", "from": "nrem", "to": "rem"},
                   {"event": "transition", "from": "rem", "to": "nrem"}]
        self.assertEqual(nrem_bout_marker(phases), 3)
        self.assertIsNone(nrem_bout_marker([]))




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



def output_for(ids, finish="learned_eos", *, eventful=True):
    decisions = ids + [0] if finish == "learned_eos" else list(ids)
    trace = [{"mesh_event_available": True, "decision": {"committed": True,
               "selected_token_id": token, "status": "selected_by_search",
               "branch_token_ids": decisions[:i+1], "surface_token_ids": [] if token == 0 else [token]}}
             for i, token in enumerate(decisions)]
    if finish in ("no_mesh_event", "empty_distribution", "invalid_logits_shape", "non_finite_logits"):
        trace.append({"mesh_event_available": eventful and finish != "no_mesh_event",
                      "decision": {"committed": False, "selected_token_id": None, "status": finish,
                                   "branch_token_ids": list(decisions), "surface_token_ids": []}})
    return {"main_beam_entered": True, "generation_route": "beam_decoder",
            "generation_finish_reason": finish, "eos_selected": finish == "learned_eos",
            "stopped_by_learned_eos": finish == "learned_eos", "segment_finish_reasons": [finish],
            "generated_tokens_count": len(ids),
            "selected_surface_token_ids": list(ids), "selected_decoder_decision_token_ids": decisions,
            "token_evidence_trace": trace}


class EosTests(unittest.TestCase):
    def diagnose(self, out, ticks=1):
        before = copy.deepcopy(out)
        result = diagnose_eos(out, ((1, 2),), 0, ticks)
        self.assertEqual(out, before)
        self.assertFalse(result["independently_observed"])
        return result

    def test_terminal_categories_and_commitment(self):
        for ids, finish, expected, is_eos in (
                ([], "learned_eos", "premature_eos_empty", True),
                ([1], "learned_eos", "early_eos_shorter_than_all_accepted", True),
                ([1, 2], "learned_eos", "valid_eos_correct", True),
                ([2, 1], "learned_eos", "committed_eos_nonmatching", True),
                ([1, 2, 3], "learned_eos", "committed_eos_nonmatching", True),
                ([], "no_mesh_event", "no_mesh_event", False),
                ([1], "no_mesh_event", "no_mesh_event", False),
                ([], "empty_distribution", "empty_distribution", False),
                ([1, 2], "token_budget", "non_eos_termination", False),
                ([], "invalid_logits_shape", "invalid_logits_shape", False),
                ([], "non_finite_logits", "non_finite_logits", False)):
            with self.subTest(ids=ids, finish=finish):
                r = self.diagnose(output_for(ids, finish))
                self.assertEqual(r["classification"], expected)
                self.assertIs(r["committed_native_eos"], is_eos)
        self.assertEqual(self.diagnose(output_for([], "empty_distribution", eventful=False))["classification"],
                         "empty_distribution")

    def test_mutated_surface_or_ledger_must_not_earn_eos(self):
        out = output_for([1, 2])
        for change in (
                {"selected_surface_token_ids": [1, 3]},
                {"selected_surface_token_ids": [1, 2, 0]},
                {"selected_decoder_decision_token_ids": [0, 1, 2]},
                {"selected_decoder_decision_token_ids": [1, 2, 0, 0]},
                {"selected_decoder_decision_token_ids": [True, 2, 0]},
                {"selected_decoder_decision_token_ids": [1, 2, 0.]},
                {"token_evidence_trace": []},
                {"segment_finish_reasons": ["learned_eos", "learned_eos"]},
                {"stopped_by_learned_eos": False}, {"generated_tokens_count": True},
                {"token_evidence_trace": [*out["token_evidence_trace"][:-1],
                   {**out["token_evidence_trace"][-1], "decision": {**out["token_evidence_trace"][-1]["decision"],
                       "branch_token_ids": [1, 2, 1]}}]},
                {"token_evidence_trace": out["token_evidence_trace"][:-1]},
                {"token_evidence_trace": [*out["token_evidence_trace"], out["token_evidence_trace"][-1]]},
                {"token_evidence_trace": [*out["token_evidence_trace"][:-1],
                                          {**out["token_evidence_trace"][-1], "mesh_event_available": False}]},
                {"eos_selected": False}, {"eos_selected": 1},
                {"generation_finish_reason": "no_mesh_event"}, {"generation_finish_reason": "empty_distribution"},
                {"generation_route": "episodic_memory_recall"}, {"main_beam_entered": 1}):
            with self.subTest(change=change):
                r = self.diagnose({**out, **change})
                self.assertFalse(r["committed_native_eos"])
                self.assertNotEqual(r["classification"], "valid_eos_correct")
        self.assertEqual(self.diagnose(out, 0)["classification"], "no_physical_ticks")

    def test_invalid_targets_ticks_and_bool_eos(self):
        out = output_for([1, 2])
        for target in ([], [()], [[1, 0]], [[True]], [[-1]], [[2.]], ["1"]):
            with self.assertRaises(ValueError):
                diagnose_eos(out, target, 0, 1)
        for eos, ticks in ((True, 1), (-1, 1), (0, True), (0, -1), (0, .5)):
            with self.assertRaises(ValueError):
                diagnose_eos(out, [[1]], eos, ticks)

    def test_empty_control_requires_uncommitted_terminal_ledger(self):
        fake = output_for([], "no_mesh_event")
        fake["token_evidence_trace"][-1]["decision"]["status"] = "empty_distribution"
        self.assertEqual(self.diagnose(fake)["classification"], "unavailable_invalid_receipt")
        fake = output_for([1, 2], "token_budget")
        fake["token_evidence_trace"].append(output_for([], "empty_distribution")["token_evidence_trace"][0])
        self.assertEqual(self.diagnose(fake)["classification"], "unavailable_invalid_receipt")


class BoundaryTests(unittest.TestCase):
    def test_large_numeric_no_overflow_crash(self):
        row = entry("huge")
        row["learning_receipt"]["loss"] = 10**400
        self.assertIsNone(event_identity(row))
        with self.assertRaises(ValueError):
            balanced_order([entry("huge", 10**400)], {})
        with self.assertRaises(ValueError):
            plan([entry("a")], elapsed=10**400)

    def test_false_epoch_cannot_equal_numeric_zero(self):
        for epoch in (False, True):
            with self.assertRaises(ValueError):
                plan_allocation([], stamped("new", epoch=epoch), 2, int(epoch))
        with self.assertRaises(ValueError):
            plan_allocation([], stamped("new", epoch=0), 2, False)

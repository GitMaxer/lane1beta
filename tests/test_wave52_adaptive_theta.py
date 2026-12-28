"""Small pure contracts; actual physical retrieval and plasticity tested separately."""
import math
import unittest

from ziwago.cognition.language.episodic_credit import credit_control, verified_next
from ziwago.memory.adaptive_theta import ThetaPreparation, theta_preparation, current_theta_preparation


def evidence(nxt=11, owner=3):
    return {"status": "supported_previous_tick", "recalled_episode_ids": [owner],
            "episode_comparisons": [{"status": "positive", "prefix_match": True,
                "dht_episode_id": owner, "query_match": .999, "strength": .2,
                "next_token_id": nxt}]}


class AdaptiveThetaTest(unittest.TestCase):
    def test_owner_bound_single_deferral_and_cleanup(self):
        owner, other = object(), object()
        p = ThetaPreparation(owner, adaptive=True, retry=True)
        with self.assertRaises(RuntimeError):
            with theta_preparation(p):
                self.assertIs(current_theta_preparation(owner), p)
                self.assertIsNone(current_theta_preparation(other))
                self.assertFalse(p.defer_associative([1], [2]))
                self.assertFalse(p.defer_associative([], []))
                self.assertTrue(p.defer_associative([], [2]))
                self.assertFalse(p.defer_associative([], [2]))
                with theta_preparation(p):
                    pass
        self.assertIsNone(current_theta_preparation(owner))
        self.assertEqual(p.report()["deferred_associative"], 1)

    def test_fixed_never_defers_or_asks_owner(self):
        p = ThetaPreparation(object(), adaptive=False, retry=False)
        self.assertFalse(p.defer_associative([], [2]))
        self.assertFalse(p.stop_after(object(), object()))
        self.assertEqual(p.report()["stop_status"], "fixed_budget")

    def test_adaptive_checks_same_query_and_actual_votes(self):
        class Owner:
            def language_evidence(self, last, query, prefix, *, return_diagnostics):
                assert prefix == [] and return_diagnostics
                return ({11: .2}, "supported_previous_tick", self.diag)
        owner = Owner()
        p = ThetaPreparation(owner, adaptive=True, retry=False)
        owner.diag = evidence()
        owner.diag["episode_comparisons"][0]["query_match"] = .9
        self.assertFalse(p.stop_after(object(), object()))
        owner.diag = evidence()
        self.assertTrue(p.stop_after(object(), object()))
        self.assertEqual(p.report()["verified_episode_ids"], [3])

    def test_owner_prefix_conflict_and_recovered_status_rejected(self):
        for key, value in (("prefix_match", False), ("query_match", .984),
                           ("strength", math.nan), ("next_token_id", True),
                           ("dht_episode_id", 9)):
            d = evidence()
            d["episode_comparisons"][0][key] = value
            self.assertEqual(verified_next(d), (None, []))
        d = evidence()
        d["status"] = "recovered_previous_prefix"
        self.assertEqual(verified_next(d), (None, []))
        d = evidence()
        d["recalled_episode_ids"].append(4)
        d["episode_comparisons"] += evidence(12, 4)["episode_comparisons"]
        self.assertEqual(verified_next(d), (None, []))

    def test_positive_margin_bounded_and_baseline_passive(self):
        d = evidence()
        a = credit_control(11, 31, {11:.2, 1:.17}, d, enabled=True)
        self.assertEqual(a["status"], "eligible")
        self.assertAlmostEqual(a["requested_fraction"], .15)
        self.assertEqual(credit_control(11,31,{11:1.,1:.01},d,enabled=True)["requested_fraction"], .5)
        self.assertEqual(credit_control(11,31,{11:.2,1:.17},d,enabled=False)["requested_fraction"], 0.)

    def test_eos_disagreement_tie_and_invalid_scores_keep_native(self):
        for target, votes, expected in (
                (31,{31:.2,1:.1},"native_eos"),
                (12,{12:.2,1:.1},"episode_disagrees"),
                (11,{11:.2,1:.2},"ambiguous_scores"),
                (11,{11:.2,1:math.inf},"no_contrastive_scores"),
                (11,{11:.2},"no_contrastive_scores")):
            r = credit_control(target,31,votes,evidence(),enabled=True)
            self.assertEqual(r["status"],expected)
            self.assertEqual(r["requested_fraction"],0.)

"""Pure staged stress contracts; rows here are fixtures, not native evidence."""
import copy
import unittest
from collections import defaultdict

from test_wave43_self_education import corpus_fixture
from tools.probes.memory_stress import prepare_stress, stress_profile, stress_status
from tools.probes.memory_consolidation import HOMEOSTASIS_ARMS, RetentionCase


def fixture():
    corpus = corpus_fixture()
    families = defaultdict(list)
    for r in corpus.shard("train"):
        families[r.component_id].append(r.key)
    stages = tuple(tuple(keys[:2]) for keys in sorted(families.values())[:2])
    plan = prepare_stress(corpus, stages, expected_corpus_sha256=corpus.manifest["records_sha256"])
    return corpus, stages, plan


def observation_fixture():
    _, _, plan = fixture()
    cases = (RetentionCase("old", "protected", "question", ("answer",)),)
    base = {"old": {"status": "correct"}}
    keys = [p.key for p in plan.combined.pairs]
    train = {k: {"status": "incorrect"} for k in keys}
    arms = {}
    for arm in HOMEOSTASIS_ARMS:
        first_after = copy.deepcopy(train)
        first_after[keys[0]]["status"] = "correct"
        second_after = copy.deepcopy(first_after)
        second_after[keys[2]]["status"] = "correct"
        stage_rows = []
        for i, stage in enumerate(plan.stages):
            after = first_after if i == 0 else second_after
            before = train if i == 0 else first_after
            stage_rows.append({
                "stage_training": {"plan_sha256": stage.sha256,
                    "pair_receipts": [{"key": p.key} for p in stage.pairs],
                    "physical_ticks": 8, "receipt_sha256": "same" if i == 0 else arm,
                    "native_trainable_weights_sha256": "same" if i == 0 else arm,
                    "scored_records": 2, "overflow_observed": i == 1},
                "train_recall_before_pressure": copy.deepcopy(before),
                "train_recall_after_pressure": copy.deepcopy(after),
                "train_recall": copy.deepcopy(after),
                "protected_after_pressure": copy.deepcopy(base), "recall": copy.deepcopy(base),
            })
        arms[arm] = {"cycles": stage_rows}
    return plan, cases, base, train, arms


class StressContracts(unittest.TestCase):
    def test_schedule_unique_disjoint_pinned_and_ordered(self):
        corpus, stages, plan = fixture()
        sha = corpus.manifest["records_sha256"]
        self.assertNotEqual(prepare_stress(corpus, stages[::-1], expected_corpus_sha256=sha).sha256, plan.sha256)
        with self.assertRaises(ValueError):
            prepare_stress(corpus, (stages[0], stages[0]), expected_corpus_sha256=sha)
        with self.assertRaises(ValueError):
            prepare_stress(corpus, (stages[0], stages[1]), expected_corpus_sha256="b"*64)
        with self.assertRaises(ValueError):
            prepare_stress(corpus, (stages[0], (corpus.shard("dev")[0].key, stages[1][1])),
                           expected_corpus_sha256=sha)
        family = plan.stages[0].pairs[0].family_id
        siblings = [r.key for r in corpus.shard("train") if r.component_id == family]
        with self.assertRaisesRegex(ValueError, "family crosses"):
            prepare_stress(corpus, (siblings[:2], siblings[2:4]), expected_corpus_sha256=sha)

    def test_later_state_divergence_is_not_initial_mismatch(self):
        plan, cases, base, train, arms = observation_fixture()
        report = stress_profile(plan, cases, base, train, arms)
        self.assertTrue(report["matched_initial_training"])
        self.assertTrue(report["matched_all_stage_ticks"])
        self.assertFalse(report["stage_matches"][1]["matched_trainable_weights"])
        self.assertFalse(report["release_permitted"])
        arms["homeostatic"]["cycles"][1]["stage_training"]["physical_ticks"] = 9
        self.assertFalse(stress_profile(plan, cases, base, train, arms)["matched_all_stage_ticks"])

    def test_intermediate_forgetting_not_hidden_by_recovery(self):
        plan, cases, base, train, arms = observation_fixture()
        row = arms["homeostatic"]["cycles"][0]
        row["protected_after_pressure"]["old"]["status"] = "incorrect"
        report = stress_profile(plan, cases, base, train, arms)
        profile = report["profiles"]["homeostatic"]
        self.assertEqual(profile["first_protected_losses"], {"old": {"stage": 1, "phase": "after_training"}})
        self.assertEqual(profile["stages"][0]["protected_after_sleep"]["retained"], ["old"])

    def test_missing_recall_never_called_forgetting_or_acquisition(self):
        plan, cases, base, train, arms = observation_fixture()
        row = arms["homeostatic"]["cycles"][0]
        row["protected_after_pressure"]["old"]["status"] = "unavailable"
        key = plan.stages[0].pairs[0].key
        row["train_recall_before_pressure"][key]["status"] = "unavailable"
        p = stress_profile(plan, cases, base, train, arms)["profiles"]["homeostatic"]
        self.assertEqual(p["first_protected_losses"], {})
        self.assertEqual(p["stages"][0]["protected_after_training"]["unavailable"], ["old"])
        self.assertNotIn(key, p["ever_acquired_train_keys"])

    def test_earlier_acquired_task_loss_and_recovery_profile(self):
        plan, cases, base, train, arms = observation_fixture()
        key = plan.stages[0].pairs[0].key
        row = arms["homeostatic"]["cycles"][1]
        row["train_recall_after_pressure"][key]["status"] = "incorrect"
        p = stress_profile(plan, cases, base, train, arms)["profiles"]["homeostatic"]
        self.assertEqual(p["stages"][1]["earlier_acquired_tasks_after_training"]["forgotten"], [key])
        self.assertIn(key, p["stages"][1]["ever_acquired_correct_after_sleep"])

    def test_censored_stage_and_malformed_receipt(self):
        plan, cases, base, train, arms = observation_fixture()
        arms["homeostatic"]["cycles"].pop()
        report = stress_profile(plan, cases, base, train, arms)
        self.assertFalse(report["matched_all_stage_ticks"])
        self.assertEqual(report["stage_matches"][1]["observed_arms"], 4)
        arms["resilient"]["cycles"][0]["stage_training"]["pair_receipts"].reverse()
        with self.assertRaises(ValueError):
            stress_profile(plan, cases, base, train, arms)

    def test_intermediate_unavailable_cannot_yield_positive_status(self):
        plan, cases, base, train, arms = observation_fixture()
        screen = {"status": "NO_OBSERVED_HOMEOSTATIC_FORGETTING", "matched_natural_cycles": True}
        self.assertEqual(stress_status(screen, stress_profile(plan, cases, base, train, arms)),
                         screen["status"])
        arms["homeostatic"]["cycles"][0]["protected_after_pressure"]["old"]["status"] = "unavailable"
        self.assertEqual(stress_status(screen, stress_profile(plan, cases, base, train, arms)),
                         "INCONCLUSIVE_MISSING_INTERMEDIATE_RECALL")
        arms["homeostatic"]["cycles"][0]["protected_after_pressure"]["old"]["status"] = "incorrect"
        self.assertEqual(stress_status(screen, stress_profile(plan, cases, base, train, arms)),
                         "RETENTION_REGRESSION_OBSERVED")

    def test_earlier_acquired_loss_blocks_positive_status(self):
        plan, cases, base, train, arms = observation_fixture()
        screen = {"status": "NO_OBSERVED_HOMEOSTATIC_FORGETTING", "matched_natural_cycles": True}
        key = plan.stages[0].pairs[0].key
        arms["homeostatic"]["cycles"][1]["train_recall_after_pressure"][key]["status"] = "incorrect"
        p = stress_profile(plan, cases, base, train, arms)
        self.assertEqual(p["profiles"]["homeostatic"]["first_acquired_losses"][key],
                         {"stage": 2, "phase": "after_training"})
        self.assertEqual(stress_status(screen, p), "RETENTION_REGRESSION_OBSERVED")


if __name__ == "__main__":
    unittest.main()

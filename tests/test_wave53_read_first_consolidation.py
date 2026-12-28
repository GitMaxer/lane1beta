"""Pure retention accounting; no synthetic score is presented as native recall."""
import unittest
from tools.probes.read_first_consolidation import retention_delta, FACTOR_ARMS


def row(status, selected, split="train", eventful=True):
    return {"status": status, "split": split, "expected_onsets": [11],
            "first": {"eventful": eventful, "selected_id": selected}}


class RetentionContract(unittest.TestCase):
    def test_exact_onset_and_missing_are_distinct(self):
        a = {"a": row("incorrect", 11), "b": row("correct", 11),
             "c": row("incorrect", 1, "protected")}
        b = {"a": row("correct", 11), "b": row("unavailable", None, eventful=False),
             "c": row("incorrect", 11, "protected")}
        result = retention_delta(a,b)
        self.assertEqual(result["train"]["newly_correct"], ["a"])
        self.assertEqual(result["train"]["lost_or_unavailable"], ["b"])
        self.assertEqual(result["train"]["retention_rate"], 0.)
        self.assertEqual(result["train"]["onset_after"], {"correct": 1, "unavailable": 1})
        self.assertEqual(result["train"]["onset_lost"], ["b"])
        self.assertIsNone(result["protected"]["retention_rate"])
        self.assertEqual(result["protected"]["onset_after"], {"correct": 1})

    def test_no_vacuous_retention(self):
        a = {"a": row("incorrect", 1)}
        self.assertIsNone(retention_delta(a,a)["train"]["retention_rate"])
        self.assertIsNone(retention_delta(a,a)["protected"]["retention_rate"])

    def test_changed_reference_rejected(self):
        a = {"a": row("correct", 11)}
        b = {"a": {**a["a"], "expected_onsets": [12]}}
        with self.assertRaises((ValueError, RuntimeError)):
            retention_delta(a,b)

    def test_all_independent_factors(self):
        self.assertEqual(set(FACTOR_ARMS.values()), {(False,False), (True,False), (False,True), (True,True)})

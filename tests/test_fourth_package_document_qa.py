"""Focused regressions for the fourth architecture review package."""

import unittest
from unittest.mock import patch

import torch

from ziwago.cortex.document_qa import (
    DocumentEvidenceRanker,
    EvidenceGroup,
    RankerConfig,
    _encode_pairs,
    _features,
    _features_cached,
    _validate_calibration,
)


class DocumentQAPerformanceRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_evaluate_groups_reuses_forward_outputs_for_acceptance_metrics(self):
        ranker = DocumentEvidenceRanker(seed=7)
        ranker.trained = True
        ranker.updates = 1
        ranker._calibration = {
            "method": "ranked_sentence_support_balanced_accuracy",
            "scope": "official-train/internal-calibration/annotation-support",
            "threshold": 0.5,
            "groups": 2,
            "positive_groups": 1,
            "negative_groups": 1,
            "balanced_accuracy": 0.75,
            "positive_accept_rate": 1.0,
            "negative_accept_rate": 0.5,
        }
        group = EvidenceGroup(
            question="Who helps beta?",
            sentences=("Alpha helps beta.", "Gamma protects delta."),
            positive_indices=(0,),
        )
        with patch.object(ranker, "assess", side_effect=AssertionError("duplicate inference")):
            result = ranker.evaluate_groups([group])
        self.assertTrue(result["selective_metrics_available"])
        self.assertEqual(result["groups"], 1)

    def test_exact_token_match_matrix_is_pairwise_and_padded(self):
        batch = _encode_pairs(
            [("Who is Alpha?", "Alpha helps beta.")], RankerConfig(), torch.device("cpu"))
        expected = torch.tensor([[False, False, False], [False, False, False], [True, False, False]])
        torch.testing.assert_close(batch["exact"][0, :3, :3], expected)

    def test_calibration_accepts_json_integer_probability_values(self):
        calibration = {
            "method": "ranked_sentence_support_balanced_accuracy",
            "scope": "official-train/internal-calibration/annotation-support",
            "threshold": 1,
            "groups": 2,
            "positive_groups": 1,
            "negative_groups": 1,
            "balanced_accuracy": 1,
            "positive_accept_rate": 1,
            "negative_accept_rate": 0,
        }
        _validate_calibration(calibration)

    def test_repeated_question_features_hit_bounded_cache(self):
        _features_cached.cache_clear()
        first = _features(["who", "helps", "beta"])
        second = _features(("who", "helps", "beta"))
        self.assertEqual(first, second)
        self.assertEqual(_features_cached.cache_info().hits, 1)

    def test_fit_shares_encoded_text_cache_with_epoch_evaluation(self):
        import ziwago.cortex.document_qa as document_qa

        ranker = DocumentEvidenceRanker(seed=11)
        groups = [
            EvidenceGroup("Who helps beta?", ("Alpha helps beta.",), (0,)),
            EvidenceGroup("Who helps beta?", ("Gamma protects delta.",), ()),
        ]
        observed_caches = []
        encode_pairs = document_qa._encode_pairs

        def recording_encoder(pairs, config, device, cache=None):
            observed_caches.append(id(cache))
            return encode_pairs(pairs, config, device, cache)

        with patch.object(document_qa, "_encode_pairs", side_effect=recording_encoder):
            ranker.fit_groups(groups, epochs=1, batch_groups=2)
        self.assertGreaterEqual(len(observed_caches), 3)
        self.assertEqual(len(set(observed_caches)), 1)


if __name__ == "__main__":
    unittest.main()

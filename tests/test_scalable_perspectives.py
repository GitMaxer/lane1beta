"""Structural regressions for perspective pairing and first-role errors."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scalable_composition import questions
from tools.scalable_perspectives import fit_contrast, paired_schedule, paired_stats
from tools import mesh_voice
from types import SimpleNamespace
from unittest.mock import patch


def fixtures():
    rows = [("Alice sent a book to Bob. Who received it and from whom?", "Bob from Alice."),
            ("David sent a book to Jack. Who received it and from whom?", "Jack from David.")]
    return questions(rows, True)


class PerspectiveScheduleTests(unittest.TestCase):
    def test_orders_two_questions_per_scene_with_requested_role_first(self):
        rows = fixtures()
        for order, first in (("sender", "Who sent it and to whom?"),
                             ("recipient", "Who received it and from whom?")):
            result = paired_schedule(rows, order)
            self.assertEqual(len(result), len(rows))
            for i in range(0, len(result), 2):
                self.assertEqual(result[i][0].split("?")[-1], "")
                self.assertIn(first, result[i][0])
                self.assertEqual(result[i][0].split("Today ")[1].split(". ")[0],
                                 result[i + 1][0].split("Today ")[1].split(". ")[0])

    def test_schedule_is_independent_of_answer_text(self):
        rows = fixtures()
        changed = [(p, "irrelevant altered answer") for p, _ in rows]
        self.assertEqual([p for p, _ in paired_schedule(rows, "sender")],
                         [p for p, _ in paired_schedule(changed, "sender")])

    def test_rejects_bad_schedules_and_order(self):
        rows = fixtures()
        for bad in (rows + [rows[0]], rows[:-1], [("unrelated question?", rows[0][1])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                paired_schedule(bad, "sender")
        with self.assertRaises(ValueError):
            paired_schedule(rows, "other")


class PerspectiveStatsTests(unittest.TestCase):
    def test_counts_exact_both_and_first_error_positions(self):
        rows = [
            dict(prompt="Today Alice sent a book to Bob. Who sent it and to whom?", ids=[1, 2, 3, 4, 5], gold=[1, 2, 3, 4, 5]),
            dict(prompt="Today Alice sent a book to Bob. Who received it and from whom?", ids=[1, 9], gold=[1, 2, 3, 4, 5]),
            dict(prompt="Today David sent a book to Jack. Who sent it and to whom?", ids=[1, 2, 3, 4, 5, 6], gold=[1, 2, 3, 4, 5]),
            dict(prompt="Today David sent a book to Jack. Who received it and from whom?", ids=[9, 2, 3, 4, 5], gold=[1, 2, 3, 4, 5]),
        ]
        stats = paired_stats(rows)
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["exact"], 1)
        self.assertEqual(stats["both"], 0)
        self.assertEqual(stats["sender"], 1)
        self.assertEqual(stats["recipient"], 0)
        self.assertEqual(stats["first_error"], {1: 1, 2: 1, 6: 1})


class FitContrastTests(unittest.TestCase):
    def test_uses_only_complete_fresh_pairs_and_replaces_fresh_onsets(self):
        prompts = [
            "Event A. Who sent it and to whom?",
            "Event A. Who received it and from whom?",
            "Event B. Who sent it and to whom?",
            "Event B. Who received it and from whom?",
            "Event C. Who sent it and to whom?",
            "Event C. Who received it and from whom?",
        ]
        lengths = [2] * 6
        features = torch.zeros(sum(lengths), 516)
        features[0, :64] = torch.arange(1, 65)
        features[2, :64] = torch.arange(65, 129)
        features[4, :64] = torch.arange(129, 193)
        features[6, :64] = torch.arange(193, 257)
        features[8, :64] = torch.arange(257, 321)
        features[:, 384:512] = -3
        features[1, 384:512] = 11
        features[3, 384:512] = 12
        features[5, 384:512] = 13
        original = features.clone()
        fresh = torch.tensor([True, False] * 5 + [False,False])

        basis, result, pairs = fit_contrast(prompts, features, fresh, lengths)

        self.assertEqual(pairs, 2)
        self.assertTrue(torch.equal(features, original))
        self.assertTrue(torch.equal(result[1], original[1]))
        self.assertTrue(torch.equal(result[3], original[3]))
        self.assertTrue(torch.equal(result[5], original[5]))
        self.assertFalse(torch.equal(result[0, 384:512], original[0, 384:512]))
        self.assertFalse(torch.equal(result[2, 384:512], original[2, 384:512]))
        self.assertFalse(torch.equal(result[8, 384:512], original[8, 384:512]))
        self.assertTrue(torch.equal(result[10], original[10]))
        self.assertTrue(torch.equal(result[:, :384], original[:, :384]))
        self.assertTrue(torch.equal(result[:, 512:], original[:, 512:]))
        self.assertEqual(tuple(basis["axis"].shape), (64,))
        self.assertEqual(set(basis), {"center", "axis", "scale"})

    def test_requires_fresh_complete_pair_for_calibration(self):
        prompts = [
            "Event A. Who sent it and to whom?",
            "Event A. Who received it and from whom?",
        ]
        features = torch.ones(4, 516)
        with self.assertRaises(ValueError):
            fit_contrast(prompts, features, torch.tensor([True, False, False, False]), [2, 2])

    def test_rejects_empty_input_and_invalid_shapes(self):
        with self.assertRaises(ValueError):
            fit_contrast([], torch.empty(0, 516), torch.empty(0, dtype=torch.bool), [])
        prompts = ["Event A. Who sent it and to whom?"]
        features = torch.ones(1, 516)
        fresh = torch.ones(1, dtype=torch.bool)
        for bad_features, bad_fresh, lengths in (
                (torch.ones(1, 515), fresh, [1]),
                (features, torch.ones(2, dtype=torch.bool), [1]),
                (features, fresh, [0]),
                (features, fresh, [1, 1])):
            with self.subTest(shape=tuple(bad_features.shape), lengths=lengths), self.assertRaises(ValueError):
                fit_contrast(prompts, bad_features, bad_fresh, lengths)


class PairedRestoreTests(unittest.TestCase):
    def setUp(self):
        self.core = SimpleNamespace(
            spiking_language_loop=SimpleNamespace(architecture_id="arch", d_features=516),
            tokenizer_sha256="tok", _id_to_token_raw={1: "a"})
        self.compact = {"ids": [1], "basis": {"features": 516}}
        self.data = {"format": "mesh-voice-paired-1", "architecture_id": "arch",
                     "tokenizer": "tok", "frozen": "frozen", "cfg": {"query_preparation_mode": "paired"},
                     "phase_map": {"alignment": {"reference": [1]}}, "decoder": self.compact,
                     "projector_sha": "right-sha"}

    def restore(self, data):
        with patch.object(mesh_voice, "frozen", return_value="frozen"), \
             patch("tools.scalable_reduce.unpack", return_value=torch.zeros(2, 2)), \
             patch.object(mesh_voice, "fingerprint", return_value="wrong-sha"):
            mesh_voice.restore(self.core, data, None)

    def test_rejects_corrupted_projector_sha(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.restore(dict(self.data))

    def test_rejects_substituted_vocabulary(self):
        data = dict(self.data, decoder={"ids": [2], "basis": {"features": 516}})
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            self.restore(data)

    def test_rejects_missing_alignment(self):
        data = dict(self.data, phase_map={})
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            self.restore(data)


if __name__ == "__main__":
    unittest.main()

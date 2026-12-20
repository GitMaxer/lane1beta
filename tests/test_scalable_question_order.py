"""Synthetic controls for label-free question-order transport."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.cognition.language.role_alignment import (
    fit_alignment, fit_question_order, question_phase,
)
from tools.scalable_role_drift import correct_onset


class QuestionOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = SimpleNamespace(get_vec64=lambda token: torch.nn.functional.one_hot(
            torch.tensor(token % 64), num_classes=64).to(torch.float32))
        cls.references = [[40, 41, 42], [40, 43, 42]]
        cls.question_pairs = [([15, 21, 16, 22], [15, 22, 16, 21]),
                              ([17, 21, 18, 22], [17, 22, 18, 21])]
        cls.phase = {
            "center": torch.cat((torch.zeros(5,64),torch.stack([
                torch.stack([cls.core.get_vec64(i) for i in ref])
                for ref in cls.references]).mean(0))).double(),
            "alignment": fit_alignment([
                ([10, 31, 20, 41, 90], [11, 41, 21, 31, 90]),
                ([10, 32, 20, 42, 90], [11, 42, 21, 32, 90]),
            ]),
            "question_order": fit_question_order(cls.core, cls.references, cls.question_pairs),
        }

    def test_swaps_question_markers_and_preserves_fact_prefix(self):
        # Fact is in reference orientation; only the question order is transported.
        ids = [10, 55, 20, 66, 90, 40, 21, 44, 22, 42]
        for ref in self.references:
            vectors = torch.stack([self.core.get_vec64(i) for i in ids])
            result = question_phase(ids, vectors, self.phase)
            self.assertTrue(torch.equal(result[:5], vectors[:5]))
            expected = torch.stack([self.core.get_vec64(i) for i in ref])
            torch.testing.assert_close(result[5:],expected)
            ids[6],ids[8]=ids[8],ids[6]

    def test_missing_or_repeated_question_marker_is_pass_through(self):
        for ids in ([10, 55, 20, 66, 90, 40, 21, 44, 42],
                    [10, 55, 20, 66, 90, 40, 21, 44, 21, 42]):
            with self.subTest(ids=ids):
                vectors = torch.stack([self.core.get_vec64(i) for i in ids])
                self.assertTrue(torch.equal(question_phase(ids, vectors, self.phase), vectors))

    def test_non_permutation_question_pairs_are_rejected(self):
        bad = [([15, 21, 16, 22], [15, 22, 16, 23]),
               ([17, 21, 18, 22], [17, 22, 18, 21])]
        with self.assertRaises(ValueError):
            fit_question_order(self.core, self.references, bad)


class CorrectOnsetTests(unittest.TestCase):
    def test_fresh_onset_changes_only_current_content_and_binding_without_mutation(self):
        x = torch.arange(516, dtype=torch.float32)
        original = x.clone()
        shift = torch.ones(516)
        result = correct_onset(x, shift, onset=True, fresh=True)
        self.assertIsNot(result, x)
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(torch.equal(result[64:128], original[64:128]))
        self.assertTrue(torch.equal(result[512:], original[512:]))
        self.assertTrue(torch.equal(result[:64], original[:64] - 1))
        self.assertTrue(torch.equal(result[128:512], original[128:512] - 1))

    def test_silence_and_non_onset_steps_are_unchanged(self):
        x = torch.randn(516)
        shift = torch.randn(516)
        for onset, fresh in ((False, True), (True, False), (False, False)):
            with self.subTest(onset=onset, fresh=fresh):
                result = correct_onset(x, shift, onset=onset, fresh=fresh)
                self.assertIs(result, x)
                self.assertTrue(torch.equal(result, x))


if __name__ == "__main__":
    unittest.main()

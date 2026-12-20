"""Structural controls for the scalable controlled-composition lesson set."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.scalable_composition import lessons
from ziwago.cognition.language.role_alignment import (
    fit_alignment, fit_context_sites, paired_query, validate_context_sites,
)


def pair_key(a: str, b: str) -> frozenset[str]:
    return frozenset((a, b))


def participant_roles(rows):
    """Map every unordered pair to its two directed prompt/answer cases."""
    found = {}
    for prompt, answer in rows:
        words = prompt.split()
        sender, receiver = words[0], words[5].rstrip(".")
        received, source = answer.split()[:1][0], answer.split()[-1].rstrip(".")
        found.setdefault(pair_key(sender, receiver), []).append(
            (sender, receiver, received, source)
        )
    return found


class ScalableCompositionTests(unittest.TestCase):
    def test_train_and_test_use_disjoint_unordered_pairs(self):
        train, test = lessons()
        train_pairs = set(participant_roles(train))
        test_pairs = set(participant_roles(test))
        self.assertTrue(train_pairs)
        self.assertTrue(test_pairs)
        self.assertTrue(train_pairs.isdisjoint(test_pairs))
        self.assertEqual(len(train), 40)
        self.assertEqual(len(test), 16)
        train_names = {name for pair in train_pairs for name in pair}
        test_names = {name for pair in test_pairs for name in pair}
        self.assertEqual(len(train_names), 8)
        self.assertEqual(len(test_names), 8)
        self.assertEqual(train_names, test_names)

    def test_same_names_have_support_in_both_roles_in_both_splits(self):
        train, test = lessons()
        for split in (train, test):
            roles = participant_roles(split)
            names = {name for pair in roles for name in pair}
            for name in names:
                self.assertTrue(any(a == name for pair in roles.values() for a, *_ in pair))
                self.assertTrue(any(b == name for pair in roles.values() for _, b, *_ in pair))

    def test_each_pair_is_present_in_both_directions_with_opposite_answers(self):
        train, test = lessons()
        for split in (train, test):
            for pair, cases in participant_roles(split).items():
                self.assertEqual(len(cases), 2)
                self.assertEqual({(a, b) for a, b, *_ in cases},
                                 {(cases[0][0], cases[0][1]), (cases[0][1], cases[0][0])})
                for sender, receiver, received, source in cases:
                    self.assertEqual((received, source), (receiver, sender))

    def test_test_answers_are_unseen_and_data_is_repeatable(self):
        train, test = lessons()
        self.assertEqual(lessons(), (train, test))
        train_answers = {answer for _, answer in train}
        self.assertFalse(train_answers.intersection(answer for _, answer in test))
        self.assertEqual(len(train), len({prompt for prompt, _ in train}))
        self.assertEqual(len(test), len({prompt for prompt, _ in test}))


class PairedQueryRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Numeric IDs stand for invariant markers and variable fillers.
        cls.phase = {"alignment": fit_alignment([
            ([10, 31, 20, 41, 90], [11, 41, 21, 31, 90]),
            ([10, 32, 20, 42, 90], [11, 42, 21, 32, 90]),
        ])}

    def test_unseen_fillers_transport_orientation_and_keep_question_suffix(self):
        suffix = [700, 701, 702]
        # unseen reference-form values remain in sender/receiver slots
        self.assertEqual(paired_query([10, 55, 20, 66, 90, *suffix], self.phase),
                         [10, 55, 20, 66, 90, *suffix])
        # alternate-form values swap into reference orientation; suffix is intact
        self.assertEqual(paired_query([11, 66, 21, 55, 90, *suffix], self.phase),
                         [10, 55, 20, 66, 90, *suffix])

    def test_incomplete_or_changed_marker_and_leading_mismatch_pass_through(self):
        examples = ([11, 66, 21, 55],             # missing boundary
                    [11, 66, 21, 55, 91],         # changed boundary
                    [11, 66, 22, 55, 90],         # changed invariant marker
                    [999, 11, 66, 21, 55, 90])    # leading material mismatch
        for ids in examples:
            with self.subTest(ids=ids):
                self.assertEqual(paired_query(ids, self.phase), ids)

    def test_invalid_mapping_is_rejected(self):
        invalid = {"alignment": {"reference": [10, None, 20, None, 90],
                                  "alternate": [11, None, 21, None, 90],
                                  "permutation": [1, 1]}}
        with self.assertRaises(ValueError):
            paired_query([11, 66, 21, 55, 90], invalid)


class ContextSiteRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # [form, role A, form, role B, shared object, boundary]
        cls.mapping = fit_alignment([
            ([10, 31, 20, 41, 70, 90], [11, 41, 21, 31, 70, 90]),
            ([10, 32, 20, 42, 70, 90], [11, 42, 21, 32, 70, 90]),
        ])
        cls.pairs = [
            ([10, 31, 20, 41, 72, 90], [11, 41, 21, 31, 72, 90]),
            ([10, 32, 20, 42, 73, 90], [11, 42, 21, 32, 73, 90]),
        ]

    def test_context_calibration_moves_unseen_shared_object_and_keeps_question(self):
        sites = fit_context_sites(self.mapping, self.pairs)
        self.assertEqual(sites, [4])
        phase = {"alignment": self.mapping, "context_sites": sites}
        suffix = [700, 701, 702]
        self.assertEqual(paired_query([11, 66, 21, 55, 88, 90, *suffix], phase),
                         [10, 55, 20, 66, 88, 90, *suffix])

    def test_old_strict_mode_and_context_site_validation(self):
        phase = {"alignment": self.mapping}
        tokens = [11, 66, 21, 55, 88, 90, 700]
        self.assertEqual(paired_query(tokens, phase), tokens)
        self.assertEqual(validate_context_sites(self.mapping, [4]), [4])
        for bad in ([1], [5], [4, 4], [4, 2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_context_sites(self.mapping, bad)

    def test_context_fit_rejects_marker_role_and_boundary_changes(self):
        bad_sets = [
            [([12, 31, 20, 41, 70, 90], [11, 41, 21, 31, 70, 90]),
             ([12, 32, 20, 42, 71, 90], [11, 42, 21, 32, 71, 90])],
            [([10, 31, 20, 41, 70, 90], [11, 41, 21, 31, 70, 90]),
             ([10, 32, 20, 42, 71, 90], [11, 42, 21, 32, 71, 91])],
        ]
        for pairs in bad_sets:
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                fit_context_sites(self.mapping, pairs)
        role_changed = [
            ([10, 31, 20, 41, 72, 90], [11, 31, 21, 41, 72, 90]),
            ([10, 32, 20, 42, 73, 90], [11, 32, 21, 42, 73, 90]),
        ]
        with self.assertRaises(ValueError):
            fit_context_sites(self.mapping, role_changed)


if __name__ == "__main__":
    unittest.main()

"""Contracts for matching role and parent history controls."""

import unittest

from tools.probe_voice_history_swap import history_pairs


def example_rows():
    return [
        {"tag": "donor_b", "prompt": "question A", "target": 11, "parent": "state B"},
        {"tag": "source_b", "prompt": "question B", "target": 22, "parent": "state B"},
        {"tag": "donor_a", "prompt": "question B", "target": 22, "parent": "state A"},
        {"tag": "source_a", "prompt": "question A", "target": 11, "parent": "state A"},
    ]


class VoiceHistorySwapTests(unittest.TestCase):
    def test_shuffled_rows_and_reverse_questions(self):
        self.assertEqual(history_pairs(example_rows()), [
            ("source_b", "donor_b", "donor_a"),
            ("source_a", "donor_a", "donor_b"),
        ])

    def test_source_order_follows_input(self):
        rows = example_rows()
        self.assertEqual(history_pairs(list(reversed(rows))), [
            ("source_a", "donor_a", "donor_b"),
            ("source_b", "donor_b", "donor_a"),
        ])

    def test_empty_missing_and_duplicate_tags(self):
        rows = example_rows()
        for invalid in ([], rows[:-1], rows + [dict(rows[0])]):
            with self.subTest(rows=invalid):
                with self.assertRaises(ValueError):
                    history_pairs(invalid)

    def test_invalid_pair_relationships(self):
        changes = [
            (0, "tag", "donor_missing"),
            (0, "prompt", "question B"),
            (1, "prompt", "question A"),
            (2, "target", 11),
            (0, "target", 99),
            (0, "parent", "state A"),
            (2, "parent", "state B"),
        ]
        for index, field, value in changes:
            with self.subTest(index=index, field=field, value=value):
                rows = example_rows()
                rows[index][field] = value
                with self.assertRaises(ValueError):
                    history_pairs(rows)

    def test_same_parent_roles_must_have_distinct_targets(self):
        rows = example_rows()
        for row in rows:
            row["target"] = 11
        with self.assertRaises(ValueError):
            history_pairs(rows)

    def test_parent_must_change_across_states(self):
        rows = example_rows()
        for row in rows:
            row["parent"] = "same state"
        with self.assertRaises(ValueError):
            history_pairs(rows)


if __name__ == "__main__":
    unittest.main()

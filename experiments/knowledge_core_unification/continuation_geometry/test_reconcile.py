"""Counts alone cannot establish that the same requests succeeded."""
import unittest

from reconcile import compare


class TestReconcile(unittest.TestCase):
    def setUp(self):
        self.end = dict(restored=True, installed=False, owner="original", total=3)
        self.rows = [
            dict(block="bound", task="two", key="a", finish="learned_eos",
                 ids="[2,3,50256]", expected="[2,3,50256]", exact="true"),
            dict(block="bound", task="two", key="b", finish="learned_eos",
                 ids="[2,50256]", expected="[2,3,50256]", exact="false"),
            dict(block="stock", task="fallback", key="f", finish="learned_eos",
                 ids="[50256]", expected="null", exact="null")]
        self.run = dict(end=self.end, total=3,
                        counts={"bound/two": [1, 2], "stock/fallback": [0, 1]}, keys={"bound/two": ["a"]})

    def test_equal_counts_different_keys(self):
        self.assertEqual(compare("test", self.rows, self.end, self.run), (3, 1))
        with self.assertRaisesRegex(ValueError, "exact keys"):
            compare("test", self.rows, self.end, dict(self.run, keys={"bound/two": ["b"]}))

    def test_invalid_records(self):
        with self.assertRaisesRegex(ValueError, "owner"):
            compare("test", self.rows, dict(self.end, owner="changed"), self.run)
        for override in (dict(exact="false"), dict(key="b"), dict(finish="token_budget"),
                         dict(ids="[2,50256]"), dict(expected="null")):
            with self.assertRaises(ValueError):
                compare("test", [dict(self.rows[0], **override), *self.rows[1:]], self.end, self.run)

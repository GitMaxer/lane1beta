import unittest

from tools.probes.frontier_episode_panel import blocks as original
from tools.probes.frontier_terminal import SIZE, blocks, training_query


class TestTerminal(unittest.TestCase):
    def test_only_third_training_position_changes(self):
        class Input:
            def new_tensor(self, value):
                return value

            def norm(self):
                return 2.
        x = Input()
        self.assertIs(training_query(x, -1., 0), x)
        self.assertIs(training_query(x, -1., 1), x)
        self.assertEqual(training_query(x, -1., 2), -2.)
        with self.assertRaises(ValueError):
            training_query(x, -1., 3)

    def test_matched_subset(self):
        reference = {name: set(ts) for name, _, ts in original()}
        self.assertEqual(SIZE, 162)
        for name, _, ts in blocks():
            self.assertTrue(set(ts) <= reference[name])
            if name in ("stock", "bound"):
                self.assertEqual(len(ts), 54)
                self.assertEqual({q.key for q in ts if q.task == "relation"},
                                 {q.key[4:] for q in ts if q.task == "two"})

"""Small counterexamples for the offline bound. All examples here are artificial."""
import unittest
from copy import deepcopy

from contrast import EOS, counterfactual, prompt_pairs, unavoidable_errors


def row(first, second, target, feature="f"):
    return dict(prompt="artificial", ids=[first, second], expected=[2, target], exact=second == target,
                task="relation" if target == EOS else "two",
                path=[dict(delivered="a"), dict(delivered="b", score=dict(target_eos=-1.))],
                steps=[dict(winner=first), dict(winner=second, event=True, feature=feature)])


class TestContrast(unittest.TestCase):
    def test_capacity(self):
        same = [("a", EOS, EOS), ("a", 3, EOS), ("a", 3, EOS), ("b", 3, 3)]
        self.assertEqual(unavoidable_errors(same), 1)
        self.assertEqual(unavoidable_errors([("x", EOS, EOS), ("y", 7, EOS)]), 0)
        with self.assertRaises(ValueError):
            unavoidable_errors([("x", EOS, EOS), ("x", 1, 1)])

    def test_matched(self):
        pair = {"x": row(2, EOS, EOS), "two.x": row(2, EOS, 4)}
        self.assertEqual(prompt_pairs(pair)["bound_errors"], 1)
        pair["two.x"] = row(2, EOS, 4, "g")
        self.assertEqual(prompt_pairs(pair)["bound_errors"], 0)
        self.assertEqual(prompt_pairs(pair)["both_stop"], 1)
        pair["two.x"] = row(2, 4, 4, "g")
        self.assertEqual(prompt_pairs(pair)["correct_flip"], 1)
        pair["two.x"]["steps"][1]["event"] = False
        self.assertEqual(prompt_pairs(pair).get("matched", 0), 0)

    def test_second_intervention(self):
        a = {"two.x": row(2, 4, 4)}
        b = {"two.x": row(2, EOS, 4, "g")}
        d = counterfactual(a, b)
        self.assertEqual(d["counts"]["prefix_gain"], 1)
        self.assertEqual(d["counts"]["changed_winner"], 1)
        c = deepcopy(b)
        c["two.x"]["path"][0]["delivered"] = "changed"
        with self.assertRaises(ValueError):
            counterfactual(a, c)

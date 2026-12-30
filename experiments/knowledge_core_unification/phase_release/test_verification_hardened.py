import copy
import unittest

from analyze import decision, matched_pairs, metrics
from compare_lengths import contrast
from verify_hardened import EOS, ROOT, decode, load, verify


def answer(ids, goal, finish="learned_eos"):
    return dict(ids=ids, expected=goal, finish=finish)


class Measures(unittest.TestCase):
    def test_explicit_stop_only(self):
        goal = [7, 7, EOS]
        self.assertTrue(metrics(answer(goal, goal))["exact"])
        self.assertFalse(metrics(answer(goal, goal, "token_budget"))["exact"])
        self.assertTrue(metrics(answer([7, EOS], goal))["early"])
        self.assertTrue(metrics(answer([7, 7, 7], goal, "token_budget"))["extra_repeat"])
        no_event = metrics(answer([7, 7], goal, "no_mesh_event"))
        self.assertTrue(no_event["prefix"] and no_event["no_event"])
        self.assertFalse(no_event["correct_stop"] or no_event["exact"])

    def test_pairing_within_template(self):
        r = answer([1, 2, EOS], [1, 2, EOS])
        other = answer([2, 1, EOS], [2, 1, EOS])
        self.assertFalse(matched_pairs({"AB1.2": r, "BA1.3": other}))
        self.assertEqual(matched_pairs({"AB1.2": r, "BA1.2": other}), ["1.2"])

    def test_joint_gain_not_separate_majorities(self):
        fake = {}
        for seed in range(3):
            fake[seed] = dict(arms={k: dict(paired=v, early=0) for k, v in
                                    (("live", 3), ("sham", 3 if seed == 0 else 2),
                                     ("stock", 3 if seed == 1 else 2))},
                              vs={k: dict(protected_loss=[]) for k in ("sham", "stock")})
        self.assertFalse(decision(fake)["passed"])
        fake[0]["arms"]["sham"]["paired"] = 2
        self.assertTrue(decision(fake)["passed"])
        fake[0]["vs"]["stock"]["protected_loss"] = ["silence"]
        self.assertFalse(decision(fake)["passed"])

    def test_crossover_requires_correct_continuation_and_stop(self):
        base = dict(prompt="same", key="same", block="stock", upstream="a",
                    paths=[dict(delivered="b", feature="c")])
        a = dict(**base, **answer([1, EOS], [1, EOS]))
        b = dict(**base, **answer([1, 1, 1], [1, 1, EOS], "token_budget"))
        self.assertTrue(contrast(a, b)["inverted"])
        self.assertFalse(contrast(a, b)["joint"])
        b.update(ids=b["expected"], finish="learned_eos")
        self.assertTrue(contrast(b, a)["joint"])

    def test_json_integrity(self):
        for bad in ('{"x":0,"x":1}', '[NaN]', '[1e555]'):
            with self.assertRaises(ValueError):
                decode(bad)


@unittest.skipUnless((ROOT/"runs.json").exists(), "no frozen receipts on a pre-measurement checkout")
class NativeMutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = next(m for m in decode((ROOT/"runs.json").read_bytes()) if m["name"] == "3701-field")
        cls.rows = load(cls.meta)
        verify(cls.rows, cls.meta)

    def test_reject_incomplete_or_reordered(self):
        with self.assertRaises(ValueError):
            verify(self.rows[:-1], self.meta)
        with self.assertRaises(ValueError):
            verify(self.rows[:2]+self.rows[3:4]+self.rows[2:3]+self.rows[4:], self.meta)

    def test_reject_physical_and_semantic_mutations(self):
        for key, value in (("norm_error", 1.), ("winner", -1), ("pos", 9),
                           ("prefix", [42]), ("gain", -1.), ("mass", 0.)):
            rows = copy.deepcopy(self.rows)
            r = next(r for r in rows if r.get("block") == "live")
            r["paths"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(rows, self.meta)
        rows = copy.deepcopy(self.rows)
        next(r for r in rows if r.get("block") == "live")["sources"][0]["status"] = "UNKNOWN"
        with self.assertRaises(ValueError):
            verify(rows, self.meta)

    def test_reject_impossible_field_mass_and_teacher_admission(self):
        for mass in (-1., 0.):
            rows = copy.deepcopy(self.rows)
            r = next(r for r in rows if r.get("stage") == "speech" and r.get("block") == "live"
                     and len(r["paths"]) > 1 and r["paths"][1]["peak"] > 0)
            r["paths"][1]["mass"] = mass
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                verify(rows, self.meta)
        for event, key, val in ((True, "ticks", 0), (False, "skip", "wrong_reason")):
            rows = copy.deepcopy(self.rows)
            r = next(p for w in rows if w["stage"] == "wave" for p in w["records"] if p["event"] is event)
            r[key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(rows, self.meta)

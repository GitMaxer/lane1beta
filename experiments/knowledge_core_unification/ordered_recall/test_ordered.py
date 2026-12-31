"""Small contracts. None of these fixtures are native speech evidence."""
import unittest
from importlib.util import find_spec

import numpy as np

import design as d
from prompts import axis, parse


class TestPanel(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(d.validate(), dict(calls=416, presentations=176, responses=230))
        self.assertEqual(len(set(d.SEEDS)), 3)
        for i in range(4):
            for r in range(2):
                k = d.key(i, r)
                for w in range(4):
                    self.assertEqual(parse(d.single(i, r, w).prompt)[0].key, k)
                    t = d.pair(i, r, w)
                    self.assertEqual([x.key for x in parse(t.prompt)], [k, d.key(i, 1-r)])
                    self.assertEqual(t.answer, d.pair(i, 1-r, w).answer[::-1])

    def test_confusable(self):
        for prompt in ("", "John?", "In North who gave a note to Alice Alice?",
                       "At West who wrote to David, then Stay silent?", "Repeat Alice? Repeat David?"):
            with self.assertRaises(ValueError):
                parse(prompt)

    def test_geometry_source_only(self):
        rng = np.random.default_rng(128)
        sensory = {word: rng.normal(size=64) for word in d.PEOPLE}
        seen = []
        for i in range(4):
            for r in range(2):
                vectors = [axis(parse(d.single(i, r, w).prompt)[0], sensory.__getitem__) for w in range(4)]
                self.assertAlmostEqual(np.linalg.norm(vectors[0]), 1.)
                for v in vectors[1:]:
                    np.testing.assert_array_equal(vectors[0], v)
                seen.append(vectors[0])
        self.assertLess(float(np.max(np.abs(np.array(seen) @ np.transpose(seen)-np.eye(8)))), .9)


@unittest.skipUnless(find_spec("torch") is not None, "native CPU job only")
class TestNativeSeams(unittest.TestCase):
    def test_withdrawal(self):
        from access import allowed
        from evidence import observations
        bank, revoked = observations(), observations(revoke=True)
        for i in range(4):
            text = d.pair(i, 0, 3).prompt
            a, b = parse(text)
            self.assertEqual([allowed(bank, text, x) for x in (a, b)], ["QUALIFIED"]*2)
            self.assertEqual([allowed(revoked, text, x) for x in (a, b)], ["QUALIFIED", "UNKNOWN"])
        denied = next(ts for name, _, _, _, ts in d.blocks() if name == "denied")
        self.assertEqual([allowed(bank, t.prompt, parse(t.prompt)[0]) for t in denied],
                         ["UNKNOWN", "CONFLICT"])

    def test_post_cast(self):
        import torch
        from native import rotate
        a, b = torch.eye(64)[:2]
        for mode in d.TURNS:
            rec = {}
            v = rotate(a, b, mode, rec)
            self.assertAlmostEqual(float(v.norm()), 1., places=6)
            if mode.endswith("sham"):
                self.assertAlmostEqual(float(v @ b), 0., places=6)

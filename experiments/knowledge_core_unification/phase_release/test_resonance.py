import inspect
import unittest

import numpy as np

import inventory
from resonance import Field, bind, sham


class Contracts(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.m = np.eye(64)[:3]

    def test_inventory(self):
        inventory.validate()
        for seed in inventory.SOURCE:
            for mode, count in zip(inventory.MODES, (318, 141)):
                self.assertEqual(sum(len(ts) for mid in (True, False)
                                     for *_, ts in inventory.blocks(mode, seed, mid)), count)

    def test_fixed_shape_and_no_cursor(self):
        for inputs in ([], [(0, self.x)], [(0, self.x), (45, self.y)]):
            for m in bind(inputs):
                self.assertEqual(m.shape, (64, 64))
                np.testing.assert_allclose(np.linalg.norm(m, axis=0), 1.)
        self.assertEqual(list(inspect.signature(Field.read).parameters), ["self", "mixed"])
        self.assertEqual(list(inspect.signature(Field.commit).parameters), ["self", "encoded", "control"])
        with self.assertRaises(ValueError):
            bind([(0, self.x), (64, self.x)])

    def test_no_feedback_no_release(self):
        f = Field(*bind([(0, self.x)]))
        with self.assertRaises(RuntimeError):
            f.commit(self.x)
        first = f.read(self.m)[0]
        with self.assertRaises(RuntimeError):
            f.read(self.m)
        f.commit(self.y)
        np.testing.assert_array_equal(f.read(self.m)[0], first)
        f.commit(self.x)
        live, held, _ = f.read(self.m)
        self.assertGreater(self.m @ live, .99999)
        self.assertGreater(self.x @ held, .98)

    def test_occurrence_locality(self):
        for y in (self.x, self.y):
            f = Field(*bind([(0, self.x), (47, y)]))
            a, b, _ = f.read(self.m)
            np.testing.assert_array_equal(a, b)
            f.commit(self.x)
            self.assertGreater(f.read(self.m)[0] @ y, .98)
            f.commit(y)
            self.assertGreater(f.read(self.m)[0] @ self.m, .9999)

    def test_sham_and_silence(self):
        f = Field(*bind([]))
        live, held, _ = f.read(self.m)
        np.testing.assert_allclose(live, self.m, atol=1e-12)
        np.testing.assert_array_equal(sham(held, live), live)
        x = .8*self.x+.6*self.y
        v = sham(self.x, x)
        self.assertAlmostEqual(self.x @ v, .8)
        self.assertAlmostEqual(self.y @ v, 0.)
        self.assertAlmostEqual(np.linalg.norm(v), 1.)

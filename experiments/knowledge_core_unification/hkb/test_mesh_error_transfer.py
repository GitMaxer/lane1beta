"""Shadow effect updates must be source bound, reversible and query blind."""

import unittest
from dataclasses import replace

import numpy as np
from experiments.knowledge_core_unification.hkb import mesh_error_transfer as t


class Transfer(unittest.TestCase):
    def setUp(self):
        self.scope = ("lab", "generation")
        self.memory = t._EffectMemory(*self.scope)
        self.keys = np.zeros((2, 64))
        self.keys[1, 0] = 4
        self.base = np.zeros((2, 2, 5, 256))
        self.base[:, 1] = -1
        self.obs = []
        for j in range(2):
            for i, mode in enumerate(t.MODES):
                panel = np.full((7, 256), float(j))
                panel[2:] = [3 + 4 * j, 1][i]
                self.obs.append(t.Witness.measured(
                    "lab", mode, str(j), "group", "support", 3, panel
                ))

    def test_bounds_equivariance_and_degenerate_keys(self):
        z = np.zeros((3, 64))
        z[:, 0] = [-10, 1, 10]
        z[:, 1] = 100
        np.testing.assert_array_equal(t._project(self.keys, z), [0, 0.25, 1])
        np.testing.assert_array_equal(t._project(self.keys[::-1], z), [1, 0.75, 0])
        np.testing.assert_array_equal(t._project(self.keys * 0, z), [0.5] * 3)

    def test_reversible_operator_with_unchanged_withdrawal(self):
        query = self.keys.copy()
        query[:, 0] = [1, 3]
        original = self.memory.read(self.scope, query, self.base, expected=None)
        receipt = self.memory.acquire(self.scope, self.keys, self.base, self.obs)
        self.assertEqual(self.memory.allocation()[0], 21504)
        original_keys = self.keys.copy()
        self.keys.fill(0.0)

        def read(mode="segment"):
            return self.memory.read(self.scope, query, self.base, expected=receipt, mode=mode)

        np.testing.assert_array_equal(read()[:, 0, 0, 0], [2, 4])
        np.testing.assert_array_equal(read("swapped")[:, 0, 0, 0], [4, 2])
        np.testing.assert_array_equal(read("nearest")[:, 0, 0, 0], [1, 5])
        np.testing.assert_array_equal(read("mean")[:, 0, 0, 0], [3, 3])
        np.testing.assert_array_equal(read()[:, 1], original[:, 1])
        with self.assertRaises(ValueError):
            self.memory.acquire(self.scope, self.keys, self.base, self.obs)
        with self.assertRaises(ValueError):
            self.memory.read(("lab", "other"), query, self.base, expected=receipt)
        with self.assertRaises(ValueError):
            self.memory.revoke("unknown")
        self.memory.revoke(receipt)
        self.assertEqual(self.memory.allocation()[0], 0)
        with self.assertRaises(ValueError):
            read()
        np.testing.assert_array_equal(
            self.memory.read(self.scope, query, self.base, expected=None), original
        )

        fresh = self.memory.acquire(self.scope, original_keys, self.base, self.obs)
        self.assertNotEqual(fresh, receipt)
        with self.assertRaises(ValueError):
            read()

    def test_reject_foreign_unpaired_and_predicted_evidence(self):
        a = self.obs[0]
        for wrong in (
            replace(a, owner="other"), replace(a, source="other"),
            replace(a, group="other"), replace(a, partition="fit"),
            replace(a, context="withdraw"), replace(a, values=self.obs[2].values),
            self.base[0, 0],
        ):
            with self.assertRaises(ValueError):
                self.memory.acquire(self.scope, self.keys, self.base, [wrong, *self.obs[1:]])


if __name__ == "__main__":
    unittest.main()

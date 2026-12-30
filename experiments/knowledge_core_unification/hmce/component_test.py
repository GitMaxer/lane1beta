"""Small native CPU smoke. No dependence on recognition with a noisy cue."""

import unittest

from experiments.knowledge_core_unification.hmce.ca3_probe import run


class ComponentTests(unittest.TestCase):
    def test_equal_energy_and_role_binding(self):
        rows = run(16103, pairs=2)["rows"]
        self.assertEqual(len(rows), 36)
        self.assertLess(max(abs(r["energy"] - 1) for r in rows), 1e-5)
        for row in rows:
            self.assertEqual(row["alias"], row["mode"] == "symmetric")
            if row["mode"] == "hmce" and not row["noise"]:
                self.assertGreater(row["margins"]["pre"], 0)

"""Arithmetic, outcome isolation and archived controls for HKB-13."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_retention_contrast as c
from experiments.knowledge_core_unification.hkb.test_mesh_retention import fixture


class Contrast(unittest.TestCase):
    def test_alignment_and_scale_are_separate(self):
        raw = np.zeros((2, 2, 5, 256))
        target = raw.copy()
        target[:, 0] = 1
        for amplitude in (-1, 0, 1, 3):
            result = c._contrast(raw, raw, target * amplitude, target)
            self.assertAlmostEqual(result["alignment_credit"], 2 * amplitude)
            self.assertAlmostEqual(result["extra_energy"], amplitude**2)
            self.assertAlmostEqual(result["extra_cost"], (1 - amplitude) ** 2 - 1)
        with self.assertRaisesRegex(ValueError, "silent"):
            c._contrast(raw, raw, target, raw)

    def test_held_outcomes_do_not_enter_projections(self):
        data, meta = fixture()
        changed = data.copy()
        for row, w in zip(changed, meta["witnesses"], strict=True):
            if w["partition"] in c.HELD:
                row[c.CUT :] *= 2
        a, b = c.evaluate(data, meta), c.evaluate(changed, meta)
        self.assertEqual(a["prediction_sha"], b["prediction_sha"])
        self.assertEqual(a["verify"], b["verify"])
        self.assertLessEqual(max(a["support_max_error"].values()), 1e-9)
        for part in c.HELD:
            self.assertNotEqual(a[part]["scores"], b[part]["scores"])

    def test_archived_decomposition(self):
        folder = Path(__file__).with_name("mesh_evidence")
        reference = json.loads((folder / "retention.json").read_text(encoding="utf-8"))
        result = json.loads(
            (folder / "retention_contrast.json").read_text(encoding="utf-8")
        )
        traces = os.environ.get("HKB_RETENTION_TRACES")
        for seed, ref, record in zip(
            c.SEEDS, reference["records"], result, strict=True
        ):
            self.assertEqual(seed, record["seed"])
            self.assertEqual(ref["mesh_sha"], record["mesh_sha"])
            self.assertEqual(
                ref["stages"][-1]["prediction_sha"], record["prediction_sha"]
            )
            self.assertLessEqual(max(record["support_max_error"].values()), 1e-9)
            if traces:
                actual = c.evaluate(*c.load(Path(traces) / f"mesh-{seed}.npz"))
            for part in ("verify", *c.HELD):
                row = record[part]
                self.assertAlmostEqual(
                    row["extra_cost"], row["extra_energy"] - row["alignment_credit"]
                )
                self.assertEqual(
                    sum(row[k] for k in ("helped", "harmed", "unchanged")), row["pairs"]
                )
                if part in c.HELD:
                    for key, base in (("fixed", "fixed"), ("full", "retained")):
                        self.assertEqual(
                            row["scores"][key],
                            {
                                k: ref[part]["methods"][base][k]
                                for k in row["scores"][key]
                            },
                        )
                if traces:
                    for k in ("fixed", "full", "local"):
                        self.assertAlmostEqual(
                            row["scores"][k]["effect_error"],
                            actual[part]["scores"][k]["effect_error"],
                        )


if __name__ == "__main__":
    unittest.main()

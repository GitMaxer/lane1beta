"""Focused native component tests for the detached ATP/ADO probe."""
import unittest
import torch

from metabolic_probe import owner_audit, native_factorial, source_manifest

class MetabolicQualification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_native_source(self):
        self.assertEqual(len(source_manifest()),2)

    def test_held_load_trajectory_and_stationary_confound(self):
        rows=owner_audit()
        cases=[r for r in rows if r["kind"]=="physiology_advance"]
        self.assertEqual(len(cases),12)
        self.assertLess(max(v for r in cases for v in r["endpoint_errors"]),3e-15)
        self.assertLess(max(r["curve_error"] for r in cases),2e-15)
        self.assertEqual(rows[-1]["owner_sha256"],rows[-1]["restored_sha256"])

    def test_actual_native_frame_replay_and_independent_effects(self):
        rows=native_factorial(71,ticks=6)
        frames=[r for r in rows if r["kind"]=="actual_cortex_mesh_factorial"]
        self.assertEqual(len(frames),6)
        eventful=[r for r in frames if r["active_source_zones"]]
        self.assertTrue(eventful)
        self.assertTrue(any(max(r["ATP_max_effect_by_ADO"])>0 for r in eventful))
        self.assertTrue(any(max(r["ADO_max_effect_by_ATP"])>0 for r in eventful))
        for r in frames:
            self.assertEqual(len(r["arms"]),5)
            self.assertEqual(r["arms"][0]["mesh_state_sha256"],r["native_post_mesh_sha256"])
            self.assertTrue(all(a["restored_sha256"]==r["pre_mesh_sha256"] for a in r["arms"]))
            self.assertIsNotNone(r["wrong_zone"])
            self.assertEqual(r["wrong_zone"]["hashes"],r["arms"][0]["hashes"])
            if not r["active_source_zones"]:
                self.assertTrue(all(a["hashes"]==r["arms"][0]["hashes"] for a in r["arms"]))
        for key in ("mesh","chemistry","producer"):
            self.assertEqual(rows[-1][f"{key}_initial_sha256"],rows[-1][f"{key}_restored_sha256"])
        self.assertEqual(rows[-1]["caller_torch_rng_sha256"],rows[-1]["restored_torch_rng_sha256"])

if __name__=="__main__":
    unittest.main()

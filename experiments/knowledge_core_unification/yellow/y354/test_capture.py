import unittest
from types import SimpleNamespace
import torch,numpy as np
from .capture import current_feature
class Tests(unittest.TestCase):
    def test_inactive_and_event(self):
        x=torch.arange(128,dtype=torch.float32).reshape(1,-1)
        f=SimpleNamespace(tick_id=42,mesh_final_source=torch.zeros((1,128),dtype=torch.int32),basal_compartment_by_zone={0:x},active_zone_ids=(0,))
        u=current_feature(f);self.assertEqual(u.shape,(256,));np.testing.assert_array_equal(u[128:],0);self.assertAlmostEqual(float(np.linalg.norm(u)),1.)
        f.mesh_final_source.fill_(-2);self.assertIsNone(current_feature(f))
        f.mesh_final_source.fill_(1)
        with self.assertRaises(ValueError):current_feature(f)
    def test_malformed(self):
        with self.assertRaises(ValueError):current_feature(SimpleNamespace())
if __name__=='__main__':unittest.main()

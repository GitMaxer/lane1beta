"""Fixed context source group and detached pair-projection arithmetic."""
import unittest
import torch
from pair_guard import anchor
from projector_guard import directions

class TestPair(unittest.TestCase):
    def test_explicit_anchor_identity_across_A_B(self):
        self.assertEqual(anchor('A-3-0-train'),anchor('A-3-1-train'));self.assertEqual(anchor('A-3-0-train'),anchor('B-3-2-train'));self.assertNotEqual(anchor('A-3-0-train'),anchor('A-2-0-train'))
    def test_unqualified_source_refuses(self):
        for s in ('A-0-0-heldout','unknown','A-4-0-train','A-0-train'):
            with self.assertRaises(RuntimeError):anchor(s)
    def test_same_anchor_different_target_null_and_mass_sham(self):
        x=torch.tensor([1.,2.,3.,4.]);other=torch.tensor([1.,0.,0.,0.]);z,r=directions(x,[other],'stop_guard');q,s=directions(x,[other],'mass_sham');self.assertEqual(float(z@other),0.);self.assertAlmostEqual(float(z.norm()),float(q.norm()),places=5);self.assertEqual(r['rank'],s['rank'])
if __name__=='__main__':unittest.main()

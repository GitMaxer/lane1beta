import unittest
import numpy as np
import torch
from .projection import typed_mask,apply_mask,BLOCKS

class ProjectionTests(unittest.TestCase):
 def test_exact_complement_symmetry_and_capacity(self):
  m=typed_mask(11951);self.assertEqual(sum(m),258);n=0
  for d in BLOCKS:self.assertEqual(sum(m[n:n+d]),d//2);n+=d
  x=torch.randn(516);y=torch.randn(516);a=apply_mask(x,m,True,'phase_split');b=apply_mask(y,m,False,'phase_split');self.assertEqual(float(a@b),0.);self.assertTrue(torch.equal(a+apply_mask(x,m,False,'phase_split'),x))
  self.assertAlmostEqual(float(apply_mask(x,m,True,'phase_split')@y),float(x@apply_mask(y,m,True,'phase_split')),places=4)
 def test_control_and_zero(self):
  m=typed_mask(11951);x=torch.randn(516);self.assertTrue(torch.equal(apply_mask(x,m,True,'shared_half'),apply_mask(x,m,False,'shared_half')));self.assertTrue(torch.equal(apply_mask(x,m,True,'source_sham',False),apply_mask(x,m,False,'source_sham',False)))
  for phase in (True,False):self.assertTrue(torch.equal(apply_mask(torch.zeros_like(x),m,phase,'phase_split'),torch.zeros_like(x)))
 def test_non_oracle_requires_boolean_phase(self):
  with self.assertRaises(ValueError):apply_mask(torch.zeros(516),typed_mask(11951),1,'phase_split')

if __name__=='__main__':unittest.main()

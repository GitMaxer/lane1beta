import unittest,torch
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location("p06_native",Path(__file__).with_name("run.py"));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);release_bound=m.release_bound;TOL=m.TOL
class TestReleaseBound(unittest.TestCase):
 def test_harmful_parallel_restricts(self):
  # margin 2 dropping at rate 4: floor 1 => .25*.9
  scores=torch.tensor([[2.,0.,-1.]])
  lam,eff,b=release_bound(scores,torch.tensor([[1.]]),[0],torch.tensor([1.]),torch.tensor([-2.,2.,0.]),1.,[1.])
  self.assertAlmostEqual(lam,.225,places=7);self.assertEqual(eff,[1.]);self.assertEqual(b,0)
 def test_beneficial_parallel(self):
  lam,eff,b=release_bound(torch.tensor([[2.,0.]]),torch.tensor([[1.]]),[0],torch.tensor([1.]),torch.tensor([1.,-1.]),1.,[1.])
  self.assertEqual(lam,1.);self.assertEqual(b,0)
 def test_preexisting_below_floor(self):
  lam,eff,b=release_bound(torch.tensor([[1.,0.]]),torch.tensor([[1.]]),[0],torch.tensor([1.]),torch.tensor([-1.,1.]),1.,[2.])
  self.assertEqual(lam,0.);self.assertEqual(eff,[1.]);self.assertEqual(b,1)
 def test_all_rivals(self):
  lam,eff,b=release_bound(torch.tensor([[4.,2.,3.]]),torch.tensor([[1.]]),[0],torch.tensor([1.]),torch.tensor([-2.,1.,1.]),1.,[0.])
  self.assertAlmostEqual(lam,.3,places=7)

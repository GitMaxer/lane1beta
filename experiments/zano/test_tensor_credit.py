import unittest
import torch
from tensor_credit import credit

class Tests(unittest.TestCase):
    def run_credit(self,mod=1.,energy=1.,importance=0.,weight=0.,fast=0.,pre=1.):
        t=lambda x:torch.tensor([x],dtype=torch.float64)
        return credit(*map(t,[weight,0.,importance,fast,0.,pre,1.,mod,energy]))
    def test_gate(self): self.assertEqual(self.run_credit(mod=0)[0].item(),0)
    def test_energy(self): self.assertEqual(self.run_credit(energy=0)[0].item(),0)
    def test_sign(self): self.assertLess(self.run_credit(mod=-1)[0].item(),0)
    def test_delayed(self): self.assertGreater(self.run_credit(fast=.5,pre=0)[0].item(),0)
    def test_anchor(self): self.assertLess(self.run_credit(mod=0,importance=1,weight=.5)[0].item(),.5)
    def test_bound(self): self.assertEqual(self.run_credit(mod=1e6)[0].item(),1)

import unittest,torch
from native_phase_map import phase_mask
from native_identity_map import identity_mask
class PhaseMAPTests(unittest.TestCase):
 def test_position_not_target(self):
  base=identity_mask(516,'giver','north archive','partner','Ada','identity_context');x=torch.randn(516,generator=torch.Generator().manual_seed(7));a=phase_mask(516,'giver','north archive','partner','Ada',0,'identity_phase');b=phase_mask(516,'giver','north archive','partner','Ada',1,'identity_phase');c=phase_mask(516,'giver','north archive','partner','Ada',2,'identity_phase')
  self.assertTrue(torch.equal(base,a));self.assertFalse(torch.equal(a,b));self.assertFalse(torch.equal(b,c));self.assertTrue(torch.equal(x*b.to(x)*b.to(x),x));self.assertTrue(torch.equal(phase_mask(516,'giver','north archive','partner','Ada',100,'identity_context'),base))
if __name__=='__main__':unittest.main()

import unittest,torch,numpy as np,math
from conserved_gate import redistribute,choose_pairs

class TestGate(unittest.TestCase):
 def test_exact_common(self):
  raw=torch.tensor([[.125,.25,.375,.5,.75,1.]])
  h=[np.array([1.,2.,3.,4.,5.,6.]),np.array([7.,3.,5.,2.,1.,0.]),np.array([8.,4.,6.,1.,0.,2.])]
  amounts=[]
  for mode in ('static','temporal','permuted'):
   y,prop,app,pairs=redistribute(raw,h,3,mode);self.assertGreater(app,0);self.assertEqual(prop,app);self.assertEqual(math.fsum(raw[0].tolist()),math.fsum(y[0].tolist()));self.assertEqual(int((y!=raw).sum()),2);self.assertAlmostEqual(float((y-raw).abs().sum()),2*app,places=7);amounts.append(app)
  self.assertEqual(len(set(amounts)),1)
 def test_noop(self):
  x=torch.ones(1,6);h=[np.arange(6),np.arange(6)[::-1]]
  y,*_=redistribute(x,h,2,'observe');self.assertIs(y,x)
 def test_empty(self):
  x=torch.ones(1,6);y,_,a,_=redistribute(x,[np.ones(6)]*2,2,'temporal');self.assertIs(y,x);self.assertEqual(a,0)
 def test_invalid(self):
  with self.assertRaises(ValueError):choose_pairs(torch.full((1,6),-1.),[],0)
if __name__=='__main__':unittest.main()

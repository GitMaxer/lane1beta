import unittest,torch,numpy as np,math
from multi_pair_gate import redistribute,choose_pairs

class TestMulti(unittest.TestCase):
 def test_exact_disjoint_common(self):
  x=torch.linspace(.1,7.8,128).reshape(1,-1);g=np.random.default_rng(42);h=g.random((4,128));groups,amounts=choose_pairs(x,h,4)
  self.assertGreaterEqual(len(groups),8)
  for k,mode in enumerate(('static','temporal','permuted')):
   y,prop,app,pairs=redistribute(x,h,4,mode);self.assertEqual(prop,app);self.assertEqual(math.fsum(x[0].tolist()),math.fsum(y[0].tolist()));self.assertEqual(int((y!=x).sum()),2*len(groups));self.assertEqual(math.fsum(abs(a-b) for a,b in zip(x[0].tolist(),y[0].tolist())),2*app)
   used=set()
   for triplet,v in zip(groups,amounts):
    d,r=triplet[k];self.assertNotIn(d,used);self.assertNotIn(r,used);used.update((d,r));self.assertEqual(float(x[0,d])-float(y[0,d]),v);self.assertEqual(float(y[0,r])-float(x[0,r]),v);self.assertLessEqual(v,.15*float(x[0,d]))
 def test_noop_abstain(self):
  x=torch.ones(1,32);self.assertIs(redistribute(x,[np.ones(32)]*2,2,'temporal')[0],x)
 def test_observe(self):
  x=torch.ones(1,32);h=np.random.default_rng(2).random((4,32));self.assertIs(redistribute(x,h,4,'observe')[0],x)
 def test_invalid(self):
  with self.assertRaises(ValueError):choose_pairs(torch.full((1,6),-1.),[],0)
if __name__=='__main__':unittest.main()

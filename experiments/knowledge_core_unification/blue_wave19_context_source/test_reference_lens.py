import dataclasses,unittest,numpy as np
from .fixture import design,source_fixture
from .context_reference_lease import compile,encode,ALL
from .reference_lens import project,unproject
class LensTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  seed=11303;_,cls.s,_,_=design(seed);M,C,_,_=source_fixture(seed+17000);cls.lease=compile(cls.s,tuple(c[2]for c in C),seed)
 def test_all_typed_coordinates_roundtrip(self):
  for k in ALL:
   x=encode(self.s,self.lease,k)[1];z=project(self.s,self.lease,x,beta=.7);self.assertAlmostEqual(float(np.linalg.norm(z)),1.,places=10);self.assertLess(float(np.max(abs(unproject(self.s,self.lease,z,beta=.7)-x))),1e-10)
 def test_exact_source_authority_and_noninvertible_ablation(self):
  x=encode(self.s,self.lease,ALL[0])[1];bad=dataclasses.replace(self.lease,parent='bad')
  with self.assertRaises(ValueError):project(self.s,bad,x)
  y=project(self.s,self.lease,x,beta=1.)
  with self.assertRaises(ValueError):unproject(self.s,self.lease,y,beta=1.)
if __name__=='__main__':unittest.main()

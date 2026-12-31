import unittest
import numpy as np
from .mixture import mixture,Mix
from .charts import choose_topology
class TestMixture(unittest.TestCase):
 def test_probabilities_and_sealed_weights(self):
  r=np.random.default_rng(42);x=r.integers(0,3,size=(64,3));x[:,2]=(x[:,0]+x[:,1])%3;y=x.copy();y[:,2]=(y[:,2]+1)%3
  st=(((0,1,2),()),);f=mixture(x,np.vstack([x,y]),st,x[:24])[0]
  self.assertIsInstance(f,Mix);self.assertAlmostEqual(f.conditional().sum(),1);self.assertAlmostEqual(sum(f.mode[1:]),1);self.assertEqual(f.support.sum(),64)
 def test_immutable_mode(self):
  f=Mix((0,),(),(1,2,3),(1,2,3),('evidence_mixture',.5,.3,.2))
  self.assertAlmostEqual(f.conditional().sum(),1);self.assertRaises(Exception,setattr,f,'mode',('evidence_mixture',1.,0.,0.))
if __name__=='__main__':unittest.main()

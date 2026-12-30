import unittest
import numpy as np
from anchored_frame import frame,make_descriptor,read_descriptor
from octonion_extension import action
class Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42);self.a=np.zeros(64,dtype=np.float32);self.a[:24]=rng.normal(size=24);self.a/=np.linalg.norm(self.a.astype(np.float64));self.key=("scope","giver","person","Mia")
    def test_expanded_exact_frame(self):
        F,_=frame(self.a,self.key);self.assertEqual(F[:8].tobytes(),np.stack([action(self.a,i)for i in range(8)]).tobytes())
        G=F.astype(np.float64)@F.astype(np.float64).T
        self.assertLess(float(np.max(np.abs(G-np.eye(24)))),2e-7)
    def test_pinned_descriptor(self):
        d,F=make_descriptor(self.a,self.key);self.assertEqual(F.tobytes(),read_descriptor(self.a,self.key,d).tobytes())
        x=self.a.copy();x[:24]+=0.0001;x/=np.linalg.norm(x.astype(np.float64))
        with self.assertRaises(ValueError):read_descriptor(x,self.key,d)
        with self.assertRaises(ValueError):read_descriptor(self.a,("scope","giver","person","Ada"),d)
        Y=read_descriptor(x,self.key,d,perturbation_probe=True);self.assertGreater(float(np.min(np.sum(F*Y,axis=1))),.999)
    def test_reject_unsupported_capacity(self):
        with self.assertRaises(ValueError):frame(self.a,self.key,25)
        b=np.roll(self.a,24)
        with self.assertRaises(ValueError):frame(b,self.key,12)
if __name__=="__main__":unittest.main()

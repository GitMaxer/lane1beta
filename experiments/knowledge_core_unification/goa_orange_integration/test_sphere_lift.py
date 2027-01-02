import unittest
import numpy as np
from ziwago.memory.native_knowledge_core import Layout
from .sphere_lift import StereographicRoles

class TestSphere(unittest.TestCase):
    def test_exact_kernel_up_to_native_fp32(self):
        rng=np.random.default_rng(42);m=StereographicRoles(Layout(),(1.,2.,3.))
        for _ in range(10):
            x=rng.normal(size=(3,8));y=rng.normal(size=(3,8));a=m.lift(x);b=m.lift(y)
            self.assertEqual(len(np.concatenate(a.fields)),64)
            for i,(u,v,s)in enumerate(zip(x,y,m.scales)):
                u=u/s;v=v/s;ker=1.-2.*np.sum((u-v)**2)/((1.+u@u)*(1.+v@v))
                self.assertAlmostEqual(float(a.fields[i]@b.fields[i]),ker,places=6)
                self.assertAlmostEqual(float(np.linalg.norm(a.fields[i])),1.,places=6)
    def test_width_radius_and_nonfinite_refuse(self):
        m=StereographicRoles(Layout(),(1.,1.,1.))
        for x in (np.ones((3,16)),np.ones((3,8))*1e9,np.ones((3,8))*np.nan):
            with self.assertRaises(ValueError):m.lift(x)
if __name__=='__main__':unittest.main()

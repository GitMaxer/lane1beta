import unittest
import numpy as np
from .geometry import Geometry,Reader,Frame,ARMS
from .fast import LazyReader,WalshGeometry,fwht
class Contract(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(1337);self.g=Geometry(2027)
        self.x=self.rng.normal(size=(27,3,64));self.y=np.arange(27)%3
    def test_equal_budgets_and_immutable_ingress(self):
        for width in (256,512):
            for mode in ARMS:
                f=[self.g.frame(x,mode) for x in self.x]
                r=Reader.fit(self.g,mode,width,f[:18],self.y[:18],f[18:24],self.y[18:24])
                self.assertEqual(r.weights.size,width*3)
                self.assertEqual(r.nbytes,(width*3+65*8)*4)
                p=f[24].digest
                for chemistry in ((1.,0.),(.71,.2)):
                    for k in (1,3,8):
                        s,j,g=r.read(f[24],k,*chemistry)
                        self.assertEqual(len(j),k);self.assertEqual(len(set(j)),k)
                        self.assertAlmostEqual(g.sum(),1.)
                        self.assertTrue(np.all(s[np.setdiff1d(np.arange(8),j)]==0))
                        self.assertEqual(f[24].digest,p)
                with self.assertRaises(ValueError):f[24].h[0]=0
    def test_walsh_inverse_and_role_binding(self):
        v=self.rng.normal(size=64)
        np.testing.assert_allclose(fwht(fwht(v)),v,atol=1e-14)
        for p,s in zip(self.g.perm,self.g.sign):
            z=v[p]*s;v2=np.empty(64);v2[p]=z*s
            np.testing.assert_array_equal(v2,v)
        f=self.g.frame(self.x[0],'factorized');np.testing.assert_array_equal(f.h,self.g.factors_roundtrip(f))
    def test_lazy_exact(self):
        for geo in (self.g,WalshGeometry(2027)):
            f=[geo.frame(x,'factorized') for x in self.x]
            for width in (256,512):
                r=Reader.fit(geo,'factorized',width,f[:18],self.y[:18],f[18:24],self.y[18:24])
                q=LazyReader(geo,'factorized',width,r.weights,r.gate)
                for x in f[24:]:
                    for k in (1,3,8):
                        for p in ('uniform','adaptive','permuted'):
                            for a,b in zip(r.read(x,k,policy=p),q.read(x,k,policy=p)):
                                np.testing.assert_array_equal(a,b)
    def test_fail_closed(self):
        with self.assertRaises(ValueError):Frame(np.ones(63),'embedded')
        with self.assertRaises(ValueError):Frame(np.full(64,np.nan),'embedded')
        f=[self.g.frame(x,'embedded') for x in self.x]
        r=Reader.fit(self.g,'embedded',512,f[:18],self.y[:18],f[18:24],self.y[18:24])
        with self.assertRaises(ValueError):r.read(self.g.frame(self.x[0],'external'))
        with self.assertRaises(ValueError):r.read(f[24],0)
        with self.assertRaises(ValueError):r.read(f[24],3,energy=float('nan'))
if __name__=='__main__':unittest.main()

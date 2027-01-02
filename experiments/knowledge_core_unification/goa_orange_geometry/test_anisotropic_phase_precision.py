import itertools,unittest
import numpy as np
from .anisotropic_phase_precision import *
from .anisotropic_phase_precision import _gain

class TestAnisotropicPhasePrecision(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.q=r.uniform(-20,20,(19,32));self.a=r.uniform(-20,20,(19,32));self.b=r.uniform(-20,20,(19,32))
    def test_exact_containment_and_rank(self):
        ea=exact(self.q,self.a);eb=exact(self.q,self.b)
        for bits in (1,2,4,8):
            k=np.full(32,bits,np.int64);al,ah,_=static_read(self.q,self.a,k);bl,bh,_=static_read(self.q,self.b,k)
            self.assertTrue(np.all((al<=ea)&(ea<=ah)&(bl<=eb)&(eb<=bh)))
            p=rank(al,ah,bl,bh);self.assertTrue(np.all((p==0)|(p==np.sign(ea-eb))))
    def test_phase_wrap_and_endpoints(self):
        q=np.array([[0.,.5,-1.,1.,.25,.75]])
        p=np.array([[1.,-.5,0.,0.,-.75,-.25]])
        k=np.arange(1,7)
        lo,hi,c=static_read(q,p,k)
        self.assertAlmostEqual(float(exact(q,p)[0]),1.)
        self.assertTrue(lo[0]<=1<=hi[0])
    def test_dp_exact_bruteforce(self):
        r=np.random.default_rng(7);C=r.uniform(0,1,(4,8));T=13
        k,val=optimum(C,T)
        want=min(sum(C[i,b-1]for i,b in enumerate(x))for x in itertools.product(range(1,9),repeat=4)if sum(x)==T)
        self.assertEqual(k.sum(),T);self.assertAlmostEqual(val,want,places=13)
    def test_fit_book_budget(self):
        g=np.repeat([1,2],[9,10]);t=np.where(np.arange(19)%2,1,-1)
        p,m=allocation_costs(self.q,self.a,self.b,g,t)
        self.assertEqual(p.shape,(32,8));self.assertEqual(m.shape,(32,8))
        r=np.random.default_rng(1)
        for b in (2,3,4):
            A=fit_allocations(r.normal(size=(32,6)),p,m,b,7)
            for k in A.values():self.assertEqual(k.sum(),b*32)
    def test_progressive_budget_prefix_and_containment(self):
        for total in (32,96,128):
            l,h,c,k=progressive_read(self.q,self.a,total)
            self.assertTrue(np.all(k.sum(1)==total))
            np.testing.assert_array_equal(c,codes(self.a,k))
            self.assertTrue(np.all((l<=exact(self.q,self.a))&(exact(self.q,self.a)<=h)))
            z,z2=aggregate(*read_bounds(self.q,c,k));np.testing.assert_array_equal(l,z);np.testing.assert_array_equal(h,z2)
    def test_schedule_does_not_read_candidate(self):
        q=np.array([[.15,.42,.81,.9]]);k=np.ones((1,4),int)
        p=np.array([[.06,.22,.71,.99]]);r=np.array([[.49,.38,.55,.51]])
        c1=codes(p,k);c2=codes(r,k);np.testing.assert_array_equal(c1,c2)
        g1=_gain(q,c1,k,*read_bounds(q,c1,k));g2=_gain(q,c2,k,*read_bounds(q,c2,k))
        np.testing.assert_array_equal(g1,g2)
    def test_pack_roundtrip(self):
        k=np.arange(1,9);c=np.array([1,2,5,7,9,13,35,77])
        raw=pack(c,k);self.assertEqual(len(raw),5);np.testing.assert_array_equal(unpack(raw,k),c)
        with self.assertRaises(ValueError):unpack(bytes([255])+raw[1:],k)
    def test_invalid(self):
        with self.assertRaises(ValueError):read_bounds(self.q,np.full_like(self.q,10,dtype=int),np.full(32,2))
        with self.assertRaises(ValueError):codes(self.a,np.zeros(32,int))
        with self.assertRaises(ValueError):progressive_read(self.q,self.a,31)
        with self.assertRaises(ValueError):optimum(np.ones((4,8)),33)

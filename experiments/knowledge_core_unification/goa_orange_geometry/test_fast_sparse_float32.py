import unittest,numpy as np
from scipy import sparse
from .fast_sparse_float32 import *
class TestFastSparse(unittest.TestCase):
    def test_exact_bounds(self):
        r=np.random.default_rng(42);w=r.normal(size=(5,2049));b=r.normal(size=5);x=sparse.random(100,2049,density=.08,random_state=8,format='csr',dtype=np.float64);x.sort_indices()
        m=pack(w,b,np.arange(5),5);a=score32(m,x);ref=x@w.T+b
        self.assertTrue(np.all(ref>=a.lower));self.assertTrue(np.all(ref<=a.upper))
        self.assertTrue(np.all(a.winner[a.certified]==np.argmax(ref,axis=1)[a.certified]))
        self.assertTrue(m.packed.flags.c_contiguous);self.assertEqual(m.packed.dtype,np.float32)
    def test_negative_and_cancellation(self):
        r=np.random.default_rng(413);w=r.normal(size=(3,1025))*1e5;w[1]=w[0];w[1,-1]=np.nextafter(w[0,-1],np.inf);b=np.array([1e-10,1e-10,-1e-10]);x=sparse.csr_matrix(r.choice([-1.,0.,1.],size=(31,1025)))
        m=pack(w,b,np.arange(3),3);a=score32(m,x);ref=x@w.T+b
        self.assertTrue(np.all(ref>=a.lower));self.assertTrue(np.all(ref<=a.upper))
        self.assertTrue(np.all(a.winner[a.certified]==np.argmax(ref,axis=1)[a.certified]))
        self.assertFalse(a.certified.all())
    def test_empty_tied_and_subnormal(self):
        m=pack(np.full((2,3),np.nextafter(0.,1.)),np.zeros(2),np.array([0,2]),3);a=score32(m,sparse.csr_matrix(np.ones((2,3))))
        self.assertFalse(a.certified.any());self.assertTrue(np.all(a.lower[:,[0,2]]<=3*np.nextafter(0.,1.)))
        self.assertTrue(np.all(a.upper[:,[0,2]]>=3*np.nextafter(0.,1.)))
        a=score32(m,sparse.csr_matrix((2,3),dtype=float));self.assertFalse(a.certified.any())

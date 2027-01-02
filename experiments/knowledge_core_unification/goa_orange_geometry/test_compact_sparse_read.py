import unittest,numpy as np
from scipy import sparse
from .compact_sparse_read import *
class TestCompactSparse(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.w=r.normal(size=(4,513));self.b=r.normal(size=4);self.classes=np.array([0,2,3,5]);self.x=sparse.random(100,513,density=.1,random_state=8,format='csr',dtype=np.float64)
        self.x.sort_indices()
    def test_bounds_and_winner(self):
        for mode in ('int4','int8','float32'):
            m=compress(self.w,self.b,self.classes,6,mode,128);a=score(m,self.x)
            ref=self.x@self.w.T+self.b
            self.assertTrue(np.all(ref>=a.lower[:,self.classes]));self.assertTrue(np.all(ref<=a.upper[:,self.classes]))
            np.testing.assert_array_equal(a.winner[a.certified],self.classes[ref.argmax(1)][a.certified])
            self.assertEqual(m.source_digest,fingerprint(self.w,self.b,self.classes))
    def test_packed_nibbles(self):
        m=compress(self.w[:3],self.b[:3],self.classes[:3],6,'int4',128)
        self.assertEqual(m.packed.nbytes,(3*513+1)//2)
    def test_tied_refuses(self):
        w=np.ones((2,3));m=compress(w,np.zeros(2),np.array([0,1]),2,'float32')
        a=score(m,sparse.csr_matrix(np.ones((1,3))));self.assertFalse(a.certified[0])
    def test_zero_empty_rows(self):
        m=compress(self.w,self.b,self.classes,6,'int8')
        a=score(m,sparse.csr_matrix((2,513),dtype=float));self.assertTrue(a.certified.all())
        np.testing.assert_array_equal(a.winner,np.repeat(self.classes[np.argmax(self.b)],2))
    def test_nonfinite_and_noncanonical(self):
        w=self.w.copy();w[0,0]=np.inf
        with self.assertRaises(ValueError):compress(w,self.b,self.classes,6,'int8')
        m=compress(self.w,self.b,self.classes,6,'int8')
        x=self.x.copy();x.data[0]=np.nan
        with self.assertRaises(ValueError):score(m,x)
    def test_underflow(self):
        w=np.full((2,3),np.nextafter(0.,1.));m=compress(w,np.zeros(2),np.array([0,1]),2,'int8')
        a=score(m,sparse.csr_matrix(np.ones((1,3))))
        self.assertTrue(np.all(a.lower<=3*w[0,0]));self.assertTrue(np.all(a.upper>=3*w[0,0]))
        self.assertFalse(a.certified[0])
    def test_signed_cancellation_adversarial(self):
        r=np.random.default_rng(413);w=r.normal(size=(3,1025))*1e5
        w[1]=w[0];w[1,-1]=np.nextafter(w[0,-1],np.inf);b=np.array([1e-10,1e-10,-1e-10])
        x=sparse.csr_matrix(r.choice([-1.,0.,1.],size=(31,1025)))
        ref=x@w.T+b
        for mode in ('float32','int8','int4'):
            m=compress(w,b,np.arange(3),3,mode,128);a=score(m,x)
            self.assertTrue(np.all(ref>=a.lower));self.assertTrue(np.all(ref<=a.upper))
            self.assertTrue(np.all(a.winner[a.certified]==np.argmax(ref,axis=1)[a.certified]))

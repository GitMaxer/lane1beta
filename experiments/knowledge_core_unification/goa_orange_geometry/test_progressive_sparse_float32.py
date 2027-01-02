import unittest,numpy as np
from scipy import sparse
from .progressive_sparse_float32 import *
class TestProgressiveSparse(unittest.TestCase):
    def test_shared_and_exact(self):
        r=np.random.default_rng(42);w=r.normal(size=(5,2049));w[1]=w[0];w[1,-1]+=1e-10;b=r.normal(size=5);b[1]=b[0];x=sparse.random(100,2049,density=.08,random_state=8,format='csr',dtype=np.float64);x.sort_indices()
        m=pack_progressive(w,b,np.arange(5),5);q=read(m,x);a=q.output;ref=x@w.T+b
        self.assertTrue(np.shares_memory(m.fast.packed,m.refinement().packed))
        self.assertTrue(np.all(ref>=a.lower));self.assertTrue(np.all(ref<=a.upper))
        self.assertTrue(np.all(a.winner[a.certified]==np.argmax(ref,axis=1)[a.certified]))
        self.assertEqual(q.refined_rows,np.sum(~q.initial_certified))
        self.assertTrue(np.all(a.certified[q.initial_certified]))

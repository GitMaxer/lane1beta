import unittest
import numpy as np
from rs_histogram import RSHistogram,Q
from hadamard_pointer import fwht
class RS(unittest.TestCase):
    def test_exact_linear_histogram_and_recovery(self):
        r=RSHistogram();g=np.random.default_rng(42)
        for a,b in zip(g.integers(0,1000,20),g.integers(0,1000,20)):
            x=r.symbols([int(a),int(b),int(a)^int(b)])
            np.testing.assert_array_equal(x[0]^x[1],x[2])
            if a!=b:self.assertLessEqual(int(np.count_nonzero(x[0]==x[1])),2)
        for u,s in ((4,0),(8,2),(16,4),(24,4),(30,0)):
            ids=g.choice(r.vocab,u,replace=False);items={int(i):int(g.integers(1,5))for i in ids};n=sum(items.values())
            t=r.trace(items);h,valid=r.hist_from_trace(t,n)
            np.testing.assert_array_equal(h,r.histogram(items));self.assertTrue(valid.all())
            for row in g.choice(Q,s,replace=False):
                h[row]=g.multinomial(n,np.full(Q,1/Q))
            got,_=r.recover(h,valid,n,u,s);oracle,_=r.recover(h,valid,n,u,s,scan=True)
            self.assertEqual(got,items);self.assertEqual(oracle,items)
    def test_refusal_and_erasure(self):
        r=RSHistogram();items={1:3,123:2,40000:1};t=r.trace(items);t[3,5]+=1
        h,valid=r.hist_from_trace(t,6);self.assertEqual(int(valid.sum()),63)
        self.assertEqual(r.recover(h,valid,6,3,0)[0],items)
        with self.assertRaises(ValueError):r.recover(h,valid,6,3,16)
        with self.assertRaises(ValueError):r.recover(h,valid,7,3,0)

import unittest
import numpy as np
from receptivity import *
from geometry import proposal_pack

class Tests(unittest.TestCase):
    def test_symmetric_headroom(self):
        mu=np.array([0.,.1,-.1,10.,0.]);sd=np.full(5,.03);r=np.full(5,.05);open=np.array([1,1,1,1,0])
        w=headroom_weights(mu,sd,r,open)
        self.assertAlmostEqual(w[0],1.);self.assertEqual(w[1],w[2]);self.assertGreater(w[0],w[1]);self.assertEqual(w[3],w[4]);self.assertEqual(w[4],.1)
    def test_exact_unweighted_and_duplicate(self):
        rng=np.random.default_rng(42)
        for i in range(64):
            n=64;g=rng.uniform(.15,1.8,n);a=rng.normal(size=(n,7));b=rng.normal(size=7)
            f=rng.normal(size=(n,64));c=rng.normal(size=(7,64))*(np.arange(64)%7==np.arange(7)[:,None])
            z=np.zeros(7);s={k:(k,z) for k in ("full","role","dual","wrong","random")};s["again"]=("dual",z)
            r=rng.normal(size=n)
            x,t,d=proposal_pack(g,a,b,f,c,s,r)
            y,u,e=weighted_pack(g,a,b,f,c,s,r,np.ones(n))
            self.assertEqual(t,u);self.assertEqual(d,e)
            for k in x:np.testing.assert_array_equal(x[k],y[k])
            w=rng.uniform(.1,1.,n);s["weighted"]=("dual_sus",z)
            y,t,e=weighted_pack(g,a,b,f,c,s,r,w)
            for k in y:
                self.assertTrue(((y[k]>=0)&(y[k]<=8)).all())
                self.assertAlmostEqual(y[k].astype(float).sum(),g.sum(),places=5)
            if t:self.assertLess(max(e.values())-min(e.values()),2e-6)
    def test_variance_and_reach_broaden(self):
        mu=np.array([.6]);o=np.array([True])
        self.assertGreater(headroom_weights(mu,[.5],[.1],o)[0],headroom_weights(mu,[.05],[.1],o)[0])
        self.assertGreater(headroom_weights(mu,[.1],[.5],o)[0],headroom_weights(mu,[.1],[.05],o)[0])

if __name__=="__main__":unittest.main()

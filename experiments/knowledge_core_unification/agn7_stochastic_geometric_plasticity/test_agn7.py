import unittest
import numpy as np
from geometry import *
from plasticity import *

class Contracts(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);n=64
        self.g=np.linspace(.7,1.3,n);self.alpha=r.normal(size=(n,7))
        self.branch=r.normal(size=7);self.ff=r.normal(size=(n,64))
        self.contacts=np.zeros((7,64))
        for i in range(64):self.contacts[i%7,i]=r.normal()
        self.rnd=r.normal(size=n)
    def test_role_context_orthogonality(self):
        u=unit(centered(self.g));r=tangent(self.alpha[:,0],u);c=self.alpha[:,1]
        d=dual_tangent(r,c,u)
        self.assertAlmostEqual(float(d@r),np.sqrt(1-CONTEXT_AMPLITUDE**2),places=12)
        self.assertAlmostEqual(float(d@u),0,places=12);self.assertAlmostEqual(d.sum(),0,places=12)
        self.assertAlmostEqual(float(np.linalg.norm(d)),1,places=12)
    def test_shared_angle(self):
        spec={k:(k,np.zeros(7)) for k in ("full","role","dual","wrong","random")}
        y,t,d=proposal_pack(self.g,self.alpha,self.branch,self.ff,self.contacts,spec,self.rnd)
        self.assertGreater(t,0)
        self.assertEqual(len(y),5)
        for k,r in y.items():
            self.assertTrue(((r>=0)&(r<=8)).all())
            self.assertAlmostEqual(float(r.astype(float).sum()),self.g.sum(),places=5)
            self.assertAlmostEqual(float(np.linalg.norm(r.astype(float)-self.g)),d[k],places=10)
        self.assertLess(max(d.values())-min(d.values()),1e-6)
    def test_degenerate_no_invention(self):
        spec={"role":("role",np.zeros(7)),"random":("random",np.zeros(7))}
        y,t,d=proposal_pack(self.g,self.alpha,self.branch*0,self.ff,self.contacts*0,spec,self.rnd)
        self.assertEqual(t,0)
        for v in y.values():np.testing.assert_array_equal(v,self.g.astype(np.float32))
    def test_role_reward(self):
        a=np.array([[[1,0,0,1]],[[0,1,0,1]],[[1,0,1,0]],[[0,1,1,0]]])
        good,_=contrast_scores(a)
        opposite,_=contrast_scores(a[[0,1,3,2]])
        same_rate=np.array([[[1,1,1,1]],[[0,0,0,0]],[[1,1,1,1]],[[0,0,0,0]]])
        rate,_=contrast_scores(same_rate)
        self.assertGreater(good[0],0);self.assertGreater(good[0],opposite[0]);self.assertGreater(good[0],rate[0])
        self.assertEqual(context_retention(a,a),(4,4))
    def test_causal_gating(self):
        base=np.zeros((2,7));p=perturbation(2,17)
        row=dict(base=(np.zeros(2),np.zeros(2)),plus=(np.array([.1,.1]),np.array([2,2])),
                 minus=(np.array([-.1,-.1]),np.array([2,2])),chemistry=np.array([.8,0.]))
        out,r=elect(base,p,[row,row])
        self.assertGreater(np.linalg.norm(out[0]),0);self.assertEqual(np.linalg.norm(out[1]),0)
        no,_=elect(base,p,[row]);np.testing.assert_array_equal(no,base)
        self.assertAlmostEqual(np.linalg.norm(out-base),np.linalg.norm(permute_delta(base,out)-base))
        for g in (ROLE,CONTEXT):np.testing.assert_allclose(out[:,g].sum(-1),0,atol=1e-15)
    def test_gate_independent(self):
        ok,_=gate([0.,0.],[.1,0.],3,3,True);self.assertTrue(ok)
        for a,b,o in [(2,3,True),(3,3,False)]:
            ok,_=gate([0.,0.],[.1,0.],a,b,o);self.assertFalse(ok)
        ok,_=gate([.1,0.],[.0,0.],0,0,True);self.assertFalse(ok)

if __name__=="__main__":unittest.main()

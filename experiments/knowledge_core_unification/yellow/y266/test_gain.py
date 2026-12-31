import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,orthogonal,sample
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from .gain import GainPlan

def fixture(seed,width,curve):
    rng=np.random.default_rng(seed);r=8
    u=np.linalg.qr(rng.normal(size=(width,r)))[0]
    theta=learn_theta(width,r,pairs(rng,u,orthogonal(rng,r),'basis','r','basis',48));m=Memory(theta)
    A=rng.normal(size=(r,r));A*=.22/np.linalg.norm(A,2)
    B=rng.normal(size=(r,r));B*=.35/np.linalg.norm(B,2)
    C=rng.normal(size=(r,r));C*=curve/max(np.linalg.norm(C,2),1e-15)
    def op(g):return A+g*B+np.sin(2*np.pi*g)*C
    def act(x,g):return x+(x@u@op(g))@u.T
    def rows(g,n,role,tag):
        out=[]
        for i in range(n):
            x=sample(rng,u);out.append(Pair('ctx',role,tag+'g'+str(i),tag+'s'+str(i),0,x,act(x,g)))
        return tuple(out)
    knots=((0.,'gain0'),(.5,'gain1'),(1.,'gain2'))
    for i,(g,k) in enumerate(knots):
        for p in rows(g,64,k,'f'+str(i)):assert m.acquire(p)
        assert m.certify('ctx',k,rows(g,48,k,'v'+str(i))).passed
    cal=[]
    for i,g in enumerate((.125,.375,.625,.875)):
        cal.extend((g,p) for p in rows(g,16,'gain-cal','c'+str(i)))
    plan=GainPlan.compile(m,'ctx',knots,tuple(cal));assert plan is not None
    return rng,u,m,plan,tuple(cal),act

class GainTests(unittest.TestCase):
    def test_linear_current_and_endpoint(self):
        for width in (256,512):
            rng,u,m,p,cal,act=fixture(21561,width,0.);self.assertTrue(p.qualified)
            x=sample(rng,u)
            for g,k in p.knots:
                status,y=p.read(x,g);np.testing.assert_array_equal(y,m.read(x,'ctx',k).vector)
            status,y=p.read(x,.25);np.testing.assert_allclose(y,act(x,.25),atol=1e-8,rtol=0.)
            self.assertEqual(p.read(x*100,.25)[0],'outside_support')
            self.assertEqual(replace(p,qualified=False).read(x,.25)[0],'stale')
            z=sample(rng,u);self.assertIsNotNone(m.acquire(Pair('other','protected','new-group','new-source',0,z,z)))
            self.assertTrue(p.current());self.assertIsNotNone(p.read(x,.25)[1])
            a=m.active('ctx','gain1')[0];m.revoke(a.pin);self.assertEqual(p.read(x,.25)[0],'stale')
    def test_curvature_and_no_leakage(self):
        rng,u,m,p,cal,act=fixture(21563,256,.8);self.assertFalse(p.qualified)
        self.assertEqual(p.read(sample(rng,u),.25)[0],'unqualified_gain_law')
        with self.assertRaises(ValueError):GainPlan.compile(m,'ctx',p.knots,cal+cal[:1])
if __name__=='__main__':unittest.main()

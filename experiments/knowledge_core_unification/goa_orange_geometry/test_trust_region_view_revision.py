import unittest
import numpy as np
from .trust_region_view_revision import *
from .benchmark_trust_region_view_revision import match_credits,evidence_rows

class TestTrustRegionViewRevision(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(27,D));self.y=r.normal(size=(27,D));self.g=np.repeat([1,2,3],9)
        self.q=r.normal(size=(17,D));self.t=r.normal(size=(17,D));self.w=np.full(17,1/17)
    def test_metric_gradients(self):
        r=np.random.default_rng(3);theta=r.normal(scale=.1,size=D);anchor=np.zeros(D);dx=(self.q[:,None]-self.x[None,:])**2
        for kind in ('neighbor','krr'):
            b=fit_backend(self.x,self.y,self.g,kind,2.,.1);args=(anchor,b,dx,self.t,self.w)
            f,g=loss_grad(theta,*args);fd=[]
            for j in range(D):
                d=np.zeros(D);d[j]=1e-6;fd.append((loss_grad(theta+d,*args)[0]-loss_grad(theta-d,*args)[0])/2e-6)
            np.testing.assert_allclose(g,fd,rtol=3e-5,atol=2e-7)
    def test_exact_gate_protection(self):
        rng=np.random.default_rng(13);theta=rng.normal(scale=.2,size=D);proposal=theta+rng.normal(scale=.2,size=D);g=np.arange(len(self.q))%2==0
        for kind in ('neighbor','krr'):
            b=fit_backend(self.x,self.y,self.g,kind,2.,.1);base=b.predict(self.q,theta)
            p=apply_metric(b,self.q,theta,proposal,g,.5)
            self.assertEqual(p[~g].tobytes(),base[~g].tobytes())
            z=apply_residual(base,proposal,g,.5)
            self.assertEqual(z[~g].tobytes(),base[~g].tobytes())
    def test_source_zone(self):
        new=self.q[:4];cg=np.arange(len(self.q));a=np.arange(len(self.q))<4
        c,r,opts=zone_fit(new,self.q,cg,a)
        self.assertTrue(source_gate(new,c,r).all())
        self.assertEqual(len(opts),5)
    def test_trust_region_guard(self):
        g=np.arange(12);a=g<4;gate=np.ones(12,bool);y=np.zeros((12,D));base=np.ones((12,D))*.1
        # Revision could benefit new, but large old drift exceeds guard.
        delta=np.ones((12,D))*2;delta[a]=-.1
        p=lambda x:base+x*delta
        best,rows=trust_choice(p,base,y,g,a,gate)
        self.assertEqual(best['alpha'],0.)
        self.assertTrue(rows[0]['feasible']);self.assertFalse(rows[-1]['feasible'])
    def test_residual_closed_form(self):
        p=np.zeros_like(self.t);b=residual_proposal(p,self.t,self.w);np.testing.assert_allclose(b,self.t.mean(0)/(1+REG))
        self.assertEqual(b.nbytes,D*8)
    def test_same_actor_match_and_equal_dose(self):
        z=np.array([[0.]*D,[.2]*D,[2.]*D,[.1]*D,[.3]*D,[3.]*D])
        actors=np.array([1,1,1,2,2,2]);acts=np.array(['X','A','B','X','A','B'])
        new=np.array([0,3]);m=acts!='X';gate=np.array([1,1,0,1,1,0],bool)
        ix=match_credits(z,actors,acts,new,m,gate);np.testing.assert_array_equal(ix,[1,4])
        old=np.array([2,5]);y=np.arange(6*D,dtype=float).reshape(6,D)
        a,b,w=evidence_rows(z,y,actors,old,new,ix,'actual')
        q,c,v=evidence_rows(z,y,actors,old,new,ix,'shuffled')
        np.testing.assert_array_equal(a,q);np.testing.assert_array_equal(w,v)
        np.testing.assert_array_equal(c[-2:],b[-2:][::-1]);self.assertEqual(len(a),len(q))
    def test_no_new_zero_residual(self):
        p=self.t.copy();np.testing.assert_array_equal(residual_proposal(p,p,self.w),np.zeros(D))
    def test_invalid(self):
        with self.assertRaises(ValueError):source_gate(self.q,np.zeros(D),-1)
        with self.assertRaises(ValueError):fit_backend(self.x,self.y[:-1],self.g,'neighbor',2.)

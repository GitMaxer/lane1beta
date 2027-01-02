import unittest
import numpy as np
from .local_contrastive_revision import *

class TestLocalContrastiveRevision(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.X=r.normal(size=(18,D));self.Y=self.X+r.normal(scale=.2,size=(18,D));self.g=np.repeat([1,2,3],6);self.a=np.tile(list('ABCDEF'),3)
        self.inv=make_inventory(self.X,self.Y,self.g,self.a,np.arange(18),np.ones(18,bool),7)
        self.base=np.r_[np.eye(D).ravel(),np.ones(D)];self.w=group_weights(self.g);self.s=global_score(self.inv,self.base)
    def test_explicit_same_actor_candidates_and_actual_match(self):
        i=self.inv
        for j in range(len(i.x)):
            self.assertTrue(np.all(self.g[i.candidate_ids[j,i.mask[j]]]==i.actor[j]))
            self.assertEqual(i.candidate_ids[j,i.t[j]],i.ids[j])
        sham,n=shuffle_positive(i);self.assertEqual(n,len(i.x));np.testing.assert_array_equal(sham.candidate_ids,i.candidate_ids)
        self.assertTrue(np.all(sham.t!=i.t))
    def test_linear_gradient(self):
        rng=np.random.default_rng(4)
        for mode in ('diag','bias','bias_linear'):
            F=local_features(self.inv,mode);theta=rng.normal(scale=.1,size=F.shape[-1]);args=(F,self.s,self.inv.mask,self.inv.t,self.w,np.zeros_like(theta),.01);f,g=linear_objective(theta,*args)
            fd=[]
            for j in range(len(theta)):
                d=np.zeros_like(theta);d[j]=1e-6;fd.append((linear_objective(theta+d,*args)[0]-linear_objective(theta-d,*args)[0])/2e-6)
            np.testing.assert_allclose(g,fd,rtol=3e-5,atol=2e-7)
    def test_rank_gradient(self):
        rng=np.random.default_rng(5);theta=rng.normal(scale=.1,size=2*D);args=(self.inv,self.s,self.w,.01)
        f,g=rank_objective(theta,*args);fd=[]
        for j in range(len(theta)):
            d=np.zeros_like(theta);d[j]=1e-6;fd.append((rank_objective(theta+d,*args)[0]-rank_objective(theta-d,*args)[0])/2e-6)
        np.testing.assert_allclose(g,fd,rtol=3e-5,atol=2e-7)
    def test_equal_budget_and_penalty(self):
        for mode in MODES:
            t,st=fit_local(self.inv,self.base,self.w,mode,.01,7)
            self.assertEqual(t.nbytes,(12 if mode in ('bias_linear','matched_simple')else 24)*8)
            if mode in ('diag','bias'):self.assertTrue(np.all(self.base[-D:]+t[D:]>=0))
            if mode=='rank1':self.assertLess(np.linalg.norm(t[:D]),2.);self.assertLess(np.linalg.norm(t[D:]),2.)
    def test_protected_scores_and_ranks(self):
        p=np.arange(len(self.inv.x))%2==0;t=np.ones(24)*.3
        s=apply_local(self.s,local_score(self.inv,t,'diag'),p,.5)
        self.assertEqual(s[~p].tobytes(),self.s[~p].tobytes())
        np.testing.assert_array_equal(ranks(self.inv,s)[~p],ranks(self.inv,self.s)[~p])
    def test_trust_guard(self):
        rev=self.inv.act=='A';g=np.ones(len(rev),bool)
        delta=np.zeros_like(self.s);delta[~rev,self.inv.t[~rev]]=100.
        best,rows=trust_choice(lambda a:apply_local(self.s,delta,g,a),self.s,self.inv,rev,g)
        self.assertEqual(best['alpha'],0.);self.assertFalse(rows[-1]['feasible'])
    def test_global_root_algebra(self):
        # Root lower-is-better directed algebra, candidate constant omitted.
        d=global_score(self.inv,self.base)
        expected=(-2*np.einsum('nd,nkd->nk',self.inv.x,self.inv.y)+np.sum(self.inv.y**2,axis=2))/D
        np.testing.assert_allclose(d,expected,rtol=1e-13,atol=1e-13)
    def test_source_pools_equal_merge(self):
        a=make_inventory(self.X,self.Y,self.g,self.a,np.flatnonzero(self.a=='A'),np.ones(18,bool),7)
        b=make_inventory(self.X,self.Y,self.g,self.a,np.flatnonzero(self.a=='B'),np.ones(18,bool),7)
        np.testing.assert_array_equal(a.candidate_ids,b.candidate_ids);m,w=merge([a,b],[.5,.5]);self.assertEqual(m.comparisons,a.comparisons+b.comparisons);self.assertAlmostEqual(w.sum(),1.)

import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from contact_readout import centered_unit,direction
from nullspace_readout import split
from causal_swap_search import deck,proposals,local_choices,events,K,ANGLES
from screened_search import screened,screen
from observed_credit import learn,null_basis,permute_update
from factorized_prediction import Kernel
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT
from observe_pre import observe_pre
from phase_scan import _actual_tick,_checkpoint
class GeometryTests(unittest.TestCase):
 def test_split_actual_support(self):
    rng=np.random.default_rng(42);mask=np.arange(7)[:,None]==np.arange(64)[None,:]%7;w=rng.normal(size=(7,64));c=rng.normal(size=(7,64))*mask*(rng.random((7,64))>.4);p,r=split(c,w,mask);np.testing.assert_allclose(p+r,c,atol=1e-14);np.testing.assert_allclose((r*w*mask).sum(1),0,atol=1e-12);self.assertAlmostEqual(float(np.sum(p*p+r*r)),float(np.sum(c*c)),places=12);self.assertTrue(np.all(p[c==0]==0))
 def test_full_contact_direction(self):
    rng=np.random.default_rng(43);a=rng.normal(size=(32,7));w=rng.normal(size=(32,64));c=rng.normal(size=(7,64));b=rng.normal(size=7)
    np.testing.assert_allclose(direction(a,b,w,c,0),centered_unit(a@b));np.testing.assert_allclose(direction(a,b,w,c,1),centered_unit(w@c.sum(0)));self.assertAlmostEqual(float(direction(a,b,w,c,.5).mean()),0,places=14)
 def test_proposal_conservation(self):
    rng=np.random.default_rng(44)
    for _ in range(10):
        g=rng.normal(6.6,.15,32);d=rng.normal(size=32);m=rng.normal(size=32);j=np.ones(32);s=m>0;open_=np.ones(32,bool)
        for kind in ('random','direct'):
            h=deck(g,d,m,j,open_,s,123,kind);self.assertEqual(h.shape,(K,32));p,v,l=proposals(g,h);self.assertEqual(len(p),1+K*len(ANGLES));np.testing.assert_allclose(p[v].sum(1),g.sum(),rtol=2e-7,atol=2e-6);np.testing.assert_allclose(np.linalg.norm(p[v],axis=1),np.linalg.norm(g),rtol=2e-7,atol=2e-6)
 def test_credit_reject_rate_only(self):
    f=np.zeros(71);f[0]=1;e=np.zeros(32);e[0]=1;d=e.copy();m,r=learn([(f,e,d)],32);self.assertEqual(r['accepted'],0);self.assertFalse(m.any())
 def test_credit_protection_matched_control(self):
    rng=np.random.default_rng(46);fa=rng.normal(size=(4,71));fb=rng.normal(size=(4,71));e=np.zeros(32);e[0]=1;e[1]=-1;A,ar=learn([(f,e,e) for f in fa],32);B,br=learn([(f,e,e) for f in fb],32,old=A,protect=fa);self.assertGreater(br['accepted'],0);np.testing.assert_allclose(fa@A.T,fa@B.T,atol=1e-9);self.assertLessEqual(np.linalg.norm(B-A),.4000001);S=permute_update(A,B-A,42);self.assertAlmostEqual(np.linalg.norm(S-A),np.linalg.norm(B-A),places=12)
 def test_zero_rank_null(self):
    P,r=null_basis([]);self.assertEqual(r,0);np.testing.assert_array_equal(P,np.eye(71))
class NativeMathTests(unittest.TestCase):
 def test_actual_search_and_screen_equivalence(self):
    torch.set_num_threads(1);rng=np.random.default_rng(47)
    with tempfile.TemporaryDirectory() as t:
      q=scaled_owner(18917,Path(t),columns=2,neurons=32,stochastic=False);src=ExpandedSource(q,18917);old=_checkpoint(q)
      try:
       with q.evaluation_context(strict_content=True):
        for i in range(8):
         with observe_pre(q) as (diag,pre):_actual_tick(q,src,FIT[i],'stock')
         for key,p in pre.items():
          z=diag[key];g=torch.tensor(z['g_tree']);e,m=events(Kernel(p),g);np.testing.assert_array_equal(e.numpy(),z['emitted']!=0);np.testing.assert_array_equal(m.numpy(),z['margin']);d=rng.normal(size=g.shape[1]);a=local_choices(p,g,d,123,'random');b=screened(p,g,d,123,'random');
          for j in range(6):np.testing.assert_array_equal(a[j],b[j])
          self.assertEqual(a[6][0]['angle'],a[6][1]['angle']);self.assertEqual(a[6][0]['base_count'],a[6][0]['predicted_count']);self.assertEqual(a[6][1]['base_count'],a[6][1]['predicted_count'])
       self.assertEqual(_checkpoint(q),old)
      finally:q.close()
if __name__=='__main__':unittest.main()

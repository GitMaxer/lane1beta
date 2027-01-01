import unittest
import numpy as np
import torch
from adaptive_readout import mixed_direction,evidence_pair,choose
from local_plasticity import torch_rot,permuted
from conserved_readout import redistribute
from angle_ladder import select
class LocalLearningTests(unittest.TestCase):
 def test_no_future_selection_credit(self):
    a=np.array([1,0,1,0]);b=np.array([0,1,1,0]);base=np.array([1,0,1,0]);sham=base
    r=evidence_pair(a,b,base,base,sham,sham);self.assertEqual(r['neutral'],2);self.assertEqual(r['drift'],0)
    z=evidence_pair(base,base,base,base,sham,sham);p,report=choose({0.:[z],.5:[r],1.:[z]});self.assertEqual(p,.5)
    p,_=choose({0.:[z],.5:[z],1.:[z]});self.assertEqual(p,0.)
 def test_mixture_and_same_budget_perm(self):
    r=np.random.default_rng(42);d=r.normal(size=32);w=r.random(size=32);a=mixed_direction(d,w,1.);self.assertAlmostEqual(float(np.linalg.norm(a)),float(np.linalg.norm(d-d.mean())),places=12);self.assertAlmostEqual(float(a.mean()),0.,places=12)
    x=torch.tensor(r.normal(size=(32,7)));x=x-x.mean(0);y=permuted(x,52);self.assertAlmostEqual(float(torch.linalg.vector_norm(x)),float(torch.linalg.vector_norm(y)),places=12);self.assertTrue(torch.allclose(y.mean(0),torch.zeros(7,dtype=y.dtype),atol=1e-12))
 def test_torch_rotation_actual_math(self):
    for seed in range(32):
        r=np.random.default_rng(seed);g=(6.8+r.normal(size=32)*.15).astype(np.float32);d=r.normal(size=32);z=r.normal(size=32);a,_=redistribute(g,d,z,angle=.60);dd=torch.tensor(d,requires_grad=True);b=torch_rot(torch.tensor(g),dd,torch.tensor(z));np.testing.assert_allclose(a,b.detach().numpy()[0],atol=1e-6,rtol=0);loss=(b*torch.arange(32)).sum();gr=torch.autograd.grad(loss,dd)[0];self.assertTrue(torch.isfinite(gr).all())
 def test_ladder_count_only_joint(self):
    props=np.arange(7,dtype=float)[:,None];angles=[.6,.35,.2];counts=[10,11,10,10,10,10,9]
    a=select(props,counts,angles,'ladder_joint');s=select(props,counts,angles,'ladder_joint',True);self.assertEqual(a.angle,.35);self.assertEqual(s.angle,.35);self.assertEqual(a.predicted_count,s.predicted_count);self.assertEqual(select(props,counts,angles,'fixed_joint').index,0);self.assertEqual(select(props,counts,angles,'ladder_own',True).angle,.6)
if __name__=='__main__':unittest.main()

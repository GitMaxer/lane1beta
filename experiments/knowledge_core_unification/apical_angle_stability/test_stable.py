import math
import unittest
from types import SimpleNamespace
import torch
from stable import residual_component,represented_angle,verify_residual
from onset_context_amplitude import transform
class Tests(unittest.TestCase):
    def setUp(self):self.u=torch.eye(64,dtype=torch.float32)[0];self.v=torch.eye(64,dtype=torch.float32)[1];self.s=torch.tensor([1.,0.])
    def gate(self,a):return SimpleNamespace(fixed=float(a),alpha=lambda scores:float(a))
    def test_actual_donor_rounds_to_zero_and_refuses(self):
        alpha=1e-4
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):transform(self.u,self.v,self.s,self.gate(alpha),'residual_fixed')
        y,a=residual_component(self.u,self.v,alpha);self.assertAlmostEqual(a,alpha,places=10);self.assertEqual(float(torch.acos(torch.dot(y,self.u).clamp(-1,1))),0.)
    def test_exact_output_parity_where_original_qualifies(self):
        for alpha in (.01,.1,.35):
            y,_=transform(self.u,self.v,self.s,self.gate(alpha),'residual_fixed');z,a=residual_component(self.u,self.v,alpha);self.assertTrue(torch.equal(y,z));self.assertLess(abs(a-alpha),2e-6)
    def test_tiny_represented_angle_and_finite(self):
        for alpha in (1e-8,1e-6,1e-5,1e-4,.001,.01,.35):
            y,a=residual_component(self.u,self.v,alpha);self.assertLess(abs(a-alpha),2e-6);self.assertGreater(a,0.)
    def test_degenerate_tangent_refusal_and_fail_closed(self):
        for x in (self.u,-self.u):
            y,a=residual_component(self.u,x,.1);self.assertIsNone(a);self.assertTrue(torch.equal(y,torch.zeros_like(y)))
        with self.assertRaises(ValueError):residual_component(torch.zeros_like(self.u),self.v,.1)
        with self.assertRaises(ValueError):residual_component(self.u,self.v,.36)
        with self.assertRaises(ValueError):verify_residual(self.u,self.v,.1)
    def test_random_same_formula_and_bound(self):
        g=torch.Generator().manual_seed(4831);checks=0
        for _ in range(32):
            q=torch.randn(64,generator=g);v=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0)
            for al in (1e-6,1e-4,.01,.35):
                y,a=residual_component(q,v,al);self.assertLess(abs(a-al),2e-6);self.assertLess(abs(float(y.norm())-1.),2e-6);checks+=1
        self.assertEqual(checks,128)

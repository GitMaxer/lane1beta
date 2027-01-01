import unittest
import numpy as np
from scipy.optimize import minimize
if __package__:
 from .single_row_certificate import score_projection,certificate,absolute_budget_certificate,absolute_full_budget_bound
else:
 from single_row_certificate import score_projection,certificate,absolute_budget_certificate,absolute_full_budget_bound

class Test(unittest.TestCase):
 def test_full_score_oracle(self):
  rng=np.random.default_rng(42)
  for n in (2,4,8):
   for _ in range(10):
    s=rng.normal(size=n);target=int(rng.integers(n));m=.2;d=score_projection(s,target,m);indices=np.delete(np.arange(n),target)
    h=np.array([np.eye(n)[target]-np.eye(n)[j] for j in indices]);rhs=m-h@s
    q=minimize(lambda x:(.5*x@x,x),np.zeros(n),jac=True,method='SLSQP',constraints={'type':'ineq','fun':lambda x:h@x-rhs,'jac':lambda x:h},options={'ftol':1e-12})
    self.assertTrue(q.success);np.testing.assert_allclose(d,q.x,atol=2e-7,rtol=0);self.assertGreaterEqual(float(np.min(h@(s+d))),m-1e-12)
 def test_actual_coordinate_norm_not_unit_fixture(self):
  W=np.zeros((4,50257),np.float32);W[1,50000]=.9;W[1,50256]=.8;A=np.eye(4)[[0,2]];x=np.eye(4)[1];old=W[:,2].copy()
  r=certificate(W,A,x,2,margin=.1,guard=.001,max_norm=2.)
  self.assertEqual(r.status,'fit_only_candidate');self.assertEqual(r.protected_drift,0.);self.assertAlmostEqual(r.target_only_min_norm,1.001,places=6);self.assertLess(r.global_min_norm,r.target_only_min_norm);self.assertTrue(np.array_equal(W[:,2],old));self.assertGreaterEqual(r.represented_margin,.1)
  self.assertEqual(certificate(W,A,x,2,max_norm=.1).status,'global_minimum_norm_exceeds_budget')
  self.assertEqual(certificate(W,A,x,2,max_norm=.9).status,'target_only_minimum_norm_exceeds_budget')
  self.assertEqual(certificate(W,A,A[0],2).status,'global_infeasible_at_resolved_rank')
 def test_absolute_from_A_distinct_objective(self):
  # Current P contains a large irrelevant null direction in target column.
  # Increment-minimal candidate exceeds total cap, but exact absolute optimum
  # can remove irrelevant component (not deployed automatically).
  base=np.zeros((4,3),np.float64);base[1,1]=1.;W=base.copy();W[2,0]=2.;A=np.eye(4)[[0]];x=np.eye(4)[1]
  r=certificate(W,A,x,0,margin=.1,guard=0,max_norm=3.)
  self.assertAlmostEqual(r.target_only_min_norm,1.1);self.assertGreater(np.linalg.norm(r.target_column-base[:,0]),1.2)
  b=absolute_budget_certificate(W,base,A,x,0,margin=.1,guard=0,cap=1.2)
  self.assertEqual(b.status,'fit_only_absolute_budget_candidate');self.assertAlmostEqual(b.minimum_total_norm,1.1);self.assertAlmostEqual(b.protected_drift,0.)
  self.assertEqual(absolute_budget_certificate(W,base,A,x,0,margin=.1,guard=0,cap=1.).status,'target_only_minimum_total_exceeds_cap')
  full=absolute_full_budget_bound(W,base,A,x,0,margin=.1,cap=1.)
  self.assertEqual(full['status'],'one_row_global_total_bound_feasible');self.assertAlmostEqual(full['minimum_total_norm'],1.1/np.sqrt(2.))
  self.assertEqual(absolute_full_budget_bound(W,base,A,x,0,margin=.1,cap=.7)['status'],'global_minimum_total_exceeds_cap')
 def test_projection_zero_if_already_qualified(self):
  s=np.array([2.,0.,1.]);np.testing.assert_array_equal(score_projection(s,0,.2),np.zeros(3))
if __name__=='__main__':unittest.main()

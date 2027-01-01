import unittest
import numpy as np
from scipy.optimize import minimize
if __package__:
 from .multi_margin import solve
else:
 from multi_margin import solve

class Test(unittest.TestCase):
 def test_one_row_full_vocab_target_only_vs_global(self):
  W=np.zeros((4,50257),np.float32);W[1,50000]=.9;W[1,50256]=.8;A=np.eye(4)[[0,2]];X=np.eye(4)[[1]];before=W.tobytes()
  r=solve(W,A,X,[2],eventful=[True],earned_eos=[False],margin=.1,guard=.001,cap=.9)
  self.assertEqual(r.status,'fit_only_candidate',r);self.assertEqual(r.target_only_status,'restricted_budget_infeasible');self.assertEqual(r.columns,(2,50000,50256));self.assertLess(r.norm,.9);self.assertLessEqual(r.old_drift,1e-12);self.assertGreaterEqual(r.fit_margins[0],.1);self.assertGreaterEqual(r.rounds,2);self.assertEqual(before,W.tobytes());self.assertFalse(r.candidate_columns.flags.writeable)
 def test_independent_full_variable_qp_oracle(self):
  rng=np.random.default_rng(591);n=0
  for _ in range(20):
   W=rng.normal(size=(4,6));A=np.eye(4)[[0]];X=np.c_[rng.normal(size=3),rng.normal(size=(3,3))];targets=np.array([1,2,5]);m=.08
   # Independent full vocabulary parameterization in known e1,e2,e3 nullspace.
   H=[];h=[];base=X@W
   for i,t in enumerate(targets):
    for j in range(6):
     if j==t:continue
     c=np.zeros((3,6));c[:,t]=X[i,1:];c[:,j]=-X[i,1:];H.append(c.ravel());h.append(m-(base[i,t]-base[i,j]))
   H=np.array(H);h=np.array(h)
   oracle=minimize(lambda b:(.5*b@b,b),np.zeros(18),jac=True,method='SLSQP',constraints={'type':'ineq','fun':lambda b:H@b-h,'jac':lambda b:H},options={'ftol':1e-11,'maxiter':1000})
   if not oracle.success:continue
   r=solve(W,A,X,targets,eos_id=5,eventful=[True]*3,earned_eos=[False,False,True],margin=m,guard=0,cap=100.,tol=1e-7,old_tol=1e-7)
   self.assertEqual(r.status,'fit_only_candidate',r);self.assertAlmostEqual(r.norm,float(np.linalg.norm(oracle.x)),places=5);self.assertLessEqual(abs(r.norm-r.lower_norm),1e-5);self.assertGreaterEqual(min(r.fit_margins),m-1e-7);self.assertLessEqual(r.old_drift,1e-12);n+=1
  self.assertEqual(n,20)
 def test_global_exact_collision_and_budget(self):
  W=np.zeros((4,6));A=np.eye(4)[[0]];X=np.stack([np.eye(4)[1]]*2)
  r=solve(W,A,X,[1,2],eos_id=5,eventful=[True]*2,earned_eos=[False]*2,cap=100.)
  self.assertEqual(r.status,'global_infeasible');self.assertEqual(r.reason,'exact_conflicting_read_rows')
  r=solve(W,A,X[:1],[1],eos_id=5,eventful=[True],earned_eos=[False],cap=.001)
  self.assertEqual(r.status,'global_budget_infeasible')
 def test_earned_eos_contract_eventless_and_refusal(self):
  W=np.zeros((4,6));A=np.eye(4)[[0]];X=np.eye(4)[[1]]
  with self.assertRaises(ValueError):solve(W,A,X,[5],eos_id=5,eventful=[True],earned_eos=[False],cap=1.)
  r=solve(W,A,X,[1],eos_id=5,eventful=[False],earned_eos=[False],cap=1.);self.assertEqual(r.reason,'eventless_fit_row')
  r=solve(W,A,X,[1],eos_id=5,eventful=[True],earned_eos=[False],cap=1.,max_columns=1);self.assertEqual(r.status,'bounded_refusal')
 def test_multirow_infeasible_farkas(self):
  # Same target required to outrank all other columns on antipodal rows;
  # no bias and positive margins impossible, even though no exact collision.
  W=np.zeros((3,4));A=np.eye(3)[[0]];X=np.stack([np.eye(3)[1],-np.eye(3)[1]])
  r=solve(W,A,X,[1,1],eos_id=3,eventful=[True]*2,earned_eos=[False]*2,cap=10.)
  self.assertEqual(r.status,'global_budget_infeasible',r);self.assertEqual(r.reason,'relaxed_farkas_cap_certificate')
if __name__=='__main__':unittest.main()

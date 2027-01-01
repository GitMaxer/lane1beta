import unittest
from dataclasses import replace
import numpy as np
if __package__:
 from .protected_margin import Row,project_equalities,fit_margins,margins
else:
 from protected_margin import Row,project_equalities,fit_margins,margins

D=6;EOS=50256

def row(src,x,target,step=0,event=True):
 return Row(src,'g-'+src,('receipt-'+src,), 'owner-A','frozen-encoder-axis-order-A',step,target,'eos' if target==EOS else 'content',event,tuple(x))

class Test(unittest.TestCase):
 def setUp(self):
  e=np.eye(D);self.e=e;self.w=np.zeros((D,50257),np.float32);self.w[0,1]=1;self.w[3,EOS]=1;self.w[1,50000]=.9;self.w[2,49999]=.8
  self.old=(row('old',e[0],1),row('old',e[3],EOS,1));self.fit=(row('new-fit',e[1],2),row('new-fit',e[2],EOS,1));self.cal=(row('new-cal',e[1]*.999,2),row('new-cal',e[2]*.999,EOS,1));self.ids=tuple(range(50257))
 def go(self,**changes):
  args=dict(w=self.w,token_ids=self.ids,eos=EOS,protected=self.old,fit=self.fit,cal=self.cal,owner='owner-A',representation='frozen-encoder-axis-order-A',margin=.1,max_norm=2.,rounding_guard=.001,verify_tol=1.e-7)
  args.update(changes);return fit_margins(**args)
 def test_full_vocabulary_fp32_kkt_and_old_exact(self):
  before=self.w.tobytes();r=self.go()
  self.assertEqual(r.status,'qualified_reference',r);self.assertEqual(r.target_columns,(2,EOS));self.assertEqual(r.old_rank,2);self.assertEqual(r.projected_rank,2)
  self.assertEqual(r.old_drift,0.);self.assertGreaterEqual(r.fit_min_margin,.1);self.assertGreaterEqual(r.cal_min_margin,.1)
  self.assertEqual(before,self.w.tobytes());self.assertFalse(r.candidate_columns.flags.writeable)
  new=self.w.copy();new[:,list(r.target_columns)]=r.candidate_columns
  self.assertTrue(np.array_equal(new[[0,3]],self.w[[0,3]]));self.assertTrue(np.array_equal(np.argmax(self.e[[0,3,1,2]]@new,axis=1),[1,EOS,2,EOS]));self.assertTrue(np.array_equal(new[:,50000],self.w[:,50000]))
  self.assertIsNotNone(r.kkt_stationarity);self.assertLessEqual(r.kkt_complementarity,1e-7)
 def test_exact_joint_equalities_vs_pinv(self):
  rng=np.random.default_rng(42);w=rng.normal(size=(6,4));a=rng.normal(size=(2,6));x=rng.normal(size=(2,6));t1=rng.normal(size=(2,4));t2=rng.normal(size=(2,4))
  r=project_equalities(w,a,x,t2,requested_old=t1,tolerance=1e-9)
  self.assertEqual(r.status,'feasible');joint=np.vstack((a,x));target=np.vstack((t1,t2));oracle=np.linalg.pinv(joint)@(target-joint@w)
  np.testing.assert_allclose(r.delta,oracle,rtol=0,atol=2e-13);np.testing.assert_allclose(joint@(w+r.delta),target,rtol=0,atol=1e-12)
  r=project_equalities(w,a,a,t2,requested_old=t1,tolerance=1e-9);self.assertIsNone(r.delta)
  self.assertEqual(project_equalities(w,a,x,t2,requested_old=t1,max_norm=.0).status,'minimum_norm_exceeds_budget')
 def test_identical_trajectory_and_budget_counterexample(self):
  e=self.e
  r=self.go(fit=(row('fit-same',e[1],2),row('fit-same',e[1],EOS,1)),max_norm=100.)
  self.assertEqual(r.status,'global_infeasible_at_budget');self.assertEqual(r.reason,'conflicting_row_pair')
  r=self.go(fit=(row('fit-oldspan',e[0],2),row('fit-oldspan',e[2],EOS,1)),max_norm=100.)
  self.assertEqual(r.reason,'one_row_margin_reachability');self.assertIsNone(r.delta_columns)
  r=self.go(max_norm=.01);self.assertEqual(r.status,'global_infeasible_at_budget')
 def test_source_leakage_and_eventless(self):
  for cal in (self.fit,(replace(self.cal[0],lineage=self.fit[0].lineage),self.cal[1]),(replace(self.cal[0],group=self.fit[0].group),replace(self.cal[1],group=self.fit[0].group))):
   with self.assertRaises(ValueError):self.go(cal=cal)
  with self.assertRaises(ValueError):self.go(fit=(row('bad',self.e[2],EOS),))
  with self.assertRaises(ValueError):self.go(fit=(row('bad',self.e[2],EOS,1),))
  with self.assertRaises(ValueError):self.go(cal=(replace(self.cal[0],representation='wrong-axis'),self.cal[1]))
  self.assertEqual(self.go(fit=(replace(self.fit[0],eventful=False),self.fit[1])).reason,'eventless_fit_observation')
 def test_cal_refusal_and_bad_old_baseline(self):
  r=self.go(cal=(row('cal-bad',-self.e[1],2),row('cal-bad',self.e[2],EOS,1)));self.assertEqual(r.status,'cal_refused');self.assertIsNone(r.candidate_columns)
  w=self.w.copy();w[0,EOS]=2.;r=self.go(w=w);self.assertEqual(r.reason,'protected_baseline_unqualified')
 def test_restricted_farkas_no_global_claim(self):
  # Same target must beat a frozen competing column at both x and -x.
  # A separate distinct source with only a content step is legitimate; no EOS claim.
  e=self.e;r=self.go(fit=(row('f1',e[1],2),row('f2',-e[1],2)),max_norm=100.)
  self.assertEqual(r.status,'restricted_infeasible');self.assertEqual(r.reason,'target_column_farkas')
 def test_no_normalization_assumption(self):
  # Doubling actual feature norm changes reachability, not normalized-away.
  r1=self.go();r2=self.go(fit=(row('new-fit',2*self.e[1],2),row('new-fit',2*self.e[2],EOS,1)),cal=(row('new-cal',2*self.e[1],2),row('new-cal',2*self.e[2],EOS,1)))
  self.assertEqual(r2.status,'qualified_reference');self.assertNotEqual(r1.norm,r2.norm)

if __name__=='__main__':unittest.main()

import unittest,dataclasses,numpy as np
from contact_pair import ContactProjector,project_pair,same_frame
from event_credit import PairedEvidence,admit,settle
from contrast_multiplier import projected,train
class PairTests(unittest.TestCase):
 def test_equal_both_frames(self):
  p=ContactProjector(np.arange(7)[:,None]==(np.arange(64)%7),17);rng=np.random.default_rng(42)
  for budget in (0,1,7,24,64):
   x=rng.normal(size=(7,64)).astype(np.float32);e=np.linspace(0,1,7);active=np.array([1,0,1,1,0,1,1]);a,b=project_pair(p,x,active=active,energy=e,budget=budget)
   self.assertTrue(same_frame(a,p.project(x,active=active,energy=e,budget=budget,mode='balanced')));self.assertTrue(same_frame(b,p.project(x,active=active,energy=e,budget=budget,mode='flat')))
 def test_no_active_and_invalid(self):
  p=ContactProjector(np.arange(7)[:,None]==(np.arange(64)%7),17);x=np.ones((7,64))
  for a,b in zip(project_pair(p,x,energy=np.zeros(7)),(p.project(x,energy=np.zeros(7)),p.project(x,energy=np.zeros(7),mode='flat'))):self.assertTrue(same_frame(a,b))
  for bad in (np.ones((7,63)),np.full((7,64),np.nan)):
   with self.assertRaises(ValueError):project_pair(p,bad)
  with self.assertRaises(ValueError):project_pair(p,x,budget=True)
 def row(self,seed,**kw):
  z=dict(seed=seed,pair_id='test',operating_point='1.0',observed_tick=4,provenance_sha='fixture',same_initial_owner=True,same_base_cue=True,same_route_and_clock=True,actual_contact_dose_matched=True,matched_activity_counts=True,candidate_identity_diff=2,flat_identity_diff=0,shuffled_identity_diff=0,old_protected_exact=True,source_disjoint=True,candidate_parameter_digest='fixture');z.update(kw);return PairedEvidence(**z)
 def test_credit_fail_closed(self):
  self.assertFalse(admit([self.row(1,candidate_identity_diff=0),self.row(2,candidate_identity_diff=0)],operation='x').qualified)
  self.assertFalse(admit([self.row(1),self.row(2,shuffled_identity_diff=None)],operation='x').qualified)
  self.assertFalse(admit([self.row(1),self.row(2,old_protected_exact=False)],operation='x').qualified)
  self.assertTrue(admit([self.row(1),self.row(2)],operation='x').qualified) # synthetic contract only
  self.assertTrue(admit([self.row(1),self.row(2,candidate_parameter_digest='other')],operation='x',target_digest='fixture').qualified)
  self.assertFalse(admit([self.row(1),self.row(2,candidate_parameter_digest='other')],operation='x').qualified)
 def test_future_or_unqualified_settle_is_not_confirmed(self):
  class Controller:
   digest='fixture'
   def settle(self,r,**kw):return kw['confirmed']
  class Receipt:tick_id=4
  d=admit([self.row(1),self.row(2)],operation='x');self.assertFalse(settle(Controller(),Receipt(),current_tick=4,admission=d,operation='x'))
  r=Receipt();r.tick_id=5;self.assertTrue(settle(Controller(),r,current_tick=5,admission=d,operation='x'));self.assertFalse(settle(Controller(),r,current_tick=5,admission=d,operation='y'))
 def test_exact_normalized_gradient(self):
  rng=np.random.default_rng(42);x=rng.normal(size=(8,64));d=np.linspace(.1,.2,8);m=rng.uniform(.8,1.2,64);w=rng.normal(size=(7,64));q,r,j=projected(x,d,m,w);np.testing.assert_allclose(np.linalg.norm(q,axis=1),d,atol=1e-12);h=1e-6
  for k in (0,17,63):
   a=m.copy();b=m.copy();a[k]+=h;b[k]-=h;d0=(projected(x,d,a,w)[1]-projected(x,d,b,w)[1])/(2*h);np.testing.assert_allclose(d0,j[:,:,k],rtol=1e-5,atol=1e-8)
 def test_equal_sparse_update_dose(self):
  rng=np.random.default_rng(63);x=rng.normal(size=(32,64));d=np.full(32,.1);w=rng.normal(size=(7,64));arms,h=train(x,d,w,7)
  for k in arms:
   if k=='frozen':self.assertTrue(np.all(arms[k]==1));continue
   self.assertEqual(len(h[k]),12);self.assertTrue(all(v['support']==4 and abs(v['delta']-.01)<1e-10 for v in h[k]));self.assertTrue(np.all((arms[k]>=.5)&(arms[k]<=1.5)))
 def test_actual_agd_rejected_receipt_consumed(self):
  try:from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.conductance import AGDConductance,ChemistrySample
  except ModuleNotFoundError:from blue_contact_native.upstream.conductance import AGDConductance,ChemistrySample
  mask=np.arange(7)[:,None]==(np.arange(64)%7);c=AGDConductance(mask);x=mask.astype(np.float32)*.1;w=mask.astype(np.float32);act=np.ones((1,2,7),np.float32);on=np.zeros_like(act,dtype=bool);sp=np.ones((1,2),bool);pred=np.zeros((1,2),np.float32);r=c.observe(1,x,w,act,on,sp,pred,ChemistrySample(1.,0.));before=c.digest;d=admit([],operation='x');v=settle(c,r,current_tick=1,admission=d,operation='x');self.assertFalse(v.accepted);self.assertEqual(c.digest,before);v=c.settle(r,current_tick=1,confirmed=True);self.assertFalse(v.accepted);self.assertEqual(c.digest,before)
if __name__=='__main__':unittest.main()

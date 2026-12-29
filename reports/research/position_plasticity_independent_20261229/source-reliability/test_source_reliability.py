import unittest
import torch
import torch.nn.functional as F
from probe import sha
from source_reliability import cue_weights,weighted_mix,rank_poles,admission_reason
class RO:
 def __init__(self,a,unique=True):self.a=a;self.unique=unique
 def resolve_episode_pole(self,p):return int((self.a@p).argmax()),1.
 def episode_trace_status(self,i):return 'unique' if self.unique else 'ambiguous'
 def episode_trace(self,i):return [42] if self.unique else []
class ReliabilityTests(unittest.TestCase):
 def test_partial_gain_after_normalization(self):
  q=torch.tensor([1.,0.]);ep=torch.tensor([0.,2.]);z=torch.zeros(2);_,m,_=weighted_mix(q,[q],z,ep,z,z,(.25,1.));torch.testing.assert_close(m,F.normalize(torch.tensor([1.,.25]),dim=0));self.assertFalse(torch.equal(m,F.normalize(torch.tensor([1.,1.]),dim=0)))
 def test_zero_endpoint_exact_order(self):
  q=torch.randn(64);p=torch.randn(64);r=torch.randn(64);e=torch.randn(64);t=torch.randn(64);a=torch.randn(64);base,m,_=weighted_mix(q,[q,p],r,e,t,a,(0.,0.));old=torch.stack([F.normalize(v.to(q),p=2,dim=0) for v in [q,p,r]],dim=0).sum(dim=0);self.assertEqual(sha(base),sha(old));self.assertEqual(sha(m),sha(F.normalize(old+a.to(q),p=2,dim=0)))
 def test_one_endpoint_exact(self):
  q,p,r,e,t,a=[torch.randn(64) for _ in range(6)];base,m,_=weighted_mix(q,[q,p],r,e,t,a,(1.,1.));old=torch.stack([F.normalize(v.to(q),p=2,dim=0) for v in [q,p,r,e,t]],dim=0).sum(dim=0);self.assertEqual(sha(base),sha(old));self.assertEqual(sha(m),sha(F.normalize(old+a.to(q),p=2,dim=0)))
 def test_availability_missing(self):
  e=torch.ones(64);t=e.clone();self.assertEqual(cue_weights('availability',e,t,torch.zeros(64)),(1.,1.));self.assertEqual(cue_weights('availability',e,t,F.normalize(e,dim=0)),(.25,.25))
 def test_duplicate_redundancy(self):
  e=torch.ones(8);t=e.clone();a=e.clone();w=cue_weights('redundancy',e,t,a);self.assertAlmostEqual(w[0],1/3,places=6);self.assertAlmostEqual(w[1],1/3,places=6)
 def test_owner_guard(self):
  a=torch.eye(2);p=a[0].clone();ctx={'trace_status':'below_resonance_threshold'};prep=dict(selected=[0],poles=[p],pole_sha=[sha(p)]);q=torch.tensor([.96,.28]);ranking=rank_poles(a,q);self.assertEqual(admission_reason(ctx,prep,ranking,a,RO(a)),'eligible_original_owner');self.assertEqual(admission_reason(ctx,prep,ranking,a,RO(a,False)),'original_trace_not_unique');self.assertEqual(admission_reason(ctx,prep,rank_poles(a,torch.tensor([.28,.96])),a,RO(a)),'transformed_top_changed');self.assertEqual(admission_reason(ctx,dict(prep,selected=[-1]),ranking,a,RO(a)),'no_unique_original_native_selection')
 def test_guard_rejects_stale_and_low_confidence(self):
  a=torch.eye(2);p=a[0].clone();ctx={'trace_status':'below_resonance_threshold'};prep=dict(selected=[0],poles=[p],pole_sha=[sha(p)]);q=torch.tensor([.96,.28]);ranking=rank_poles(a,q)
  changed=a.clone();changed[0,0]=.99;self.assertEqual(admission_reason(ctx,prep,ranking,changed,RO(changed)),'original_pole_mismatch')
  self.assertEqual(admission_reason(ctx,prep,[[0,.89],[1,.1]],a,RO(a)),'low_transformed_similarity')
  self.assertEqual(admission_reason(ctx,prep,[[0,.97],[1,.965]],a,RO(a)),'ambiguous_transformed_ranking')
  self.assertEqual(admission_reason({'trace_status':'unique'},prep,ranking,a,RO(a)),'native_not_rejected')
if __name__=='__main__':unittest.main()

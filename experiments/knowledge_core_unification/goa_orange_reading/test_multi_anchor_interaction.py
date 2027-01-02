import unittest
from unittest.mock import patch
import numpy as np
from .multi_anchor_interaction import MultiAnchorInteractionSession
from .repeated_interaction import RepeatedInteractionSession,SequenceRequest,build_anchor_block,delta_query,anchor_upper
from .reading import LocalReadingSession,LocalPhaseChart,_cos
from .fixtures import make_bank,activation,records

class MultiAnchorTests(unittest.TestCase):
 def test_min_bound_adversarial(self):
  checks=0
  for d in (16,64,256):
   for seed in range(8):
    rng=np.random.default_rng(seed);p=(rng.normal(size=(64,d))*10**rng.uniform(-20,4,size=(64,1))).astype(np.float32);p[:2]=0
    q0=rng.normal(size=d).astype(np.float32);q1=-q0;q2=np.zeros(d,np.float32);q3=rng.normal(size=d).astype(np.float32)
    anchors=[build_anchor_block(0,q,tuple(p))for q in(q0,q1,q2,q3)]
    for q in(q0,q1,q2,q3,(q0+.2*rng.normal(size=d)).astype(np.float32),p[3],p[4]):
     ups=[anchor_upper(a,delta_query(a,q))[0]for a in anchors];u=np.min(ups,axis=0);truth=np.array([_cos(q,v,np.linalg.norm(q))for v in p])
     self.assertTrue(np.all(truth<=u+1e-14));self.assertTrue(np.all(u<=ups[0]));checks+=len(p)
  self.assertEqual(checks,10752)

 def test_refresh_exact_cap_and_subset(self):
  b,rng=make_bank(seed=211,width=256,n=96,zones=8);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,2)
  chart=LocalPhaseChart.gaussian(b.layout,2,seed=5);other=LocalPhaseChart.gaussian(b.layout,2,seed=19)
  req=[]
  for i in range(24):
   # broad threshold with complete native ranks forces high survival
   v=(0.,0.)if i<2 or i>=16 else (3.,-4.)if i<8 else (-7.,5.)if i<12 else (8.,9.)
   a=part if i in (4,9,13,17)else full;mask=(0,2)if a is part else (0,1,2)
   req.append(SequenceRequest(c,a,chart=chart if i%7 else other,delta=v,active=mask,threshold=-1,limit=None))
  needed=96*16*6+256*4+6*16
  d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,threshold=r.threshold,limit=r.limit)for r in req]
  for count in(2,4):
   s=MultiAnchorInteractionSession(b,max_anchor_bytes=count*needed,max_anchors=count);batch=s.read_sequence(req,grouped_qualification=True)
   self.assertGreater(batch.anchor_builds,1);self.assertLessEqual(batch.anchor_retained_bytes,count*needed)
   self.assertEqual(batch.qualification_censuses,2)
   self.assertEqual(batch.anchor_write_bytes,batch.anchor_builds*needed)
   self.assertTrue(all(req[j].activation is full for j in batch.refresh_indices))
   self.assertTrue(all(records(x.receipt)==records(t)for x,t in zip(batch.items,truth)))
   pins=('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin')
   for x,t in zip(batch.items,truth):
    self.assertEqual(tuple(getattr(x.receipt,k)for k in pins),tuple(getattr(t,k)for k in pins))
    self.assertEqual(x.receipt.complete_threshold_set,t.complete_threshold_set)
    self.assertEqual(x.receipt.complete_local_threshold_set,t.complete_local_threshold_set)
    self.assertEqual(x.receipt.certified_global_topk,t.certified_global_topk)
   self.assertGreater(batch.probe_query_interactions,0)
   again=s.read_sequence(req[:2]);self.assertEqual(again.anchor_builds,1);self.assertEqual(again.anchor_retained_bytes,needed)
  one=MultiAnchorInteractionSession(b,max_anchor_bytes=needed,max_anchors=4).read_sequence(req)
  base=RepeatedInteractionSession(b,max_anchor_bytes=needed).read_sequence(req)
  self.assertEqual(one.effective_capacity,1);self.assertEqual(one.anchor_builds,1)
  self.assertTrue(all(records(x.receipt)==records(y.receipt)for x,y in zip(one.items,base.items)))
  self.assertTrue(all(x.receipt.counts.payload_bytes_read==y.receipt.counts.payload_bytes_read for x,y in zip(one.items,base.items)))
  s=MultiAnchorInteractionSession(b,max_anchor_bytes=2*needed,max_anchors=2)
  with patch('experiments.knowledge_core_unification.goa_orange_reading.multi_anchor_interaction.build_anchor_block',side_effect=AssertionError('uncovered source scanned')):
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,part),SequenceRequest(c,full)))
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,full,active=(0,)),SequenceRequest(c,full)))
  with self.assertRaises(MemoryError):MultiAnchorInteractionSession(b,max_anchor_bytes=needed-1,max_anchors=2).read_sequence(req)
  old=s.read_sequence(req[:2]);from ziwago.memory.native_knowledge_core import Event
  self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.read_sequence(req)
  with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=full)

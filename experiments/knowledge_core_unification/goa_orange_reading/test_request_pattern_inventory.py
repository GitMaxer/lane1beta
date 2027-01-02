import unittest
from unittest.mock import patch
import numpy as np
from .request_pattern_inventory import RequestInventorySession
from .joint_signed_group import JointSignedSlabSession,pattern_metadata_bytes,JOINT_BLOCK_GROUP_BYTES,PATTERN_VALUE_BYTES
from .slab_anchor_envelope import SlabAnchorSession
from .repeated_interaction import SequenceRequest,_ids
from .reading import LocalReadingSession,LocalPhaseChart
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import HarmonicCode,Event

class RequestInventoryTests(unittest.TestCase):
 def test_explicit_patterns_budget_fallback_and_exact(self):
  b,rng=make_bank(seed=2501,width=256,n=128,zones=8);c=b.pages[0].code;full=activation(b,c);req=[SequenceRequest(c,full,threshold=.2)]
  patterns=((1,1,1),(-1,1,1),(1,-1,1),(1,1,-1),(-1,-1,1),(-1,1,-1),(-1,-1,-1),(1,-1,-1))
  for j,ss in enumerate(patterns*2):
   q=HarmonicCode(b.layout,tuple(v*s for v,s in zip(c.fields,ss)));a=activation(b,q)
   req.append(SequenceRequest(q,a,threshold=.6 if j%2 else .2,limit=None if j%5==0 else 2))
  req.append(SequenceRequest(c,full,zones=(),threshold=.6))
  d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit)for r in req]
  needed=128*16*6+256*4+6*16;offsets=tuple((z,16*z,16*(z+1))for z in range(8))
  base=needed+SlabAnchorSession(b,max_anchor_bytes=100000,group_size=64)._extra_anchor_bytes(offsets,tuple(range(6)))
  for cap in (2,8):
   s=RequestInventorySession(b,max_anchor_bytes=100000,group_size=64,max_patterns=cap);seen=[]
   from . import repeated_interaction as rep
   orig=rep.build_anchor_block
   def spy(*args,**kw):
    self.assertTrue(hasattr(s,'_planned_patterns'));self.assertGreater(s._inventory_metrics['interactions'],0)
    seen.append(tuple(s._planned_patterns));return orig(*args,**kw)
   with patch.object(rep,'build_anchor_block',side_effect=spy):z=s.read_sequence(req,grouped_qualification=True)
   self.assertEqual(z.inventory_distinct_patterns,8);self.assertEqual(z.inventory_selected_patterns,cap);self.assertEqual(z.patterns,cap)
   self.assertEqual(z.inventory_omitted_occurrences,2*(8-cap));self.assertEqual(z.inventory_empty_requests,1)
   self.assertEqual(z.inventory_preflight_stock_interactions,sum(x.receipt.counts.query_interactions for x in z.items))
   self.assertGreater(z.inventory_preflight_query_bytes,0);self.assertTrue(all(x==seen[0]for x in seen))
   self.assertFalse(hasattr(s,'_planned_patterns'));self.assertFalse(hasattr(s,'_inventory_metrics'))
   for r,t,x in zip(req,truth,z.items):
    self.assertEqual(records(t),records(x.receipt))
    for k in ('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin'):self.assertEqual(getattr(t,k),getattr(x.receipt,k))
    if r.limit is None:self.assertTrue(x.receipt.complete_local_threshold_set)
   again=s.read_sequence(req[:2]);self.assertEqual(again.inventory_selected_patterns,1);self.assertEqual(again.inventory_distinct_patterns,1)
  # Exactly the ordinary base cap: no joint pattern source summary,
  # every actual pattern safely falls back (still exact).
  s=RequestInventorySession(b,max_anchor_bytes=base,group_size=64,max_patterns=8);z=s.read_sequence(req)
  self.assertEqual(z.patterns,0);self.assertEqual(z.joint_summary_bytes,0);self.assertEqual(z.inventory_budget_limited_patterns,8);self.assertEqual(z.anchor_retained_bytes,base)
  self.assertTrue(all(records(x.receipt)==records(t)for x,t in zip(z.items,truth)))
  # A single full six-block pattern fits, all later distinct keys not.
  one=8*(PATTERN_VALUE_BYTES+6*JOINT_BLOCK_GROUP_BYTES)+pattern_metadata_bytes((tuple(range(6)),(1,)*6))
  z=RequestInventorySession(b,max_anchor_bytes=base+one,group_size=64,max_patterns=8).read_sequence(req)
  self.assertEqual(z.inventory_selected_patterns,1);self.assertEqual(z.anchor_retained_bytes,base+one)
  self.assertEqual(z.inventory_budget_limited_patterns,7)
  self.assertTrue(all(records(x.receipt)==records(t)for x,t in zip(z.items,truth)))

 def test_actual_singleton_patterns_and_prevalidation_no_dormant(self):
  b,_=make_bank(seed=2511,width=256,n=64,zones=4);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,1);zone=part.zones[0]
  q=HarmonicCode(b.layout,tuple(-v if i==1 else v for i,v in enumerate(c.fields)));a=activation(b,q,1)
  req=(SequenceRequest(c,full),SequenceRequest(c,part,active=(1,)),SequenceRequest(q,a,active=(1,)),SequenceRequest(c,full,zones=()))
  s=RequestInventorySession(b,max_anchor_bytes=100000,group_size=64,max_patterns=8)
  z=s.read_sequence(req)
  self.assertEqual(z.inventory_selected_patterns,2);self.assertEqual(z.inventory_empty_requests,1)
  # Only block1 appears in actual later patterns. No unrequested
  # all-role pattern maxima/ratio metadata are built.
  self.assertEqual(z.joint_summary_bytes,4*(2*PATTERN_VALUE_BYTES+JOINT_BLOCK_GROUP_BYTES)+2*pattern_metadata_bytes(((1,),(1,))))
  self.assertEqual(z.inventory_preflight_stock_interactions,3) # first full only, actual later singleton/empty
  d=LocalReadingSession(b)
  for r,x in zip(req,z.items):self.assertEqual(records(x.receipt),records(d.read(r.code,r.activation,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit)))
  foreign,_=make_bank(seed=2512,n=16,zones=4);fc=foreign.pages[0].code;fa=activation(foreign,fc)
  with patch.object(s,'_plan_batch_extra',side_effect=AssertionError('invalid request must refuse before planning')):
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,part),SequenceRequest(c,full)))
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,full),SequenceRequest(fc,fa)))
  with patch('experiments.knowledge_core_unification.goa_orange_reading.repeated_interaction.build_anchor_block',side_effect=AssertionError('cap before source scan')):
   with self.assertRaises(MemoryError):RequestInventorySession(b,max_anchor_bytes=1).read_sequence(req)
  old=s.read_sequence(req)
  self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=full)
  with self.assertRaises(ValueError):s.read_sequence(req)
  self.assertFalse(hasattr(s,'_planned_patterns'))

 def test_empty_one_request_and_mask_phase_drift(self):
  b,rng=make_bank(seed=2521,width=512,n=64,zones=4);c=b.pages[0].code;full=activation(b,c);empty=b.plan(c,[0.]*4,[0.]*4,[.5]*4,4)
  s=RequestInventorySession(b,max_anchor_bytes=100000,group_size=16,max_patterns=8)
  z=s.read_sequence((SequenceRequest(c,empty),SequenceRequest(c,empty)))
  self.assertEqual(z.anchor_retained_bytes,0);self.assertEqual(z.inventory_empty_requests,1);self.assertEqual(z.inventory_preflight_stock_interactions,0)
  z=s.read_sequence((SequenceRequest(c,full),))
  self.assertEqual(z.inventory_selected_patterns,0);self.assertEqual(z.inventory_preflight_stock_interactions,0);self.assertEqual(z.joint_summary_bytes,0)
  ch=LocalPhaseChart.gaussian(b.layout,2,seed=52);req=[]
  for j in range(24):
   a=full if j==0 or j%3 else activation(b,c,2)
   req.append(SequenceRequest(c,a,chart=ch,delta=[.5*j,-.9*j],active=(0,1,2)if j%4 else(1,2)if j else(0,1,2),threshold=.6 if j%2 else .2))
  d=LocalReadingSession(b);z=s.read_sequence(req,grouped_qualification=True)
  self.assertLessEqual(z.inventory_selected_patterns,8);self.assertGreater(z.inventory_distinct_patterns,0)
  self.assertEqual(z.inventory_preflight_stock_interactions,sum(x.receipt.counts.query_interactions for x in z.items))
  for r,x in zip(req,z.items):
   t=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,threshold=r.threshold,limit=r.limit);self.assertEqual(records(t),records(x.receipt))
  self.assertFalse(hasattr(s,'_planned_patterns'))

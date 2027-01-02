import unittest
from unittest.mock import patch
import numpy as np
from .slab_anchor_envelope import (SlabAnchorSession,group_summary,chord_group_upper,orthogonal_group_upper,
    GROUP_BLOCK_BYTES,GROUP_INDEX_BYTES,ZONE_INDEX_BYTES)
from .repeated_interaction import build_anchor_block,delta_query,SequenceRequest
from .orthogonal_anchor import orthogonal_query
from .reading import _cos,LocalReadingSession,LocalPhaseChart
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import HarmonicCode,Event,Layout,NativeKnowledgeCore

class SlabAnchorTests(unittest.TestCase):
 def test_group_bounds_signed_zero_and_subnormal(self):
  checks=0;fallback=0
  for seed in range(10):
   rng=np.random.default_rng(seed+2301)
   for d in (16,64,256):
    q0=rng.normal(size=d).astype(np.float32)
    p=(rng.normal(size=(64,d))*10**rng.uniform(-20,3,size=(64,1))).astype(np.float32)
    p[:4]=0;p[4]=1e-14;p[16:32]=q0*(10**rng.uniform(-10,1,size=(16,1))).astype(np.float32);p[32:48]=-p[16:32];p[48:56]=0.;p[56:]=1e-20
    for a0 in (q0,np.zeros(d,np.float32),q0*1e-15):
     a=build_anchor_block(0,a0,tuple(p));starts=(0,16,32,48);ends=(16,32,48,64);group=group_summary(a,starts,ends)
     self.assertEqual(group.logical_bytes,4*GROUP_BLOCK_BYTES)
     for q in (q0,-q0,np.zeros(d,np.float32),q0*1e-15,(-q0+.005*rng.normal(size=d)).astype(np.float32),rng.normal(size=d).astype(np.float32)):
      c=orthogonal_query(a,q);ch=chord_group_upper(group,c.chord,0,4)
      if c.valid:ort=orthogonal_group_upper(group,c,0,4)
      else:ort=ch;fallback+=1
      exact=np.array([_cos(q,v,np.linalg.norm(q))for v in p])
      self.assertTrue(np.all(exact<=np.repeat(ch,16)+1e-14),(seed,d,float((exact-np.repeat(ch,16)).max())))
      self.assertTrue(np.all(exact<=np.repeat(ort,16)+1e-14),(seed,d,float((exact-np.repeat(ort,16)).max())))
      if c.valid:checks+=len(p)
  self.assertEqual(checks,11520);self.assertEqual(fallback,360)

 def test_live_exact_groups_caps_dormant_and_stale(self):
  b,rng=make_bank(seed=2301,width=256,n=128,zones=8);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,3);chart=LocalPhaseChart.gaussian(b.layout,2,seed=91)
  req=[SequenceRequest(c,full,chart=chart,delta=[0.,0.],threshold=.6)]
  for i in range(1,18):
   q=HarmonicCode(b.layout,tuple(-v if j==i%3 else v for j,v in enumerate(c.fields)))if i%3==0 else c
   a=activation(b,q)if i%2 else activation(b,q,3)
   mask=(0,1,2)if i%4 else(0,2);zones=a.zones[::2]if i%5==0 else None
   req.append(SequenceRequest(q,a,chart=chart,delta=[.01*i,-.005*i],active=mask,zones=zones,
       threshold=(.85,.6,.2,-1.)[i%4],limit=None if i%7==0 else 2))
  d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit)for r in req]
  needed=128*16*6+256*4+6*16
  # Each zone contains16 source pages; either group size gives one group.
  extra=8*(GROUP_INDEX_BYTES+6*GROUP_BLOCK_BYTES)+8*ZONE_INDEX_BYTES
  for size in (16,64):
   for mode in ('chord','orthogonal'):
    s=SlabAnchorSession(b,max_anchor_bytes=needed+extra,group_size=size,bound=mode);seen=[]
    orig=s._anchor_bound
    def spy(anchor,context,a,e):
      # _selected_subruns never crosses a dormant source zone; actual
      # selection verified by mapping the current cue context indirectly
      # through exact selected result and row-range transcript below.
      seen.append((a,e));return orig(anchor,context,a,e)
    with patch.object(s,'_anchor_bound',side_effect=spy):z=s.read_sequence(req,grouped_qualification=True)
    self.assertEqual(z.anchor_retained_bytes,needed+extra);self.assertEqual(z.group_summary_bytes,extra)
    self.assertEqual(z.group_build_local_bytes,128*36*6);self.assertGreater(z.groups_screened,0);self.assertGreater(z.groups_pruned,0)
    self.assertLessEqual(z.groups_false_surviving,z.groups_screened-z.groups_pruned)
    self.assertFalse(hasattr(s,'_slab'));self.assertFalse(hasattr(s,'_slab_metrics'))
    for t,x,r in zip(truth,z.items,req):
      self.assertEqual(records(t),records(x.receipt));self.assertEqual(t.counts.eligible_pages,x.receipt.counts.eligible_pages)
      for k in ('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin'):self.assertEqual(getattr(t,k),getattr(x.receipt,k))
      if x.receipt.complete_local_threshold_set:
        t2=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=None);self.assertEqual(records(t2),records(x.receipt))
    with patch('experiments.knowledge_core_unification.goa_orange_reading.repeated_interaction.build_anchor_block',side_effect=AssertionError('cap/scoping must refuse before source scan')):
      with self.assertRaises(MemoryError):SlabAnchorSession(b,max_anchor_bytes=needed+extra-1,group_size=size,bound=mode).read_sequence(req)
      with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,part),SequenceRequest(c,full)))
    # Explicit later singleton zone and role, trace only authorized anchor range.
    rr=SequenceRequest(c,part,active=(1,),zones=part.zones[:1],threshold=-1,limit=None)
    calls=[];orig=s._anchor_bound
    with patch.object(s,'_anchor_bound',side_effect=lambda ab,ct,a,e:(calls.append((ab.index,a,e)) or orig(ab,ct,a,e))):
      x=s.read_sequence((req[0],rr))
    zone=part.zones[0];self.assertTrue(calls);self.assertTrue(all(i==1 and a==16*zone and e==16*(zone+1)for i,a,e in calls))
    self.assertEqual(records(x.items[1].receipt),records(d.read(c,part,active=(1,),zones=part.zones[:1],threshold=-1,limit=None)))
  s=SlabAnchorSession(b,max_anchor_bytes=needed+extra,bound='orthogonal');old=s.read_sequence(req[:2])
  self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=full)
  with self.assertRaises(ValueError):s.read_sequence(req)
  self.assertFalse(hasattr(s,'_slab'))

 def test_exact_threshold_ties_and_empty(self):
  rng=np.random.default_rng(2391);lay=Layout();b=NativeKnowledgeCore(4,lay,capacity=32,seed=12)
  base=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+10.**(-10+i%6)*rng.normal(size=len(v))for v in base.fields]);zone=i%4
   a=b.plan(c,[float(k==zone)for k in range(4)],[0.]*4,[.5]*4,1);self.assertTrue(b.acquire(f'tie-{i:02}',c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True)))
  q=HarmonicCode(lay,tuple(-v for v in base.fields));d=LocalReadingSession(b);a=activation(b,q)
  exact=d.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in exact.hits]))
  full=activation(b,base);req=[SequenceRequest(base,full,threshold=-1.,limit=None)]
  for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
   for cap in (1,2,7,None):req.append(SequenceRequest(q,a,threshold=float(t),limit=cap))
  for mode in ('chord','orthogonal'):
   s=SlabAnchorSession(b,max_anchor_bytes=100000,bound=mode);z=s.read_sequence(req)
   for r,x in zip(req,z.items):
    t=d.read(r.code,r.activation,threshold=r.threshold,limit=r.limit);self.assertEqual(records(t),records(x.receipt))
    if x.receipt.complete_threshold_set:self.assertEqual(records(d.read(r.code,r.activation,threshold=r.threshold,limit=None)),records(x.receipt))
   empty=b.plan(q,[0.]*4,[0.]*4,[.5]*4,4);z=s.read_sequence((SequenceRequest(q,empty),SequenceRequest(q,empty)))
   self.assertEqual(z.anchor_retained_bytes,0);self.assertEqual(z.groups_screened,0);self.assertFalse(z.items[0].receipt.hits);self.assertFalse(z.items[1].receipt.hits)

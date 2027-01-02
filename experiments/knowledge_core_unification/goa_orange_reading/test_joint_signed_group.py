import unittest
from unittest.mock import patch
import numpy as np
from .joint_signed_group import (JointSignedSlabSession,patterns_for,build_joint_summary,joint_query,
    group_joint_upper,group_transfer_upper)
from .slab_anchor_envelope import SlabGroups,group_summary,orthogonal_group_upper
from .repeated_interaction import build_anchor_block,delta_query,SequenceRequest,_ids
from .orthogonal_anchor import orthogonal_query
from .reading import _cos,LocalReadingSession,LocalPhaseChart
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import HarmonicCode,Event,Layout,NativeKnowledgeCore

def component_groups(blocks,starts,ends):
    return SlabGroups(np.array(starts,np.int64),np.array(ends,np.int64),np.zeros(len(starts),np.int64),((0,0,len(starts)),),
        {i:group_summary(b,starts,ends)for i,b in blocks.items()},0)

class JointSignedGroupTests(unittest.TestCase):
 def test_joint_same_row_not_independent_extrema(self):
  self.assertEqual(len(patterns_for((0,1,2),True)),94);self.assertEqual(len(patterns_for((0,1,2),False)),26)
  q=np.zeros(16,np.float32);q[0]=1;different=np.zeros(16,np.float32);different[1]=1
  blocks={}
  for i in range(6):
   # Each row has only 3 aligned blocks, but every block has a
   # different row with cosine1. Independent maxima gives 1.
   p=tuple(q if (j+i)%6<3 else different for j in range(16))
   blocks[i]=build_anchor_block(i,q,p)
  s=component_groups(blocks,(0,),(16,));summary=build_joint_summary(blocks,s.start,s.end,False)
  contexts={i:joint_query(orthogonal_query(b,q))for i,b in blocks.items()}
  u,valid,_,unsupported=group_joint_upper(summary,s,contexts,0,1)
  self.assertFalse(unsupported);self.assertTrue(valid[0]);self.assertGreaterEqual(u[0],.5);self.assertLess(u[0],.501)
  independent=sum(orthogonal_group_upper(s.blocks[i],contexts[i].base,0,1)[0]for i in blocks)/6
  self.assertGreater(independent,.99)
  # Independently actual negative pair sign with positive role signs
  # must not be interpreted by compact physical sign-pattern prior.
  contexts[3]=joint_query(orthogonal_query(blocks[3],-q))
  u,valid,_,unsupported=group_joint_upper(summary,s,contexts,0,1)
  self.assertTrue(unsupported);self.assertFalse(valid[0]);self.assertEqual(u[0],1.)
  u,valid,_,unsupported=group_joint_upper(build_joint_summary(blocks,s.start,s.end,True),s,contexts,0,1)
  self.assertFalse(unsupported);self.assertTrue(valid[0])

 def test_adversarial_signed_ratio_bound_native_rows(self):
  checks=fallback=0
  for seed in range(12):
   rng=np.random.default_rng(seed+2401);blocks={};source={}
   for i,d in enumerate((16,64,32,128,64,16)):
    q=rng.normal(size=d).astype(np.float32);p=(rng.normal(size=(64,d))*10**rng.uniform(-8,3,size=(64,1))).astype(np.float32)
    p[:2]=0;p[2]=1e-20;p[3]=1e-12;p[16:32]=q*(10**rng.uniform(-8,2,size=(16,1))).astype(np.float32);p[32:48]=-p[16:32]
    source[i]=p;blocks[i]=build_anchor_block(i,q,tuple(p))
   s=component_groups(blocks,(0,16,32,48),(16,32,48,64));summary=build_joint_summary(blocks,s.start,s.end,True)
   for mask in ((0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)):
    ids,_=_ids(mask)
    for reg in ('same','reverse','near_reverse','random','scaled','zero','tiny'):
     contexts={};truth=[]
     for i in ids:
      a=blocks[i];q0=a.query
      q=(q0 if reg=='same'else -q0 if reg=='reverse'else(-q0+.005*rng.normal(size=len(q0))).astype(np.float32)if reg=='near_reverse'else
        rng.normal(size=len(q0)).astype(np.float32)if reg=='random'else q0*1e3 if reg=='scaled'else np.zeros_like(q0)if reg=='zero'else q0*1e-15)
      contexts[i]=joint_query(delta_query(a,q));truth.append([_cos(q,p,np.linalg.norm(q))for p in source[i]])
     u,v,_,_=group_joint_upper(summary,s,contexts,0,4);exact=np.mean(truth,axis=0)
     for j in range(4):
      if v[j]:
       self.assertTrue(np.all(exact[16*j:16*(j+1)]<=u[j]+1e-14),(seed,mask,reg,j,float((exact[16*j:16*(j+1)]-u[j]).max())))
       checks+=16
      else:fallback+=16;self.assertEqual(u[j],1.)
   # Stored summary budget includes explicit pattern key metadata.
   self.assertGreater(summary.logical_bytes,94*4*4)
  self.assertGreater(checks,18000);self.assertGreater(fallback,10000)

 def test_live_exact_cap_scope_and_unsupported_fallback(self):
  b,rng=make_bank(seed=2401,width=256,n=128,zones=8);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,3);chart=LocalPhaseChart.gaussian(b.layout,2,seed=91)
  req=[SequenceRequest(c,full,chart=chart,delta=[0.,0.],threshold=.6)]
  for i in range(1,18):
   q=HarmonicCode(b.layout,tuple(-v if j==i%3 else v for j,v in enumerate(c.fields)))if i%3==0 else c
   a=activation(b,q)if i%2 else activation(b,q,3)
   mask=(0,1,2)if i%4 else(0,2);zones=a.zones[::2]if i%5==0 else None
   req.append(SequenceRequest(q,a,chart=chart,delta=[.6*i,-.3*i],active=mask,zones=zones,
      threshold=(.85,.6,.2,-1.)[i%4],limit=None if i%7==0 else 2))
  d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit)for r in req]
  needed=128*16*6+256*4+6*16;offsets=tuple((z,16*z,16*(z+1))for z in range(8))
  for mode in ('compact','full'):
   s=JointSignedSlabSession(b,max_anchor_bytes=100000,group_size=16,patterns=mode);cap=needed+s._extra_anchor_bytes(offsets,tuple(range(6)))
   s=JointSignedSlabSession(b,max_anchor_bytes=cap,group_size=16,patterns=mode);z=s.read_sequence(req,grouped_qualification=True)
   self.assertEqual(z.anchor_retained_bytes,cap);self.assertEqual(z.patterns,26 if mode=='compact'else 94)
   self.assertEqual(z.group_summary_bytes+z.joint_summary_bytes,cap-needed)
   self.assertGreater(z.joint_valid_groups,0);self.assertEqual(z.joint_pruned_groups+z.independent_groups,z.groups_screened)
   if mode=='compact':self.assertGreater(z.joint_unsupported_groups,0)
   self.assertFalse(hasattr(s,'_joint'));self.assertFalse(hasattr(s,'_joint_metrics'))
   for t,x,r in zip(truth,z.items,req):
    self.assertEqual(records(t),records(x.receipt));self.assertEqual(t.counts.eligible_pages,x.receipt.counts.eligible_pages)
    for k in ('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin'):self.assertEqual(getattr(t,k),getattr(x.receipt,k))
    if x.receipt.complete_local_threshold_set:
      t2=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=None);self.assertEqual(records(t2),records(x.receipt))
   with patch('experiments.knowledge_core_unification.goa_orange_reading.repeated_interaction.build_anchor_block',side_effect=AssertionError('cap/scoping before source scan')):
    with self.assertRaises(MemoryError):JointSignedSlabSession(b,max_anchor_bytes=cap-1,group_size=16,patterns=mode).read_sequence(req)
    with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,part),SequenceRequest(c,full)))
   # Actual later one-zone/role: no joint or row numerical source arrays
   # from other zones. Trace actual group index and exact row interval.
   from . import joint_signed_group as jmod
   orig=jmod.group_joint_upper;calls=[];row=[];orig_row=s._anchor_bound
   with patch.object(jmod,'group_joint_upper',side_effect=lambda sm,sl,ct,a,e:(calls.append((tuple(ct),a,e))or orig(sm,sl,ct,a,e))):
    with patch.object(s,'_anchor_bound',side_effect=lambda ab,ct,a,e:(row.append((ab.index,a,e))or orig_row(ab,ct,a,e))):
     rr=SequenceRequest(c,part,active=(1,),zones=part.zones[:1],threshold=-1,limit=None);s.read_sequence((req[0],rr))
   zone=part.zones[0];self.assertEqual(calls,[((1,),zone,zone+1)]);self.assertTrue(all(i==1 and a==16*zone and e==16*(zone+1)for i,a,e in row))
  old=s.read_sequence(req[:2]);self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=full)
  with self.assertRaises(ValueError):s.read_sequence(req)
  self.assertFalse(hasattr(s,'_joint'))

 def test_exact_threshold_ties_and_empty(self):
  rng=np.random.default_rng(2491);lay=Layout();b=NativeKnowledgeCore(4,lay,capacity=32,seed=12)
  base=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+10.**(-10+i%6)*rng.normal(size=len(v))for v in base.fields]);zone=i%4
   a=b.plan(c,[float(k==zone)for k in range(4)],[0.]*4,[.5]*4,1);self.assertTrue(b.acquire(f'tie-{i:02}',c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True)))
  q=HarmonicCode(lay,tuple(-v for v in base.fields));d=LocalReadingSession(b);a=activation(b,q)
  exact=d.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in exact.hits]))
  full=activation(b,base);req=[SequenceRequest(base,full,threshold=-1.,limit=None)]
  for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
   for cap in (1,2,7,None):req.append(SequenceRequest(q,a,threshold=float(t),limit=cap))
  for mode in ('compact','full'):
   s=JointSignedSlabSession(b,max_anchor_bytes=100000,patterns=mode);z=s.read_sequence(req)
   for r,x in zip(req,z.items):
    t=d.read(r.code,r.activation,threshold=r.threshold,limit=r.limit);self.assertEqual(records(t),records(x.receipt))
    if x.receipt.complete_threshold_set:self.assertEqual(records(d.read(r.code,r.activation,threshold=r.threshold,limit=None)),records(x.receipt))
   empty=b.plan(q,[0.]*4,[0.]*4,[.5]*4,4);z=s.read_sequence((SequenceRequest(q,empty),SequenceRequest(q,empty)))
   self.assertEqual(z.anchor_retained_bytes,0);self.assertEqual(z.patterns,0);self.assertFalse(z.items[0].receipt.hits);self.assertFalse(z.items[1].receipt.hits)

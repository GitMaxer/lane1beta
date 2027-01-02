import unittest
from unittest.mock import patch
import numpy as np
from .repeated_interaction import RepeatedInteractionSession,SequenceRequest,build_anchor_block,delta_query,anchor_upper
from .reading import LocalReadingSession,LocalPhaseChart,_cos
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore

class RepeatedInteractionTests(unittest.TestCase):
 def test_delta_upper_adversarial(self):
  checks=0
  for seed in range(12):
   rng=np.random.default_rng(seed)
   for d in (16,64,128,256):
    p=(rng.normal(size=(64,d))*10.**rng.uniform(-20,4,size=(64,1))).astype(np.float32);p[:2]=0;p[2]=1e-14
    q0=rng.normal(size=d).astype(np.float32);a=build_anchor_block(0,q0,tuple(p))
    qs=(q0,(q0+1e-4*rng.normal(size=d)).astype(np.float32),(q0+.1*rng.normal(size=d)).astype(np.float32),-q0,np.zeros(d,np.float32),p[-1],rng.normal(size=d).astype(np.float32)*1e-15)
    for q in qs:
     u,_=anchor_upper(a,delta_query(a,q));exact=np.array([_cos(q,v,np.linalg.norm(q))for v in p])
     self.assertTrue(np.all(exact<=u+1e-14),(seed,d,float((exact-u).max())))
     checks+=len(p)
    self.assertGreater(delta_query(a,-q0).relative_delta,1.9)
  self.assertEqual(checks,21504)
  # Zero anchor and tiny sources can cross the new native denominator
  # cutoff; no clipped prior cosine or anchor denominator is reused.
  p0=np.stack([np.ones(16,np.float32),np.full(16,1e-20,np.float32),np.full(16,1e-7,np.float32)])
  a0=build_anchor_block(0,np.zeros(16,np.float32),tuple(p0));qq=np.ones(16,np.float32)
  up,_=anchor_upper(a0,delta_query(a0,qq));self.assertTrue(np.all(np.array([_cos(qq,v,np.linalg.norm(qq))for v in p0])<=up))
  q=np.ones(16,np.float32);p=np.ones((4,16),np.float32);a=build_anchor_block(0,q,tuple(p))
  with self.assertRaises(ValueError):delta_query(a,np.full(16,1e20,np.float32))
  with self.assertRaises(ValueError):build_anchor_block(0,q,tuple(np.full((4,16),1e20,np.float32)))
 def test_actual_sequence_exact_masks_phase_and_no_cross_call(self):
  for width in (256,512):
   b,rng=make_bank(seed=991+width,width=width,n=96,zones=8);c=b.pages[0].code;full=activation(b,c);chart=LocalPhaseChart.gaussian(b.layout,2,seed=8);other=LocalPhaseChart.gaussian(b.layout,2,seed=9)
   requests=[SequenceRequest(c,full,chart=chart,delta=[0.,0.],threshold=.2)]
   requests.append(SequenceRequest(c,full,chart=chart,delta=[0.,0.],threshold=.2))
   for j in range(1,12):
    a=activation(b,c,1+j%8);mask=(0,1,2)if j%3==0 else(2,0)if j%3==1 else(1,)
    phase=('object','context')if j%2 else('relation',)
    requests.append(SequenceRequest(c,a,chart=chart if j%4 else other,delta=[.01*j,(-1)**j*.5*j],phase_roles=phase,active=mask,zones=a.zones[::2],threshold=.2 if j%2 else .6,limit=None if j%5==0 else 2))
   needed=96*16*6+width*4+6*16;s=RepeatedInteractionSession(b,max_anchor_bytes=needed);d=LocalReadingSession(b);batch=s.read_sequence(requests);self.assertEqual(batch.anchor_retained_bytes,needed)
   for i,(r,x)in enumerate(zip(requests,batch.items)):
    truth=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,phase_roles=r.phase_roles,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit);self.assertEqual(records(truth),records(x.receipt));d.qualify_result(truth,activation=r.activation)
    self.assertEqual(x.stats.anchor_initialization,i==0)
    if i and x.receipt.hits:self.assertGreater(x.receipt.counts.payload_bytes_read,0)
   self.assertEqual(batch.qualification_censuses,len(requests))
   self.assertLess(batch.items[1].stats.max_relative_delta,1e-12)
   again=s.read_sequence(requests[:2]);self.assertEqual(again.items[0].stats.anchor_payload_bytes,batch.items[0].stats.anchor_payload_bytes)
   with self.assertRaises(MemoryError):RepeatedInteractionSession(b,max_anchor_bytes=needed-1).read_sequence(requests)
   self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
   with self.assertRaises(ValueError):s.read_sequence(requests[:2])
   with self.assertRaises(ValueError):s.qualify_result(batch.items[0].receipt,activation=full)
 def test_uncovered_prevalidation_and_near_ties(self):
  rng=np.random.default_rng(16);lay=Layout();b=NativeKnowledgeCore(4,lay,capacity=32,seed=9);base=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles]);q=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+rng.normal(0,10.**(-10+i%6),size=len(v))for v in base.fields]);zone=i%4;a=b.plan(c,[float(k==zone)for k in range(4)],[0.]*4,[.5]*4,1);self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True)))
  a=activation(b,q);s=RepeatedInteractionSession(b,max_anchor_bytes=100000);d=LocalReadingSession(b)
  with patch('experiments.knowledge_core_unification.goa_orange_reading.repeated_interaction.build_anchor_block',side_effect=AssertionError('uncovered source scanned')):
   with self.assertRaises(ValueError):s.read_sequence([SequenceRequest(q,a,active=(0,)),SequenceRequest(q,a,active=(0,1))])
   with self.assertRaises(ValueError):s.read_sequence([SequenceRequest(q,a,zones=a.zones[:1]),SequenceRequest(q,a)])
  truth=d.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in truth.hits]))
  requests=[SequenceRequest(q,a,threshold=float(t),limit=k)for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf))for k in (1,2,7,None)]
  r=s.read_sequence(requests)
  for req,x in zip(requests,r.items):
   v=d.read(req.code,req.activation,threshold=req.threshold,limit=req.limit);self.assertEqual(records(v),records(x.receipt))
   if x.receipt.complete_threshold_set:
    self.assertEqual(records(x.receipt),records(d.read(req.code,req.activation,threshold=req.threshold,limit=None)))
  empty=b.plan(q,[0.]*4,[0.]*4,[.5]*4,4);z=s.read_sequence([SequenceRequest(q,empty),SequenceRequest(q,empty)])
  self.assertEqual(z.anchor_retained_bytes,0);self.assertFalse(z.items[0].receipt.hits);self.assertFalse(z.items[1].receipt.hits)
 def test_actual_revision_and_separate_activation_authority(self):
  b,_=make_bank(n=24,zones=4);old=b.pages[0];donor=b.pages[1];c=old.code;changed=c.replace('object',donor.code.fields[0]);full=activation(b,c);part=activation(b,c,2)
  s=RepeatedInteractionSession(b,max_anchor_bytes=100000);batch=s.read_sequence((SequenceRequest(c,full),SequenceRequest(c,part)))
  with self.assertRaises(ValueError):s.qualify_result(batch.items[1].receipt,activation=full)
  foreign,_=make_bank(n=24,zones=4);fa=activation(foreign,foreign.pages[0].code)
  with patch('experiments.knowledge_core_unification.goa_orange_reading.repeated_interaction.build_anchor_block',side_effect=AssertionError('foreign source scanned')):
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,full),SequenceRequest(foreign.pages[0].code,fa)))
  before={p.key:(p,p.fingerprint)for p in b.pages};a=b.plan(changed,[float(k==old.zone)for k in range(b.zones)],[0.]*b.zones,[.5]*4,1)
  self.assertTrue(b.acquire(old.key,changed,a,Event(changed.fingerprint,1000,old.zone,1,1,.95,True),expected_revision=old.revision,role='object'))
  with self.assertRaises(ValueError):s.qualify_result(batch.items[0].receipt,activation=full)
  fresh=RepeatedInteractionSession(b,max_anchor_bytes=100000);a2=activation(b,changed);req=(SequenceRequest(changed,a2),SequenceRequest(changed,a2,threshold=.6));out=fresh.read_sequence(req);d=LocalReadingSession(b)
  for r,x in zip(req,out.items):self.assertEqual(records(x.receipt),records(d.read(r.code,r.activation,threshold=r.threshold,limit=r.limit)))
  self.assertTrue(all(p is before[p.key][0] and p.fingerprint==before[p.key][1] for p in b.pages if p.key!=old.key))
 def test_grouped_actual_activation_pin_qualification(self):
  from .benchmark_multi_screen import CountingBank
  b,_=make_bank(n=24,zones=4,bank_type=CountingBank);c=b.pages[0].code;full=activation(b,c);part=activation(b,c,2);chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
  req=tuple(SequenceRequest(c,full if i<2 or i==4 else part,chart=chart,delta=[.01*i,0.])for i in range(6))
  s=RepeatedInteractionSession(b,max_anchor_bytes=100000);before=b.calls;old=s.read_sequence(req);self.assertEqual(b.calls-before,6)
  before=b.calls;new=s.read_sequence(req,grouped_qualification=True);self.assertEqual(b.calls-before,2);self.assertEqual(new.qualification_censuses,2);self.assertEqual(new.qualification_mode,'grouped')
  self.assertLessEqual(new.qualification_source_bytes,old.qualification_source_bytes)
  for a,z in zip(old.items,new.items):self.assertEqual(records(a.receipt),records(z.receipt));self.assertEqual(a.receipt.counts.payload_bytes_read,z.receipt.counts.payload_bytes_read)
  with self.assertRaises(ValueError):s.qualify_result(new.items[2].receipt,activation=full)
  before=b.calls;again=s.read_sequence(req,grouped_qualification=True);self.assertEqual(b.calls-before,2);self.assertEqual(again.anchor_retained_bytes,new.anchor_retained_bytes)

import unittest
import numpy as np
from .orthogonal_anchor import orthogonal_query,orthogonal_upper,OrthogonalAnchorSession
from .repeated_interaction import build_anchor_block,delta_query,anchor_upper,SequenceRequest,RepeatedInteractionSession
from .fixtures import make_bank,activation,records
from .reading import _cos,LocalPhaseChart,LocalReadingSession
from ziwago.memory.native_knowledge_core import HarmonicCode,Event

class OrthogonalAnchorTests(unittest.TestCase):
 def test_outward_adversarial(self):
  checks=0;fallback=0;reversal_gain=[]
  for seed in range(12):
   rng=np.random.default_rng(seed)
   for d in (16,64,256,512):
    p=(rng.normal(size=(64,d))*10**rng.uniform(-20,3,size=(64,1))).astype(np.float32);p[:2]=0;p[2]=1e-14
    q0=rng.normal(size=d).astype(np.float32);p[3]=q0;p[4]=-q0
    anchors=(q0,q0*1e-15,np.zeros(d,np.float32),q0*1e3)
    for ac in anchors:
     a=build_anchor_block(0,ac,tuple(p))
     for i,q in enumerate((q0,-q0,(-q0+1e-6*rng.normal(size=d)).astype(np.float32),q0*.1,q0*1e3,np.zeros(d,np.float32),p[3],p[4],rng.normal(size=d).astype(np.float32),np.full(d,1e-15,np.float32))):
      c=orthogonal_query(a,q);ch,_=anchor_upper(a,c.chord)
      if c.valid:
       u,_=orthogonal_upper(a,c);exact=np.array([_cos(q,v,np.linalg.norm(q))for v in p])
       if ac is q0 and i==1:reversal_gain.append(float(np.mean(ch-u)))
       self.assertTrue(np.all(exact<=u+1e-14),(seed,d,i,float((exact-u).max())))
       self.assertTrue(np.all(exact<=np.minimum(u,ch)+1e-14));checks+=len(p)
      else:
       fallback+=1;self.assertIsNotNone(c.fallback)
       self.assertTrue(np.all(np.array([_cos(q,v,np.linalg.norm(q))for v in p])<=ch+1e-14))
  self.assertGreater(checks,50000);self.assertGreater(fallback,0);self.assertGreater(np.mean(reversal_gain),.5)
  a=build_anchor_block(0,np.ones(16,np.float32),tuple(np.ones((4,16),np.float32)))
  with self.assertRaises(ValueError):orthogonal_query(a,np.full(16,1e20,np.float32))

 def test_actual_sign_flip_and_roles(self):
  for width in (256,512):
   b,rng=make_bank(seed=222+width,width=width,n=64,zones=8);c=b.pages[0].code;chart=LocalPhaseChart.gaussian(b.layout,2,seed=12)
   req=[]
   for j in range(18):
    signs=([1,1,1]if j<2 else[-1,-1,-1]if j%3==0 else[-1,1,-1]if j%3==1 else[1,-1,1])
    q=HarmonicCode.from_fields(b.layout,[v*sgn+(rng.normal(size=len(v))*1e-6 if j%2 else 0)for v,sgn in zip(c.fields,signs)])
    a=activation(b,q)if j%4 else activation(b,q,4)
    if j==0:a=activation(b,q)
    req.append(SequenceRequest(q,a,chart=chart,delta=[0.,0.]if j%2 else [.02*j,-.015*j],active=(0,1,2)if j%4 else(0,2)if j else(0,1,2),
         threshold=.2 if j%2 else .6,limit=None if j%5==0 else 2))
   needed=64*16*6+width*4+6*16
   d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,threshold=r.threshold,limit=r.limit)for r in req]
   for mode in ('orthogonal','minimum'):
    s=OrthogonalAnchorSession(b,max_anchor_bytes=needed,mode=mode);z=s.read_sequence(req,grouped_qualification=True)
    self.assertEqual(z.anchor_retained_bytes,needed);self.assertGreater(z.orthogonal_rows,0)
    self.assertFalse(hasattr(s,'_orth_stats'))
    for t,x,r in zip(truth,z.items,req):
     self.assertEqual(records(t),records(x.receipt))
     for key in ('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin'):self.assertEqual(getattr(t,key),getattr(x.receipt,key))
     if x.receipt.complete_local_threshold_set:
      t2=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,threshold=r.threshold,limit=None);self.assertEqual(records(t2),records(x.receipt))
    again=s.read_sequence(req[:2]);self.assertEqual(again.anchor_retained_bytes,needed)
    self.assertEqual(again.items[0].stats.anchor_payload_bytes,z.items[0].stats.anchor_payload_bytes)
   s=OrthogonalAnchorSession(b,max_anchor_bytes=needed)
   with self.assertRaises(ValueError):s.read_sequence((SequenceRequest(c,activation(b,c,1)),SequenceRequest(c,activation(b,c))))
   self.assertFalse(hasattr(s,'_orth_stats'))
   old=s.read_sequence((SequenceRequest(c,activation(b,c)),))
   a=activation(b,c);self.assertTrue(b.learn(a,Event(c.fingerprint,1000,a.zones[0],1,1,.95,True)))
   with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=a)
   with self.assertRaises(ValueError):s.read_sequence(req)
   self.assertFalse(hasattr(s,'_orth_stats'))

 def test_true_threshold_and_rank_ties(self):
  from ziwago.memory.native_knowledge_core import Layout,NativeKnowledgeCore
  rng=np.random.default_rng(2291);lay=Layout();b=NativeKnowledgeCore(4,lay,capacity=32,seed=12)
  base=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+10.**(-10+i%6)*rng.normal(size=len(v))for v in base.fields]);zone=i%4
   a=b.plan(c,[float(k==zone)for k in range(4)],[0.]*4,[.5]*4,1)
   self.assertTrue(b.acquire(f'tie-{i:02}',c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True)))
  q=HarmonicCode(lay,tuple(-v for v in base.fields));d=LocalReadingSession(b);a=activation(b,q)
  exact=d.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in exact.hits]))
  full=activation(b,base);req=[SequenceRequest(base,full,threshold=-1.,limit=None)]
  for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
   for cap in (1,2,7,None):req.append(SequenceRequest(q,a,threshold=float(t),limit=cap))
  for mode in ('orthogonal','minimum'):
   s=OrthogonalAnchorSession(b,max_anchor_bytes=100000,mode=mode);z=s.read_sequence(req)
   for r,x in zip(req,z.items):
    t=d.read(r.code,r.activation,threshold=r.threshold,limit=r.limit);self.assertEqual(records(t),records(x.receipt))
    if x.receipt.complete_threshold_set:self.assertEqual(records(d.read(r.code,r.activation,threshold=r.threshold,limit=None)),records(x.receipt))

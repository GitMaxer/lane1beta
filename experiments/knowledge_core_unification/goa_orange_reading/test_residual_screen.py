import unittest
from dataclasses import replace
import numpy as np
from .residual_screen import ResidualScreenSession,pack_residual,pair_upper
from .reading import LocalPhaseChart,_cos
from .multi_screen import MultiScreenSession
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore

class ResidualTests(unittest.TestCase):
 def test_upper_adversarial(self):
  checks=0
  for seed in range(10):
   rng=np.random.default_rng(seed)
   for d in (16,64,128):
    p=(rng.normal(size=(64,d))*10.**rng.uniform(-20,5,size=(64,1))).astype(np.float32)
    p[0]=0;p[1]=np.float32(1e-14)
    for count in (1,8,d//2,d):
     coords=tuple((j*d)//count for j in range(count));b=pack_residual(0,p,coords)
     qs=[rng.normal(size=d).astype(np.float32),-p[-1],p[-1],np.zeros(d,np.float32),np.roll(p[-1],1)]
     # Dominant omitted tail, opposite signed cancellation on selected axis.
     q=np.ones(d,np.float32);q[list(coords)]=-1e-3;qs.append(q)
     for q in qs:
      u,rad,_,_=pair_upper(b,q);exact=np.array([_cos(q,x,np.linalg.norm(q)) for x in p])
      self.assertTrue(np.all(exact<=u+1e-14),(seed,d,count,float((exact-u).max())))
      checks+=len(p)
  self.assertEqual(checks,46080)
 def test_exact_masks_phase_subsets_and_budget(self):
  for width in (256,512):
   b,rng=make_bank(seed=53+width,n=64,zones=8,width=width);c0=b.pages[0].code;full=activation(b,c0);s=ResidualScreenSession(b,max_prepared_bytes=1000000);ms=MultiScreenSession(b,max_prepared_bytes=1000000)
   screens=tuple(s.prepare_role(i,c0,full,packing='slab',storage='fp32' if i%2 else 'int16') for i in range(3));chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
   for mask in ((0,1,2),(2,0)):
    p=ms.prepare_C(c0,full,active=mask,packing='slab')
    for count in (8,16,32,64):
     res=s.prepare_residual(c0,full,active=mask,coordinates=count)
     for j in range(8):
      c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v)) for v in b.pages[j].code.fields]);a=activation(b,c,1+j%8);sel=a.zones[::2] if j%2 else a.zones;kw=dict(chart=chart,delta=[.1,.2]) if j%3==0 else {}
      for t,k in ((-.2,1),(.2,2),(.8,None)):
       d=s.read(c,a,active=mask,zones=sel,threshold=t,limit=k,**kw);x=s.read_residual_C(tuple(screens[i] for i in mask),res,c,a,zones=sel,threshold=t,limit=k,**kw);y=ms.read_screened_C(p,c,a,zones=sel,threshold=t,limit=k,**kw)
       self.assertEqual(records(d),records(x.receipt));self.assertEqual(records(d),records(y.receipt));self.assertIs(s.qualify_result(x.receipt,activation=a),x.receipt)
     self.assertEqual(res.logical_bytes,sum(x.logical_bytes for x in res.blocks))
   a=activation(b,c0);res=s.prepare_residual(c0,a)
   with self.assertRaises(ValueError):s.read_residual_C(screens,replace(res),c0,a)
   self.assertTrue(b.learn(a,Event(c0.fingerprint,1000,a.zones[0],1,1,.95,True)))
   with self.assertRaises(ValueError):s.read_residual_C(screens,res,c0,a)
 def test_near_ties_and_zero(self):
  rng=np.random.default_rng(77);lay=Layout();b=NativeKnowledgeCore(1,lay,capacity=32,seed=9);base=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);q=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+rng.normal(0,10.**(-10+i%6),size=len(v)) for v in base.fields]);a=activation(b,c);self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True)))
  a=activation(b,q);s=ResidualScreenSession(b,max_prepared_bytes=500000);p=tuple(s.prepare_role(i,q,a,packing='slab',storage='fp32') for i in range(3))
  d=s.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in d.hits]))
  for count in (8,16,32,64):
   r=s.prepare_residual(q,a,coordinates=count)
   for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
    for k in (1,2,7,None):
     x=s.read_residual_C(p,r,q,a,threshold=float(t),limit=k);y=s.read(q,a,threshold=float(t),limit=k);self.assertEqual(records(x.receipt),records(y))
  empty=b.plan(q,[0.],[0.],[.5]*4,1);x=s.read_residual_C(p,r,q,empty);self.assertFalse(x.receipt.hits);self.assertEqual(x.stats.local_matrix_bytes_read,0);self.assertEqual(x.receipt.counts.query_interactions,0)
  small=ResidualScreenSession(b,max_prepared_bytes=100)
  with self.assertRaises(MemoryError):small.prepare_residual(q,a,coordinates=8)
 def test_empty_scope_and_overflow_refusal(self):
  b,_=make_bank(n=8,zones=4);c=b.pages[0].code;empty=b.plan(c,[0.]*4,[0.]*4,[.5]*4,4);s=ResidualScreenSession(b,max_prepared_bytes=100000)
  p=tuple(s.prepare_role(i,c,empty,packing='slab') for i in range(3));r=s.prepare_residual(c,empty)
  x=s.read_residual_C(p,r,c,empty,threshold=-1,limit=None);self.assertEqual(x.stats.prepared_bytes,sum(b.index_bytes for b in r.blocks));self.assertEqual(x.stats.matrix_calls,0);self.assertFalse(x.receipt.hits)
  self.assertIs(s.qualify_result(x.receipt,activation=empty),x.receipt)
  with self.assertRaises(ValueError):pack_residual(0,np.full((1,64),1e20,np.float32),(0,1))
  b=pack_residual(0,np.ones((4,64),np.float32),(0,1))
  with self.assertRaises(ValueError):pair_upper(b,np.full(64,1e20,np.float32))

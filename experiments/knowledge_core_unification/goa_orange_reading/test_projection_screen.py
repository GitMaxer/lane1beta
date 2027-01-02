import unittest
from dataclasses import replace
import numpy as np
from .projection_screen import (ProjectionScreenSession,pack_projection,projected_upper,gram_operator_upper,contract_basis,allocate_ranks,
    _projected_upper,sliced_projection)
from .reading import LocalPhaseChart,_cos
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore

class ProjectionScreenTests(unittest.TestCase):
 def test_contraction_and_adversarial_bounds(self):
  checks=0
  b=np.eye(16,dtype=np.float32)*1.01;self.assertGreater(gram_operator_upper(b),1.)
  c,ub,f=contract_basis(b);self.assertLessEqual(ub,1.);self.assertLessEqual(np.linalg.svd(c.astype(np.float64),compute_uv=False).max(),1.)
  for seed in range(8):
   rng=np.random.default_rng(seed)
   for d in (16,64,128):
    p=(rng.normal(size=(64,d))*10.**rng.uniform(-20,4,size=(64,1))).astype(np.float32);p[:2]=0.;p[2]=1e-14
    # Deliberately dominant source directions with substantial omitted energy.
    p[3:32,:d//2]*=.001;p[32:,d//2:]*=.001
    for rank in (1,4,d//2,d):
     x=pack_projection(0,p,rank);self.assertLessEqual(x.gram_upper,1.)
     bv=x.basis.astype(np.float64);true_res=np.sqrt(np.maximum(0,np.sum(p.astype(np.float64)**2,axis=1)-np.sum((p.astype(np.float64)@bv.T)**2,axis=1)))
     self.assertTrue(np.all(true_res<=x.residual64+1e-12))
     queries=(rng.normal(size=d).astype(np.float32),p[-1],-p[-1],np.zeros(d,np.float32),np.roll(p[-1],1),rng.normal(size=d).astype(np.float32)*1e-10)
     for q in queries:
      up,_,_,_=projected_upper(x,q);exact=np.array([_cos(q,v,np.linalg.norm(q))for v in p])
      self.assertTrue(np.all(exact<=up+1e-14),(seed,d,rank,float((exact-up).max())))
      checks+=len(p)
  self.assertEqual(checks,36864)
  with self.assertRaises(ValueError):pack_projection(0,np.full((1,64),1e20,np.float32),4)
  x=pack_projection(0,np.ones((4,64),np.float32),4)
  with self.assertRaises(ValueError):projected_upper(x,np.full(64,1e20,np.float32))
 def test_source_only_rank_budget_masks_and_scope(self):
  for width in (256,512):
   b,rng=make_bank(seed=871+width,width=width,n=96,zones=8);c0=b.pages[0].code;full=activation(b,c0);chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
   cap=96*(268+3*(32*4+20))+2*(width-64)
   for mask in ((0,1,2),(2,0),(1,)):
    for allproj in (False,True):
     if len(mask)==1 and not allproj:continue
     s=ProjectionScreenSession(b,max_prepared_bytes=cap);screens=()if allproj else tuple(s.prepare_role(i,c0,full,storage='fp32',packing='slab')for i in mask)
     r=s.prepare_projection(c0,full,active=mask,project_roles=allproj)
     self.assertLessEqual(s.prepared_bytes,cap);self.assertEqual(r.logical_bytes,sum(x.logical_bytes for x in r.blocks))
     for i in range(8):
      c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v))for v in b.pages[i].code.fields]);a=activation(b,c,1+i);sel=a.zones[::2]if i%2 else a.zones;kw=dict(chart=chart,delta=[.1,.2])if i%3==0 else{}
      for t,k in ((-.2,1),(.2,2),(.8,None)):
       d=s.read(c,a,active=mask,zones=sel,threshold=t,limit=k,**kw);x=s.read_projected_C(screens,r,c,a,zones=sel,threshold=t,limit=k,**kw)
       self.assertEqual(records(x.receipt),records(d));self.assertIs(s.qualify_result(x.receipt,activation=a),x.receipt)
     empty=b.plan(c0,[0.]*8,[0.]*8,[.5]*4,8);x=s.read_projected_C(screens,r,c0,empty);self.assertFalse(x.receipt.hits);self.assertEqual(x.stats.query_transform_calls,0)
     with self.assertRaises(ValueError):s.read_projected_C(screens,replace(r),c0,full)
   self.assertTrue(b.learn(full,Event(c0.fingerprint,1000,full.zones[0],1,1,.95,True)))
   with self.assertRaises(ValueError):s.read_projected_C(screens,r,c0,full)
 def test_near_ties_and_fragment_context(self):
  rng=np.random.default_rng(77);lay=Layout();b=NativeKnowledgeCore(4,lay,capacity=32,seed=9);base=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles]);q=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
  for i in range(32):
   c=HarmonicCode.from_fields(lay,[v+rng.normal(0,10.**(-10+i%6),size=len(v))for v in base.fields]);zone=i%4;a=b.plan(c,[float(k==zone)for k in range(4)],[0.]*4,[.5]*4,1);self.assertTrue(b.acquire(f't{i:02}',c,a,Event(c.fingerprint,i+1,zone,1,1,.95,True)))
  a=activation(b,q);s=ProjectionScreenSession(b,max_prepared_bytes=50000);r=s.prepare_projection(q,a,project_roles=True);d=s.read(q,a,threshold=-1,limit=None);mid=float(np.median([h.score for h in d.hits]))
  for t in (np.nextafter(mid,-np.inf),mid,np.nextafter(mid,np.inf)):
   for k in (1,2,7,None):
    for sel in (a.zones,tuple(sorted(a.zones)[::2])):
     x=s.read_projected_C((),r,q,a,threshold=float(t),limit=k,zones=sel);y=s.read(q,a,threshold=float(t),limit=k,zones=sel);self.assertEqual(records(x.receipt),records(y))
     self.assertLessEqual(x.stats.query_transform_calls,len(r.blocks));self.assertLessEqual(x.stats.basis_bytes_read,sum(z.basis_bytes for z in r.blocks))
  rank,used=allocate_ranks((16,64,64),32,10000);self.assertLessEqual(used,10000);self.assertTrue(all(k>=1 for k in rank))
  with self.assertRaises(MemoryError):allocate_ranks((64,64),32,1)
  b0=pack_projection(0,np.concatenate((np.zeros((2,16),np.float32),np.ones((2,16),np.float32))),4);q0=np.ones(16,np.float32)
  z=_projected_upper(sliced_projection(b0,0,2),q0);self.assertEqual(z[-1],0)
  y=_projected_upper(sliced_projection(b0,2,4),q0,z[-3]);self.assertEqual(y[-1],1)
  with self.assertRaises(ValueError):_projected_upper(sliced_projection(b0,2,4),q0.copy(),y[-3])
 def test_fail_closed_and_actual_source_revision(self):
  from unittest.mock import patch
  from . import projection_screen as module
  with patch.object(module,'gram_operator_upper',return_value=1.001):
   with self.assertRaises(ValueError):module.contract_basis(np.eye(8,dtype=np.float32))
  b,_=make_bank(n=24,zones=4);old=b.pages[0];donor=b.pages[1];c=old.code;changed=c.replace('object',donor.code.fields[0]);a=activation(b,c);s=ProjectionScreenSession(b,max_prepared_bytes=50000);r=s.prepare_projection(c,a,project_roles=True)
  prior=s.read_projected_C((),r,c,a);s.qualify_result(prior.receipt,activation=a)
  foreign=ProjectionScreenSession(b,max_prepared_bytes=50000);other=foreign.prepare_projection(c,a,project_roles=True)
  with self.assertRaises(ValueError):s.read_projected_C((),other,c,a)
  before={p.key:(p,p.fingerprint)for p in b.pages};a2=b.plan(changed,[float(k==old.zone)for k in range(b.zones)],[0.]*b.zones,[.5]*4,1)
  self.assertTrue(b.acquire(old.key,changed,a2,Event(changed.fingerprint,1000,old.zone,1,1,.95,True),expected_revision=old.revision,role='object'))
  with self.assertRaises(ValueError):s.qualify_result(prior.receipt,activation=a)
  a3=activation(b,changed)
  with self.assertRaises(ValueError):s.read_projected_C((),r,changed,a3)
  fresh=ProjectionScreenSession(b,max_prepared_bytes=50000);prep=fresh.prepare_projection(changed,a3,project_roles=True);v=fresh.read_projected_C((),prep,changed,a3,threshold=-1,limit=None);d=fresh.read(changed,a3,threshold=-1,limit=None)
  self.assertEqual(records(v.receipt),records(d));fresh.qualify_result(v.receipt,activation=a3)
  self.assertTrue(all(p is before[p.key][0] and p.fingerprint==before[p.key][1] for p in b.pages if p.key!=old.key))

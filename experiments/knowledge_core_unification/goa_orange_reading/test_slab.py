import unittest
import numpy as np
from .slab import authorized_runs
from .fixtures import make_bank,activation,records
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from .reading import LocalPhaseChart

class SlabTests(unittest.TestCase):
 def test_runs(self):
  offsets=((0,0,3),(2,3,7),(4,7,9),(6,9,13))
  self.assertEqual(list(authorized_runs(offsets,(0,4))),[((0,0,3),),((4,7,9),)])
  self.assertEqual(list(authorized_runs(offsets,(0,1,2))),[((0,0,3),(2,3,7))])
  self.assertEqual(list(authorized_runs(offsets,())),[])
  with self.assertRaises(ValueError):list(authorized_runs(((0,0,3),(1,4,5)),(0,)))
 def test_all_modes_exact_and_byte_accounting(self):
  b,rng=make_bank(n=96,zones=8);c=b.pages[0].code;a=activation(b,c);h=HybridScreenSession(b,max_prepared_bytes=2000000);m=MultiScreenSession(b,max_prepared_bytes=2000000)
  for storage in ('fp32','int16'):
   rz,rs=(tuple(h.prepare_role(i,c,a,storage=storage,packing=packing) for i in range(3)) for packing in ('zones','slab'))
   mz,ms=(m.prepare_C(c,a,storage=storage,packing=packing) for packing in ('zones','slab'))
   self.assertEqual(mz.logical_bytes,ms.logical_bytes);self.assertEqual(mz.build_source_bytes,ms.build_source_bytes)
   for p in rs:
    for block in p.blocks:self.assertTrue(np.shares_memory(block.matrix,p.slab.matrix))
    self.assertFalse(p.slab.matrix.flags.writeable)
   for g in ms.groups:
    for j,block in enumerate(g.blocks):self.assertTrue(np.shares_memory(block.matrix,ms.slab.blocks[j].matrix))
   for sel,runs in ((tuple(a.zones),1),(tuple(sorted(a.zones)[::2]),4),((),0)):
    # Zone subset order is governed by actual plan, never physical slab order.
    rc=[h.read_screened_roles(p,c,a,zones=sel) for p in (rz,rs)]
    hc=[h.read_hybrid_C(p,c,a,zones=sel) for p in (rz,rs)]
    mc=[m.read_screened_C(p,c,a,zones=sel) for p in (mz,ms)]
    for x,y in zip(*[r.receipts for r in rc]):self.assertEqual(records(x),records(y))
    self.assertEqual(rc[1].stats.matrix_calls,3*runs);self.assertEqual(rc[0].stats.matrix_bytes_read,rc[1].stats.matrix_bytes_read)
    self.assertEqual(hc[1].stats.matrix_calls,3*runs);self.assertEqual(hc[0].stats.local_matrix_bytes_read,hc[1].stats.local_matrix_bytes_read)
    self.assertEqual(mc[1].stats.matrix_calls,6*runs)
    for r in (hc,mc):self.assertEqual(records(r[0].receipt),records(r[1].receipt));self.assertEqual(r[0].stats.local_matrix_bytes_read,r[1].stats.local_matrix_bytes_read)
    self.assertEqual(records(hc[1].receipt),records(mc[1].receipt))
    h.qualify_results(*rc[1].receipts,activation=a);h.qualify_result(hc[1].receipt,activation=a);m.qualify_result(mc[1].receipt,activation=a)
   mixed=(rs[0],rz[1],rs[2]);chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
   ac=b.plan(c,[float(i%2==0) for i in range(8)],[0.]*8,[.5]*4,8)
   kw=dict(chart=chart,delta=[.1,.2],threshold=-1,limit=None)
   self.assertEqual(records(h.read_hybrid_C(mixed,c,ac,**kw).receipt),records(h.read(c,ac,**kw)))
   self.assertEqual(records(m.read_screened_C(ms,c,ac,**kw).receipt),records(m.read(c,ac,**kw)))
 def test_exact_address_ranges_and_stale(self):
  from unittest.mock import patch
  from . import role_screen,multi_screen,hybrid_screen
  from ziwago.memory.native_knowledge_core import Event
  b,_=make_bank(n=64,zones=8);c=b.pages[0].code;a=activation(b,c);selected=tuple(sorted(a.zones)[::2]);h=HybridScreenSession(b,max_prepared_bytes=2000000);m=MultiScreenSession(b,max_prepared_bytes=2000000)
  p=tuple(h.prepare_role(i,c,a,packing='slab') for i in range(3));q=m.prepare_C(c,a,packing='slab')
  role_original=role_screen.role_bounds;multi_original=multi_screen.block_bounds
  def role_checked(block,v):
   assert all(page.zone in selected for page in block.pages)
   self.assertEqual(block.matrix.shape[0],len(block.pages))
   return role_original(block,v)
  def multi_checked(block,v):
   slab=next(s for s in q.slab.blocks if s.index==block.index)
   addr=block.matrix.__array_interface__['data'][0];base=slab.matrix.__array_interface__['data'][0]
   start=(addr-base)//slab.matrix.strides[0];stop=start+len(block.matrix)
   self.assertTrue(np.shares_memory(block.matrix,slab.matrix))
   self.assertTrue(all(page.zone in selected for page in q.slab.pages[start:stop]))
   return multi_original(block,v)
  with patch.object(role_screen,'role_bounds',role_checked),patch.object(hybrid_screen,'role_bounds',role_checked),patch.object(multi_screen,'block_bounds',multi_checked):
   h.read_screened_roles(p,c,a,zones=selected);x=h.read_hybrid_C(p,c,a,zones=selected);y=m.read_screened_C(q,c,a,zones=selected)
   self.assertEqual(records(x.receipt),records(y.receipt))
  self.assertTrue(b.learn(a,Event(c.fingerprint,1000,a.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):h.read_hybrid_C(p,c,a)
  with self.assertRaises(ValueError):m.read_screened_C(q,c,a)

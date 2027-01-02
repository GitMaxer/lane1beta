import unittest
from unittest.mock import patch
import numpy as np
from .fixtures import make_bank,activation,records
from .residual_screen import ResidualScreenSession,pack_residual,selected_residual
from .reading import LocalPhaseChart
from ziwago.memory.native_knowledge_core import Event,HarmonicCode

class LazyResidualThresholdTests(unittest.TestCase):
 def test_contiguous_and_gather_exact_rows(self):
  p=np.arange(128,dtype=np.float32).reshape(8,16);b=pack_residual(0,p,(0,3,7,9,13))
  for rows in ([1,2,3],[0,2,4,7]):
   x,c=selected_residual(b,np.array(rows));np.testing.assert_array_equal(x.matrix,b.matrix[rows]);np.testing.assert_array_equal(x.norm32,b.norm32[rows]);np.testing.assert_array_equal(x.residual64,b.residual64[rows]);self.assertIs(x.coords,b.coords)
   self.assertEqual(c,0 if rows==[1,2,3] else x.array_bytes)
 def test_exact_threshold_masks_subsets_and_unknown_pair_skip(self):
  b,rng=make_bank(n=96,zones=8);c0=b.pages[0].code;full=activation(b,c0);s=ResidualScreenSession(b,max_prepared_bytes=2000000);p=tuple(s.prepare_role(i,c0,full,packing='slab',storage='fp32') for i in range(3));chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
  for mask in ((0,1,2),(2,0)):
   ps=tuple(p[i]for i in mask);res=s.prepare_residual(c0,full,active=mask,coordinates=32,selection_policy='energy')
   for j in range(12):
    c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v))for v in b.pages[j].code.fields])if j%2 else HarmonicCode.from_fields(b.layout,[rng.normal(size=d)for d in b.layout.roles]);a=activation(b,c)
    for sel in (a.zones,tuple(sorted(a.zones)[::2]),()):
     kw=dict(chart=chart,delta=[.1,.2])if j%3==0 else {}
     for t,k in ((-1,None),(.2,2),(.75,2),(.9,1),(1.,None)):
      d=s.read(c,a,active=mask,zones=sel,threshold=t,limit=k,**kw);x=s.read_residual_C(ps,res,c,a,zones=sel,threshold=t,limit=k,reuse_query_context=True,**kw);y=s.read_residual_C(ps,res,c,a,zones=sel,threshold=t,limit=k,reuse_query_context=True,lazy_pair_threshold=True,**kw)
      self.assertEqual(records(x.receipt),records(y.receipt));self.assertEqual(records(d),records(y.receipt));s.qualify_result(y.receipt,activation=a)
      self.assertLessEqual(y.stats.interaction_rows_screened,x.stats.interaction_rows_screened)
      if t==-1:self.assertEqual(y.stats.canonical_threshold_rejected,0)
      if not y.stats.interaction_rows_screened:self.assertEqual(y.receipt.counts.query_interactions,0)
   q=HarmonicCode.from_fields(b.layout,[rng.normal(size=d)for d in b.layout.roles]);a=activation(b,q);z=s.read_residual_C(ps,res,q,a,threshold=1.,lazy_pair_threshold=True)
   self.assertFalse(z.receipt.hits);self.assertEqual(z.stats.canonical_threshold_rejected,len(b.pages));self.assertEqual(z.stats.interaction_rows_screened,0);self.assertEqual(z.receipt.counts.query_interactions,0);self.assertEqual(z.stats.prepared_pair_gather_bytes,0)
  a=activation(b,c0);self.assertTrue(b.learn(a,Event(c0.fingerprint,1000,a.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.read_residual_C(ps,res,c0,a,lazy_pair_threshold=True)

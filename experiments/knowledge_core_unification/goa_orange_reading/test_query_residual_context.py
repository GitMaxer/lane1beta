import unittest
from dataclasses import replace
import numpy as np
from .fixtures import make_bank,activation,records
from .residual_screen import ResidualScreenSession,pack_residual,sliced_residual,_pair_upper
from .reading import LocalPhaseChart
from ziwago.memory.native_knowledge_core import Event,HarmonicCode

class QueryContextTests(unittest.TestCase):
 def test_context_equivalence_and_lazy_zero(self):
  rng=np.random.default_rng(42);p=rng.normal(size=(8,64)).astype(np.float32);p[:2]=0;q=rng.normal(size=64).astype(np.float32);b=pack_residual(0,p,(0,3,7,9,13,16,24,32))
  u,rad,lb,mm,c,built,gathered=_pair_upper(sliced_residual(b,0,2),q);self.assertEqual((mm,built,gathered),(0,1,0));self.assertIsNone(c.selected);self.assertEqual(lb,8)
  a=_pair_upper(sliced_residual(b,2,4),q,c);self.assertEqual(a[-2:],(0,1));self.assertIsNotNone(a[-3].selected)
  x=_pair_upper(sliced_residual(b,4,8),q,a[-3]);y=_pair_upper(sliced_residual(b,4,8),q);np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[-2:],(0,0));self.assertEqual(y[2]-x[2],b.index_bytes)
  with self.assertRaises(ValueError):_pair_upper(sliced_residual(b,0,2),q.copy(),c)
  with self.assertRaises(ValueError):_pair_upper(replace(sliced_residual(b,2,4),coords=b.coords.copy()),q,c)
 def test_fragmented_scope_exact_counts_and_no_cross_call(self):
  b,rng=make_bank(n=96,zones=8);c0=b.pages[0].code;full=activation(b,c0);s=ResidualScreenSession(b,max_prepared_bytes=2000000);p=tuple(s.prepare_role(i,c0,full,packing='slab',storage='fp32') for i in range(3));chart=LocalPhaseChart.gaussian(b.layout,2,seed=8)
  for policy in ('stride','energy'):
   res=s.prepare_residual(c0,full,coordinates=32,selection_policy=policy)
   for j in range(8):
    c=HarmonicCode.from_fields(b.layout,[v+rng.normal(0,.15,size=len(v))for v in b.pages[j].code.fields]);a=activation(b,c)
    for sel,runs in ((a.zones,1),(tuple(sorted(a.zones)[::2]),4),((),0)):
     kw=dict(chart=chart,delta=[.1,.2],phase_roles=('object','context'))if j%2 else {}
     d=s.read(c,a,zones=sel,threshold=.2,limit=2,**kw);x=s.read_residual_C(p,res,c,a,zones=sel,threshold=.2,limit=2,**kw);y=s.read_residual_C(p,res,c,a,zones=sel,threshold=.2,limit=2,reuse_query_context=True,**kw)
     self.assertEqual(records(x.receipt),records(y.receipt));self.assertEqual(records(d),records(y.receipt))
     self.assertEqual(x.receipt.counts.payload_bytes_read,y.receipt.counts.payload_bytes_read);self.assertEqual(x.stats.matrix_calls,y.stats.matrix_calls)
     self.assertEqual(x.stats.query_context_builds,3*runs);self.assertEqual(y.stats.query_context_builds,3*bool(runs));self.assertEqual(y.stats.query_context_reuses,3*max(runs-1,0));self.assertEqual(y.stats.query_projection_builds,3*bool(runs))
     self.assertEqual(x.stats.query_gather_bytes-y.stats.query_gather_bytes,4*192*max(runs-1,0));self.assertEqual(x.stats.local_matrix_bytes_read-y.stats.local_matrix_bytes_read,2*192*max(runs-1,0));s.qualify_result(y.receipt,activation=a)
     z=s.read_residual_C(p,res,c,a,zones=sel,reuse_query_context=True,**kw);self.assertEqual(z.stats.query_context_builds,y.stats.query_context_builds)
  a=activation(b,c0);self.assertTrue(b.learn(a,Event(c0.fingerprint,1000,a.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.read_residual_C(p,res,c0,a,reuse_query_context=True)

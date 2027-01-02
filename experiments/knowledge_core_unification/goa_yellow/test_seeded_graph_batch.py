import unittest
from dataclasses import replace
from unittest.mock import patch
from .seeded_graph_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from . import seeded_graph_batch as mod

class GraphBatchSeed(QualifiedGraphBatch):
 def test_each_seed_mode_actual_equal_budget(self):
  for f in ('directed_path','functional_bipartite','dense_cycle'):
   w,q,eb,g=self.fixture(f);truth,kp=self.truth(g)
   for method in ('direct_cover','disjoint_cover'):
    t=GraphBatchTask(q,OBJECTIVES,50,M,method);fixed=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
    self.assertTrue(fixed.complete)
    for mode in MODES:
     z=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode=mode)
     self.assertTrue(z.batch.complete);self.assertEqual(z.batch.maximum,fixed.maximum);self.assertTrue(z.seed_used);self.assertEqual(z.seed_size,truth)
     self.assertLessEqual(z.batch.interval.L,kp);self.assertGreaterEqual(z.batch.interval.U,kp);self.assertGreaterEqual(z.batch.interval.L,truth)
     self.assertEqual(z.batch.interval.epistemic_kind,'hypothesis')
     for cap in (0,1,16,128,1000,z.batch.work-1,z.batch.work):
      y=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=cap,mode=mode)
      self.assertLessEqual(y.batch.work,cap)
      if y.batch.maximum:self.assertEqual(y.batch.maximum.count,truth)
      if y.batch.interval:self.assertLessEqual(y.batch.interval.L,kp);self.assertGreaterEqual(y.batch.interval.U,kp)
      if y.seed_used:self.assertGreater(y.seed_work,0);self.assertIsNotNone(y.batch.maximum)
      if y.batch.maximum is None:self.assertFalse(y.seed_used)
      self.assertFalse(y.batch.execution_permitted or y.batch.write_permitted or y.batch.hkb_support_qualified)
 def test_tampered_internal_witness_refusal(self):
  w,q,eb,g=self.fixture('directed_path');t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  orig=mod._max_mono_root_topology_audit_current
  for ws in (('foreign-id',),tuple(g.ids[:1])+tuple(g.ids[-1:])):
   def fake(*a,**kw):
    r=orig(*a,**kw);return replace(r,witness=ws,count=len(ws))
   with patch.object(mod,'_max_mono_root_topology_audit_current',side_effect=fake):
    z=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='same_split')
    self.assertIsNone(z.batch.interval);self.assertIsNone(z.batch.maximum);self.assertFalse(z.seed_used)
  with self.assertRaises(TypeError):read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='same_split',witness=())
 def test_unqualified_max_no_seed_scan(self):
  w,q,eb,g=self.fixture();t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  from .qualified_graph_batch import MaximumObjective
  with patch.object(mod,'_max_mono_root_topology_audit_current',return_value=MaximumObjective('unqualified_test',0)):
   with patch.object(mod,'_seed_current',side_effect=AssertionError('no certified seed available')):
    z=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='same_split');self.assertFalse(z.seed_used);self.assertIsNone(z.batch.maximum);self.assertIsNotNone(z.batch.interval)

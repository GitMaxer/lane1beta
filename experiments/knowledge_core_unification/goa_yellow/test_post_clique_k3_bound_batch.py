import unittest
from dataclasses import replace
from unittest.mock import patch
from .post_clique_k3_bound_batch import *
from .qualified_graph_batch import OBJECTIVES
from .seeded_graph_batch import read_seeded_graph_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .benchmark_adaptive_graph_batch import fixture
from . import post_clique_k3_bound_batch as mod

class PostBound(QualifiedGraphBatch):
 def test_actual_monotone_all_caps(self):
  for f in ('directed_path','sparse_multisource','connected_odd_tail_first','functional_bipartite','dense_same_subject'):
   w,v,eb=fixture(self.h,self.Request,self.Budget,type(self).extract,8,f,303101)
   q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   for im in ('direct_cover','disjoint_cover'):
    t=GraphBatchTask(q,OBJECTIVES,50,M,im)
    full=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='upper_first').batch
    for cap in (0,1,128,1000,full.work-1,full.work,CAP):
     a=read_seeded_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=cap,mode='upper_first').batch
     z=read_post_clique_bound_batch(self.b,w,t,extraction_budget=eb,total_budget=cap);b=z.batch
     self.assertLessEqual(b.work,cap);self.assertEqual(a.maximum,b.maximum)
     if a.interval:
      self.assertIsNotNone(b.interval);self.assertEqual(a.interval.lower,b.interval.lower);self.assertLessEqual(b.interval.U,a.interval.U)
      if z.used_bound:self.assertLess(b.interval.U,a.interval.U)
     if a.complete:self.assertTrue(b.complete)
     self.assertFalse(b.execution_permitted or b.hkb_support_qualified)
 def test_tampered_receipt_refuses_narrowing(self):
  w,v,eb=fixture(self.h,self.Request,self.Budget,type(self).extract,24,'directed_path',303101)
  q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
  t=GraphBatchTask(q,OBJECTIVES,50,M,'disjoint_cover');orig=mod._max_mono_root_topology_audit_current
  def fake(*args,**kwargs):
   r=orig(*args,**kwargs);return replace(r,count=1,witness=r.witness[:1],evidence=None,audit=None)
  # Fake smaller count can only be used if post proof sees strict improvement;
  # actual concrete receipt validation must then refuse both.
  with patch.object(mod,'_max_mono_root_topology_audit_current',side_effect=fake):
   z=read_post_clique_bound_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
   self.assertIsNone(z.batch.maximum);self.assertIsNone(z.batch.interval)
  with self.assertRaises(TypeError):read_post_clique_bound_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,maximum=())

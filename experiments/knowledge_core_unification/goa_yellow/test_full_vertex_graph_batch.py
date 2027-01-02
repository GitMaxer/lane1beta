import unittest
from dataclasses import replace
from unittest.mock import patch
from .full_vertex_graph_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .benchmark_adaptive_graph_batch import fixture
from . import full_vertex_graph_batch as mod

class GraphBatchFullVertex(QualifiedGraphBatch):
 def _fixture(self,f='dense_same_subject',n=8):
  w,v,eb=fixture(self.h,self.Request,self.Budget,type(self).extract,n,f,279101)
  q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
  return w,q,eb
 def test_full_witness_exact_trivial_and_caps(self):
  for f in ('dense_same_subject','duplicate_multisource','functional_bipartite'):
   w,q,eb=self._fixture(f)
   for method in ('direct_cover','disjoint_cover'):
    t=GraphBatchTask(q,OBJECTIVES,50,M,method)
    raw=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
    z=read_full_vertex_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='full_exact')
    self.assertTrue(z.batch.complete);self.assertEqual(z.batch.maximum,raw.maximum)
    if f=='functional_bipartite':self.assertFalse(z.used_full)
    else:
     self.assertTrue(z.used_full);self.assertEqual((z.batch.interval.L,z.batch.interval.U),(8,8))
     self.assertTrue(z.batch.interval.independently_optimal);self.assertEqual(z.batch.interval.upper.classes,())
     self.assertEqual(z.batch.interval.epistemic_kind,'hypothesis')
    for cap in (0,1,128,1000,z.batch.work-1,z.batch.work):
     y=read_full_vertex_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=cap,mode='full_exact')
     self.assertLessEqual(y.batch.work,cap)
     if y.used_full:self.assertEqual((y.batch.interval.L,y.batch.interval.U),(8,8))
     self.assertFalse(y.batch.execution_permitted or y.batch.hkb_support_qualified)
 def test_tamper_no_max_or_interval(self):
  w,q,eb=self._fixture();t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover');orig=mod._max_mono_root_topology_audit_current
  def fake(*args,**kwargs):
   r=orig(*args,**kwargs);return replace(r,witness=('wrong',)+r.witness[1:])
  with patch.object(mod,'_max_mono_root_topology_audit_current',side_effect=fake):
   z=read_full_vertex_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='full_exact')
   self.assertIsNone(z.batch.maximum);self.assertIsNone(z.batch.interval);self.assertFalse(z.used_full)
 def test_empty_current_view(self):
  h=self.h;w=h.Map({'a':'T'},(h.Role('r','T','T',False),),())
  # HKB map with zero rows has no named scope; build another source in
  # different typed direct slot to demand complete empty current slot.
  w=h.Map({'a':'T','b':'T'},(h.Role('r','T','T',False),),(h.Fact('other','C','b','r','a','s'),))
  q=self.Request('owner',w.version,'C',('r',),1,subjects=('a',),expected_scope_version=w.scope_versions['C'])
  eb=self.Budget(max_work_units=CAP,max_edges=8,max_rows=8)
  t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  z=read_full_vertex_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='full_exact')
  self.assertTrue(z.batch.complete and z.used_full);self.assertEqual(z.batch.maximum.count,0)
  self.assertEqual((z.batch.interval.L,z.batch.interval.U),(0,0))

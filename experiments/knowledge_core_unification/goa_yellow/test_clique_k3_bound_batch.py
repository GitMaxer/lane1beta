import unittest
from itertools import combinations,product
from dataclasses import replace
from unittest.mock import patch
from .clique_k3_bound_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .benchmark_adaptive_graph_batch import fixture
from .operators import CompatibilityGraph
from . import clique_k3_bound_batch as mod

class K3MaxBound(QualifiedGraphBatch):
 def test_theorem_exhaustive(self):
  for n in range(6):
   ids=tuple(str(i)for i in range(n));pairs=list(combinations(ids,2))
   for states in product(range(3 if n<=4 else 2),repeat=len(pairs)):
    g=CompatibilityGraph.from_edges(ids,[x for x,s in zip(pairs,states)if s==1],[x for x,s in zip(pairs,states)if s==2]);cl,kp=self.truth(g)
    self.assertLessEqual(kp,min(n,3*cl))
 def test_actual_receipt_bound_and_caps(self):
  for f in ('directed_path','functional_bipartite','sparse_multisource','clustered_mixed'):
   w,v,eb=fixture(self.h,self.Request,self.Budget,type(self).extract,8,f,291101)
   q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   p=type(self).classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=8+28);g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden);truth,kp=self.truth(g)
   for method in ('direct_cover','disjoint_cover'):
    t=GraphBatchTask(q,OBJECTIVES,50,M,method);fixed=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
    for mode in MODES:
     z=read_clique_bound_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode=mode)
     self.assertTrue(z.batch.complete);self.assertEqual(z.batch.maximum,fixed.maximum)
     self.assertLessEqual(z.batch.interval.L,kp);self.assertGreaterEqual(z.batch.interval.U,kp)
     if z.used_bound:
      u=z.batch.interval.upper;self.assertIsInstance(u,CliqueK3Upper);self.assertTrue(u.ok);self.assertLessEqual(u.upper,min(8,3*truth))
      self.assertEqual(u.omega,truth);self.assertEqual(u.audit_work,AUDIT)
     for cap in (0,1,128,1000,z.batch.work-1,z.batch.work):
      y=read_clique_bound_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=cap,mode=mode)
      self.assertLessEqual(y.batch.work,cap)
      if y.batch.interval:self.assertLessEqual(y.batch.interval.L,kp);self.assertGreaterEqual(y.batch.interval.U,kp)
      if y.used_bound:self.assertIsNotNone(y.batch.maximum)
 def test_tamper_arithmetic_and_concrete_max(self):
  w,q,eb,g=self.fixture('directed_path');t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  orig=mod._max_mono_root_topology_audit_current
  def fake(*args,**kwargs):
   r=orig(*args,**kwargs);return replace(r,count=1,witness=r.witness[:1])
  for mode in MODES:
   with patch.object(mod,'_max_mono_root_topology_audit_current',side_effect=fake):
    z=read_clique_bound_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode=mode)
    self.assertIsNone(z.batch.maximum);self.assertIsNone(z.batch.interval);self.assertFalse(z.used_bound)
  x=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
  self.assertFalse(mod._audit_arithmetic(g,x.maximum,1,None)[0])
  self.assertTrue(mod._audit_arithmetic(g,x.maximum,min(g.size,3*x.maximum.count),None)[0])
  with self.assertRaises(TypeError):read_clique_bound_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,mode='combined',maximum=x.maximum)

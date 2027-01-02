import unittest
from itertools import combinations
from unittest.mock import patch
from .adaptive_graph_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .operators import CompatibilityGraph
from .monochromatic_triangle import solve_mono_direct
from . import adaptive_graph_batch as mod

class GraphBatchSelection(QualifiedGraphBatch):
 def test_shape_bounds_exhaustive(self):
  for n in range(6):
   ids=tuple(str(i)for i in range(n));pairs=list(combinations(ids,2))
   for mask in range(1<<len(pairs)):
    E=[x for i,x in enumerate(pairs)if mask>>i&1]
    g=CompatibilityGraph.from_edges(ids,E);d=solve_mono_direct(g,CAP)
    lo,hi=mono_success_bounds(n,len(E),max(1,(n+63)//64))
    if d.complete:self.assertLessEqual(lo,d.work);self.assertLessEqual(d.work,hi)
 def test_feature_cap_and_actual_rule(self):
  w,q,eb,g=self.fixture('functional_bipartite')
  task=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  for forced in (M,T):
   static=run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=CAP,forced=forced)
   self.assertTrue(static.batch.complete);self.assertEqual(static.chosen,forced)
   self.assertGreater(static.feature_work,0)
   self.assertEqual(static.batch.maximum.count,2)
  f=static.features;rule=ExplicitRule('positive_permille',f.positive_permille,'ge')
  a=run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=CAP,rule=rule)
  self.assertEqual(a.chosen,T);self.assertEqual(a.batch,static.batch)
  for cap in range(0,2000,7):
   z=run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=cap,rule=rule)
   self.assertLessEqual(z.batch.work,cap)
   if z.features is None:self.assertEqual(z.feature_work,0)
   if z.batch.maximum:self.assertEqual(z.batch.maximum.count,2)
   self.assertFalse(z.batch.execution_permitted or z.batch.hkb_support_qualified)
  with self.assertRaises(ValueError):ExplicitRule('wrong',0,'ge')
  with self.assertRaises(ValueError):ExplicitRule('positive_permille',True,'ge')
  with self.assertRaises(TypeError):run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=CAP,rule=rule,graph=g)
 def test_late_pin_and_graph_once(self):
  w,q,eb,g=self.fixture('dense_cycle');task=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover');rule=ExplicitRule('positive_permille',0,'ge')
  original=mod._prepare
  with patch.object(mod,'_prepare',wraps=original)as p:
   z=run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=CAP,rule=rule);self.assertTrue(z.batch.complete);self.assertEqual(p.call_count,1);self.assertEqual(z.batch.graph_builds,1)
  with patch.object(mod,'_pin_current',return_value=False):
   z=run_feature_arm(self.b,w,task,extraction_budget=eb,total_budget=CAP,rule=rule);self.assertFalse(z.batch.complete);self.assertIsNone(z.batch.maximum);self.assertIsNone(z.batch.interval)

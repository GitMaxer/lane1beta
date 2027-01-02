"""Actual same-hash malformed local components, both current admission stages."""
import unittest
from unittest.mock import patch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .qualified_graph_batch import GraphBatchTask,OBJECTIVES,read_graph_batch
from . import qualified_graph_batch as mod
from .test_recursive_local_types import spoof_fact,spoof_role

class GraphBatchCurrentGuard(QualifiedGraphBatch):
 def test_same_hash_admission_and_replay(self):
  w,q,eb,g=self.fixture('functional_bipartite')
  t=GraphBatchTask(q,OBJECTIVES,50,'monochromatic_root_topology_audit','direct_cover')
  baseline=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP)
  self.assertTrue(baseline.complete)
  row=next(iter(w.facts));other=next(x for x in w.entities if x!=row.obj)
  actual=type(self).extract(w,q,eb,owner=q.owner)
  for n in (spoof_fact(self.h,w,row.key,'source','spoofed-distinct-source'),spoof_fact(self.h,w,row.key,'obj',other),spoof_role(self.h,w,row.role)):
   self.assertEqual(n.version,w.version);self.assertEqual(n.scope_versions,w.scope_versions)
   # Ordinary extraction must refuse. Injecting old canonical view as an
   # independent replay challenge must ALSO refuse before graph construction.
   for mocked in (False,True):
    if mocked:
     with patch.object(mod,'extract_view',return_value=actual):
      z=read_graph_batch(self.b,n,t,extraction_budget=eb,total_budget=CAP)
    else:z=read_graph_batch(self.b,n,t,extraction_budget=eb,total_budget=CAP)
    self.assertFalse(z.complete or z.graph_builds)
    self.assertIsNone(z.maximum);self.assertIsNone(z.interval)
    self.assertLessEqual(z.work,CAP)

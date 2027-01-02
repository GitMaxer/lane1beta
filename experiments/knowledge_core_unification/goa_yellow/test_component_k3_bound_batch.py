import unittest
from itertools import combinations,product
from .component_k3_bound_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .post_clique_k3_bound_batch import read_post_clique_bound_batch
from .test_qualified_graph_batch import QualifiedGraphBatch,CAP
from .component_k3_fixtures import make
from .operators import CompatibilityGraph
from .grouped_fact_masks import _Meter
from . import component_k3_bound_batch as mod

class ComponentK3Bound(QualifiedGraphBatch):
 def test_theorem_exhaustive(self):
  for n in range(6):
   ids=tuple(str(i)for i in range(n));pairs=list(combinations(ids,2))
   for states in product(range(3 if n<=4 else 2),repeat=len(pairs)):
    g=CompatibilityGraph.from_edges(ids,[x for x,s in zip(pairs,states)if s==1],[x for x,s in zip(pairs,states)if s==2]);cl,kp=self.truth(g)
    m=_Meter(CAP,n);parts=mod._propose(g,cl,n+1,m)
    local=max((min(x.bit_count(),3*cl)for x in parts),default=0)
    upper=max(min(4,n),local)if len(parts)>=2 else min(n,3*cl)
    self.assertLessEqual(kp,upper)
 def _actual(self,f,n=24):
  w,v,eb=make(self.h,self.Request,self.Budget,type(self).extract,n,f,317101)
  q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
  p=type(self).classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2)
  g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
  return w,q,eb,g
 def test_actual_split_and_connected(self):
  for f in ('split_dense4','split_functional','split_mixed','directed_path'):
   w,q,eb,g=self._actual(f)
   for im in ('direct_cover','disjoint_cover'):
    t=GraphBatchTask(q,OBJECTIVES,50,M,im)
    a=read_post_clique_bound_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP).batch
    z=read_component_k3_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);b=z.batch
    self.assertTrue(a.complete and b.complete);self.assertEqual(a.maximum,b.maximum);self.assertEqual(a.interval.lower,b.interval.lower);self.assertLessEqual(b.interval.U,a.interval.U)
    if f=='split_dense4':self.assertTrue(z.used_component);self.assertEqual(b.interval.U,6)
    if f=='directed_path':self.assertFalse(z.used_component)
    for cap in (0,1,128,1000,b.work-1,b.work):
     x=read_post_clique_bound_batch(self.b,w,t,extraction_budget=eb,total_budget=cap).batch
     y=read_component_k3_batch(self.b,w,t,extraction_budget=eb,total_budget=cap).batch
     self.assertLessEqual(y.work,cap);self.assertEqual(x.maximum,y.maximum)
     if x.interval:self.assertEqual(x.interval.lower,y.interval.lower);self.assertLessEqual(y.interval.U,x.interval.U)
 def test_tamper_no_cross_cover(self):
  w,q,eb,g=self._actual('split_dense4');t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover')
  z=read_component_k3_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertTrue(z.used_component)
  u=z.batch.interval.upper;parts=u.parts;maxr=z.batch.maximum
  self.assertTrue(mod._audit(g,maxr,parts,u.prior.upper,u.upper,CAP)[0])
  self.assertFalse(mod._audit(g,maxr,parts[:-1],u.prior.upper,u.upper,CAP)[0])
  self.assertFalse(mod._audit(g,maxr,parts+(parts[0],),u.prior.upper,u.upper,CAP)[0])
  b=parts[0]&-parts[0];bad=(parts[0]^b,parts[1]|b)+parts[2:]
  self.assertFalse(mod._audit(g,maxr,bad,u.prior.upper,u.upper,CAP)[0])
  self.assertFalse(mod._audit(g,maxr,parts,u.prior.upper,u.upper-1,CAP)[0])
  with self.assertRaises(TypeError):read_component_k3_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,parts=parts)

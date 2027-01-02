import os,unittest
from dataclasses import replace
from unittest.mock import patch
from itertools import combinations
from . import qualified_graph_batch as mod
from .qualified_graph_batch import GraphBatchTask,OBJECTIVES,read_graph_batch,read_separate_control,read_topology_first_control,maximum_on_verified_graph
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .graph_batch_fixtures import make_fixture as make
from .operators import CompatibilityGraph

CAP=10**8
class QualifiedGraphBatch(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.h,cls.classify,cls.Request,cls.Budget,cls.extract,cls.verify=load_actual();cls.b=bind_hkb_read(cls.h.read)
 def fixture(self,f='directed_path'):
  w,v,eb=make(self.h,self.Request,self.Budget,type(self).extract,8,f,193101)
  q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
  p=type(self).classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=8+28);g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
  return w,q,eb,g
 def truth(self,g):
  cl=kp=0
  for mask in range(1<<g.size):
   vs=[v for v in range(g.size)if mask>>v&1];n=len(vs)
   if any(g.forbidden[v]&mask for v in vs):continue
   if all((g.rows[v]&mask).bit_count()>=n-1 for v in vs):cl=max(cl,n)
   if all((g.rows[v]&mask).bit_count()>=max(0,n-3)for v in vs):kp=max(kp,n)
  return cl,kp
 def test_actual_two_objectives_and_exact_caps(self):
  for f in ('directed_path','functional_bipartite','dense_cycle'):
   w,q,eb,g=self.fixture(f);truth,kp=self.truth(g)
   for mm in ('monochromatic','monochromatic_topology','monochromatic_root_topology_audit','root_certificate','cardinality_direct'):
    for im in ('direct_cover','disjoint_cover'):
     t=GraphBatchTask(q,OBJECTIVES,50,mm,im,mm=='monochromatic')
     r=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertEqual(r.graph_builds,1);self.assertLessEqual(r.work,CAP)
     if r.maximum is not None:self.assertEqual(r.maximum.count,truth);self.assertTrue(r.maximum.independently_optimal)
     self.assertIsNotNone(r.interval);self.assertLessEqual(r.interval.L,kp);self.assertGreaterEqual(r.interval.U,kp)
     self.assertEqual(r.interval.epistemic_kind,'hypothesis');self.assertFalse(r.execution_permitted or r.write_permitted or r.hkb_support_qualified)
     s=read_separate_control(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertTrue(s.complete);self.assertEqual(s.maximum.count,truth)
     z=read_topology_first_control(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertTrue(z.complete);self.assertEqual(z.maximum.count,truth);self.assertEqual(z.graph_builds,1)
     for cap in (0,1,16,128,r.work-1,r.work,1000):
      z=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=cap);self.assertLessEqual(z.work,cap)
      if z.maximum is not None:self.assertEqual(z.maximum.count,truth)
      if z.interval is not None:self.assertLessEqual(z.interval.L,kp);self.assertGreaterEqual(z.interval.U,kp)
      self.assertEqual(z.complete,z.maximum is not None and z.interval is not None)
      self.assertFalse(z.execution_permitted or z.hkb_support_qualified)
 def test_no_external_graph_or_forged_current_authority(self):
  w,q,eb,g=self.fixture();t=GraphBatchTask(q,OBJECTIVES,50,'monochromatic','direct_cover',True)
  with self.assertRaises(ValueError):GraphBatchTask(q,('maximum_compatibility',),50,'monochromatic','direct_cover',True)
  with self.assertRaises(TypeError):read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP,graph=g)
  for b in (None,replace(self.b)):
   z=read_graph_batch(b,w,t,extraction_budget=eb,total_budget=CAP);self.assertFalse(z.complete or z.graph_builds);self.assertIsNone(z.maximum)
  other=replace(q,subjects=q.subjects[:-1]);fv=type(self).extract(w,other,eb,owner='owner');self.assertTrue(fv.complete)
  with patch.object(mod,'extract_view',return_value=fv):
   z=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertEqual(z.reason,'foreign_requested_view');self.assertFalse(z.graph_builds)
  wrong=replace(t,request=replace(q,expected_scope_version='wrong'));z=read_graph_batch(self.b,w,wrong,extraction_budget=eb,total_budget=CAP);self.assertFalse(z.complete or z.graph_builds)
  newer=w.revise(retract=(next(iter(w.records)),));z=read_graph_batch(self.b,newer,t,extraction_budget=eb,total_budget=CAP);self.assertFalse(z.graph_builds or z.complete)
  # A hostile late current pin is not authority: no final qualified outputs.
  original=mod._pin_current;calls=[]
  def pin(*args):calls.append(1);return original(*args) if len(calls)==1 else False
  with patch.object(mod,'_pin_current',pin):
   z=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertEqual(z.reason,'final_current_pin_mismatch');self.assertIsNone(z.maximum);self.assertIsNone(z.interval)
 def test_strict_actual_fact_and_role_guard(self):
  class F(self.h.Fact):pass
  class R(self.h.Role):pass
  for role,fact in ((self.h.Role('r','T','T',False),F('f','C','a','r','b','s')),(R('r','T','T',False),self.h.Fact('f','C','a','r','b','s'))):
   w=self.h.Map({'a':'T','b':'T'},(role,),(fact,));q=self.Request('owner',w.version,'C',('r',),1,subjects=('a',),expected_scope_version=w.scope_versions['C']);t=GraphBatchTask(q,OBJECTIVES,50,'monochromatic','direct_cover',True);eb=self.Budget(max_work_units=CAP,max_edges=8,max_rows=8)
   z=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertFalse(z.complete or z.graph_builds);self.assertIsNone(z.maximum);self.assertIsNone(z.interval)
 def test_detached_max_helper_charged_fallback(self):
  w,q,eb,g=self.fixture('dense_cycle');truth,_=self.truth(g)
  r=maximum_on_verified_graph(g,CAP,method='monochromatic',fallback=True);self.assertTrue(r.independently_optimal);self.assertEqual(r.count,truth)
  self.assertFalse(maximum_on_verified_graph(g,CAP,method='monochromatic').independently_optimal)
  for cap in (0,1,r.work-1,r.work):
   x=maximum_on_verified_graph(g,cap,method='monochromatic',fallback=True);self.assertLessEqual(x.work,cap)
   if x.independently_optimal:self.assertEqual(x.count,truth)
 def test_conditional_topology_audit_closes_old_root_gap(self):
  w,v,eb=make(self.h,self.Request,self.Budget,type(self).extract,64,'clustered_mixed',193101)
  q=self.Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
  old=GraphBatchTask(q,OBJECTIVES,50,'monochromatic','direct_cover',True);new=GraphBatchTask(q,OBJECTIVES,50,'monochromatic_root_topology_audit','direct_cover')
  a=read_graph_batch(self.b,w,old,extraction_budget=eb,total_budget=CAP);self.assertIsNone(a.maximum);self.assertEqual(a.maximum_status,'algorithm_only');self.assertIsNotNone(a.interval)
  b=read_graph_batch(self.b,w,new,extraction_budget=eb,total_budget=CAP);self.assertTrue(b.complete);self.assertEqual(b.maximum.audit[1].exact_upper,b.maximum.count)
  self.assertEqual(b.maximum.evidence[1].search.witness,b.maximum.witness);self.assertEqual((a.interval.L,a.interval.U),(b.interval.L,b.interval.U));self.assertEqual(b.graph_builds,1)
  original=mod._audit
  def inconsistent(*args,**kwargs):
   x=original(*args,**kwargs);return replace(x,exact_upper=x.exact_upper+1)
  with patch.object(mod,'_audit',inconsistent):
   z=read_graph_batch(self.b,w,new,extraction_budget=eb,total_budget=CAP);self.assertIsNone(z.maximum);self.assertEqual(z.maximum_status,'inconsistent_exact_topology_upper');self.assertLessEqual(z.work,CAP)
  w,q,eb,g=self.fixture('functional_bipartite');t=GraphBatchTask(q,OBJECTIVES,50,'monochromatic_root_topology_audit','direct_cover')
  with patch.object(mod,'_audit',side_effect=AssertionError('not needed for direct exact proof')):
   z=read_graph_batch(self.b,w,t,extraction_budget=eb,total_budget=CAP);self.assertTrue(z.complete)
if __name__=='__main__':unittest.main()

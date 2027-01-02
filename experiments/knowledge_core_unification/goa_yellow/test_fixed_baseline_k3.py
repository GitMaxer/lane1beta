"""Explicit fixed V3 baseline keeps the entire original grant and proof."""
import unittest
from dataclasses import replace
from unittest.mock import patch
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .component_k3_fixtures import make
from .qualified_graph_batch import GraphBatchTask, OBJECTIVES, read_graph_batch
from .seeded_graph_batch import M
from .post_clique_k3_bound_batch import read_post_clique_bound_batch
from .component_k3_bound_batch import read_component_k3_batch
from . import post_clique_k3_bound_batch as post

CAP=100_000_000

class FixedCurrentMonotone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,_,q,b,extract,_=load_actual()
        cls.h=h; cls.Q=q; cls.B=b; cls.extract=staticmethod(extract); cls.binding=bind_hkb_read(h.read)

    def task(self,f,n=24):
        w,v,eb=make(self.h,self.Q,self.B,self.extract,n,f,331103)
        q=self.Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
        return w,q,eb

    def test_exact_fixed_baseline_and_residual(self):
        seen=0
        for f in ('split_dense4','split_functional','split_mixed','directed_path','sparse_multisource'):
            w,q,eb=self.task(f)
            for method in ('direct_cover','disjoint_cover'):
                task=GraphBatchTask(q,OBJECTIVES,50,M,method)
                original=read_graph_batch(self.binding,w,task,extraction_budget=eb,total_budget=CAP)
                target=read_component_k3_batch(self.binding,w,task,extraction_budget=eb,total_budget=CAP,baseline='fixed')
                seen+=target.used_component
                for cap in (0,1,128,1000,original.work-1,original.work,target.batch.work-1,target.batch.work,CAP):
                    kw=dict(extraction_budget=eb,total_budget=cap)
                    x=read_graph_batch(self.binding,w,task,**kw)
                    y=read_post_clique_bound_batch(self.binding,w,task,baseline='fixed',**kw).batch
                    z=read_component_k3_batch(self.binding,w,task,baseline='fixed',**kw).batch
                    self.assertEqual(x.maximum,y.maximum);self.assertEqual(y.maximum,z.maximum)
                    for old,new in ((x,y),(y,z)):
                        self.assertLessEqual(new.work,cap)
                        self.assertFalse(new.execution_permitted or new.write_permitted or new.hkb_support_qualified)
                        if old.interval:
                            self.assertIsNotNone(new.interval);self.assertEqual(new.interval.lower,old.interval.lower);self.assertLessEqual(new.interval.U,old.interval.U)
                        if old.complete:self.assertTrue(new.complete)
        self.assertGreater(seen,0)

    def test_explicit_baseline_strict_and_default(self):
        w,q,eb=self.task('split_dense4');task=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover');kw=dict(extraction_budget=eb,total_budget=CAP)
        for f in (read_post_clique_bound_batch,read_component_k3_batch):
            self.assertEqual(f(self.binding,w,task,**kw),f(self.binding,w,task,baseline='seeded',**kw))
            for bad in (None,True,0,'auto','Fixed'):
                with self.assertRaises(ValueError):f(self.binding,w,task,baseline=bad,**kw)
        stale=replace(q,generation='stale');task=replace(task,request=stale)
        for f in (read_post_clique_bound_batch,read_component_k3_batch):
            r=f(self.binding,w,task,baseline='fixed',**kw).batch
            self.assertIsNone(r.maximum);self.assertIsNone(r.interval)

    def test_bad_max_cannot_authorize_fixed_upper(self):
        w,q,eb=self.task('directed_path');task=GraphBatchTask(q,OBJECTIVES,50,M,'disjoint_cover');orig=post._max_mono_root_topology_audit_current
        def fake(*args,**kwargs):
            r=orig(*args,**kwargs);return replace(r,count=1,witness=r.witness[:1],evidence=None,audit=None)
        with patch.object(post,'_max_mono_root_topology_audit_current',side_effect=fake):
            r=read_post_clique_bound_batch(self.binding,w,task,baseline='fixed',extraction_budget=eb,total_budget=CAP).batch
            self.assertIsNone(r.maximum);self.assertIsNone(r.interval)

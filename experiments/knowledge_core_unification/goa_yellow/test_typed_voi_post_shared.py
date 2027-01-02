import os,itertools,unittest
from unittest.mock import patch
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow import typed_voi_post_shared as mod
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shared import *
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_bound import read_typed_post_bounded,POST_WORK_RESERVE
from .test_typed_voi_post_bound import TestTypedPost as _Fixture,OWNER,S
class TestSharedTypedPost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _Fixture.setUpClass();cls.h=_Fixture.h;cls.b=_Fixture.b;cls.fixture=_Fixture()
    def read(self,w,ls,qs,cap=SHARED_POST_RESERVE):
        return read_typed_post_shared(self.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=cap)
    def test_exact_primary_and_shared_meter(self):
        shapes=list(itertools.product((None,'day','night'),(False,True),(False,True),(False,True)))
        for j,s in enumerate(shapes):
            w,ls,qs=self.fixture.make((s,shapes[(j+7)%len(shapes)],shapes[(j+13)%len(shapes)]))
            a=read_typed_post_bounded(self.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=POST_WORK_RESERVE);z=self.read(w,ls,qs)
            self.assertTrue(z.qualified,z.reason);self.assertEqual(z.cost.shared_declaration,342);self.assertEqual(z.cost.subject_checks,12)
            self.assertEqual(z.cost.shape_guard,a.cost.shape_guard)
            self.assertEqual(a.work-z.work,3*(80+342)-342-12) # no hidden duplicated catalog issue
            for x,y in zip(a.results,z.results):
                self.assertEqual((x.primary,x.values,x.status),(y.primary,y.values,y.status))
                self.assertEqual(y.admission_work,0);self.assertEqual(x.primary_work,y.primary_work)
        w,ls,qs=self.fixture.make((('day',True,True,False),)*3)
        z=self.read(w,ls,qs)
        self.assertEqual(z.work, z.cost.work)
        for cap in (0,1,642,SHARED_POST_RESERVE-1):
            x=self.read(w,ls,qs,cap);self.assertFalse(x.qualified);self.assertFalse(x.results);self.assertEqual(x.work,0)
    def test_fail_closed_tampered_per_query_and_shared_selection(self):
        w,ls,qs=self.fixture.make((('day',True,True,False),)*3)
        f=mod._flat
        def wrong(*a,**k):
            status,reason,vals,c,work=f(*a,**k);return status,reason,(),c,work
        with patch.object(mod,'_flat',wrong):
            x=self.read(w,ls,qs);self.assertFalse(x.qualified);self.assertFalse(x.results)
        v=mod.verify_selection_scan
        with patch.object(mod,'verify_selection_scan',lambda *a,**k:replace(v(*a,**k),ok=False)):
            x=self.read(w,ls,qs);self.assertFalse(x.qualified);self.assertFalse(x.results)
        with patch.object(mod,'_flat',lambda *a,**k:(_ for _ in ()).throw(ValueError('injected'))):
            x=self.read(w,ls,qs);self.assertFalse(x.qualified);self.assertEqual(x.cost.logical,FLAT_GRANT)
        for y in (w.revise(add=(self.h.Fact('head',S,'q0','h','y','x'),)),w.revise(add=(self.h.Fact('dup-b',S,'x0','b','y0','x'),)),w.revise(add=(self.h.Fact('stale-fit','fit1','x','b','y','new'),))):
            x=self.read(y,ls,qs);self.assertFalse(x.qualified);self.assertFalse(x.results);self.assertLessEqual(x.work,GUARD_GRANT)
if __name__=='__main__':unittest.main()

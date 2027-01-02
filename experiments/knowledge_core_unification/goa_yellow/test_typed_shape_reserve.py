import os,itertools,unittest
from dataclasses import replace
from experiments.knowledge_core_unification.goa_yellow.typed_advisory_shape import *
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shape import read_typed_post_shape
from experiments.knowledge_core_unification.goa_yellow.typed_voi_shape_budget import *
from experiments.knowledge_core_unification.goa_yellow.typed_advisory_budgeted import advise_shared_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_shared import read_typed_post_shared,SHARED_POST_RESERVE
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
from experiments.knowledge_core_unification.goa_yellow.test_typed_voi_advisory import Typed as _AdviserFixture
from .test_typed_voi_post_bound import TestTypedPost as _PostFixture,OWNER,S
class TestShapeReserve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _AdviserFixture.setUpClass();_PostFixture.setUpClass()
        cls.a=_AdviserFixture();cls.p=_PostFixture()
    def test_exact_actual_post_shapes_and_dynamic_reserve(self):
        opts=list(itertools.product((None,'day','night'),(False,True),(False,True),(False,True)))
        for j,s in enumerate(opts):
            cases=(s,opts[(j+7)%len(opts)],opts[(j+13)%len(opts)])
            w,ls,qs=self.p.make(cases)
            shapes=tuple(0 if g is None else 1 if not f else 2 if not t else 3 for g,f,t,_ in cases)
            reserve=FIXED_ACTION_BASE-EXTERNAL_QUOTE+sum(PER_SHAPE[x] for x in shapes)
            z=read_typed_post_shape(self.p.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=reserve)
            self.assertTrue(z.qualified,z.reason);self.assertEqual(z.actual_shapes,shapes);self.assertLessEqual(z.actual_required_grant,reserve)
            old=read_typed_post_shared(self.p.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=SHARED_POST_RESERVE)
            self.assertTrue(old.qualified);self.assertEqual(z.work,old.work)
            self.assertEqual(tuple(x.primary for x in z.results),tuple(x.primary for x in old.results))
            for x,shape in zip(z.results,shapes):self.assertEqual(x.budget,SHAPE_FLAT_GRANT[shape]);self.assertEqual(x.primary_work,SHAPE_FLAT_WORK[shape])
            bad=read_typed_post_shape(self.p.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=z.actual_required_grant-1)
            self.assertFalse(bad.qualified);self.assertFalse(bad.results);self.assertLessEqual(bad.work,z.actual_required_grant-1)
        w,ls,qs=self.p.make((('day',True,True,False),)*3)
        for cap in (0,1,MIN_POST_RESERVE-1):
            z=read_typed_post_shape(self.p.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=cap)
            self.assertFalse(z.qualified);self.assertFalse(z.results);self.assertEqual(z.work,0)
    def test_current_shape_plan_gate_dominates_fixed_static_feasibility(self):
        for zero in (False,True):
            w,p,ls,pin,qs,req,keys=self.a.make(zero);a=self.a.issue(w,p,req,keys)
            kw=dict(pin=pin,laws=ls,queries=qs,menu_authority=a.authority,policy_bytes=self.a.policy)
            fixed=advise_shared_fixture_voi(self.a.b,w,**kw,budget=8192,mode='filtered_static',post_grant=FIXED_ACTION_RESERVE)
            full=advise_shape_fixture_voi(self.a.b,w,**kw,budget=8192,mode='filtered_static')
            self.assertTrue(full.advice.actual_current_demand_checked);self.assertEqual(full.advice.features,fixed.advice.features)
            self.assertEqual(full.advice.suggested_index,fixed.advice.suggested_index)
            self.assertEqual(full.work-fixed.work,full.shape_plan.planning_work)
            self.assertLessEqual(full.shape_plan.max_action_grant+full.shape_plan.planning_work,FIXED_ACTION_RESERVE)
            start=full.work+full.post_grant-2;stop=fixed.work+FIXED_ACTION_RESERVE+17
            for cap in range(start,stop):
                st=advise_shape_fixture_voi(self.a.b,w,**kw,budget=cap,mode='filtered_static')
                z=advise_shape_fixture_voi(self.a.b,w,**kw,budget=cap,mode='budget_admissible')
                old=advise_shared_fixture_voi(self.a.b,w,**kw,budget=cap,mode='filtered_static',post_grant=FIXED_ACTION_RESERVE)
                self.assertEqual(st.advice.features,z.advice.features)
                if old.post_admissible:self.assertTrue(st.post_admissible)
                if st.post_admissible:self.assertTrue(z.post_admissible)
                if z.post_admissible:
                    offer=z.advice.offer;row,=p.lookup(pin.context,offer.subject,offer.predicate);nw=w.revise(add=(row,))
                    post=read_typed_post_shape(self.a.b,nw,owner=pin.owner,context=pin.context,laws=ls,queries=qs,budget=z.post_grant-EXTERNAL_QUOTE)
                    self.assertTrue(post.qualified,post.reason)
                    chosen=next(x for x in z.shape_plan.actions if x.candidate_index==z.advice.suggested_index)
                    self.assertTrue(all(x<=y for x,y in zip(post.actual_shapes,chosen.shape_upper)))
    def test_hidden_future_multiplicity_and_invalid_shape_refuse(self):
        h=self.p.h
        cases=(('day',False,False,False),('day',True,True,False),('night',True,True,False))
        xrow=h.Fact('x.b',S,'x','b','y','old');w,ls,qs=self.p.make(cases,extra=(xrow,))
        bad=w.revise(add=tuple(h.Fact(f'dup{i}',S,'x','b','y','old') for i in range(800)))
        arow=h.Fact('q0.a',S,'q0','a','x','external');req=(RequestedSlot('q0','a','node'),);out=[]
        for current in (w,bad):
            provider=current.revise(add=(arow,));pin,pc=caller_catalog_pin(self.p.b,current,ls,owner=OWNER,context=S)
            issue=issue_fixture_action_menu(self.p.b,current,provider,owner=OWNER,generation=current.version,context=S,scope_version=current.scope_versions[S],requested=req,withheld_keys=frozenset((arow.key,)),budget=4096)
            a=advise_shape_fixture_voi(self.p.b,current,pin=pin,laws=ls,queries=qs,menu_authority=issue.authority,policy_bytes=self.p.policy,budget=4096,mode='budget_admissible')
            self.assertTrue(a.post_admissible);self.assertEqual(a.advice.suggested_index,0)
            z=read_typed_post_shape(self.p.b,provider,owner=OWNER,context=S,laws=ls,queries=qs,budget=a.post_grant-17)
            out.append((a.shape_plan,a.advice.features,z))
        self.assertEqual(out[0][:2],out[1][:2])
        self.assertTrue(out[0][2].qualified);self.assertFalse(out[1][2].qualified);self.assertFalse(out[1][2].results)
        self.assertIn('multiplicity',out[1][2].reason);self.assertLessEqual(out[1][2].work,256)
if __name__=='__main__':unittest.main()

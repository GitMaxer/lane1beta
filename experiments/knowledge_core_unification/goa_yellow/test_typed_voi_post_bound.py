import os,unittest,itertools
from dataclasses import replace
from pathlib import Path
from experiments.knowledge_core_unification.goa_yellow.typed_voi_post_bound import *
from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
from experiments.knowledge_core_unification.goa_yellow.typed_voi_advisory import advise_current_fixture_voi
from experiments.knowledge_core_unification.goa_yellow.frozen_voi_shadow_guard import load_frozen_guarded
S='held';OWNER='typed-post-test'
class TestTypedPost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
        cls.policy=load_frozen_guarded(Path(os.environ.get('GOA_VOI_POLICY_PATH',str(Path(__file__).with_name('U16_FROZEN_SWITCH_POLICY.json')))))
    def make(self,shapes,*,extra=()):
        h=self.h;ent={'day':'flag','night':'flag','other':'flag'}
        qs=tuple('q'+str(j) for j in range(3));ent.update({x:'node' for x in (*qs,'x','y','z','x0','x1','x2','y0','y1','y2')})
        roles=tuple(h.Role(r,'node','node',True) for r in ('a','b','h'))+(h.Role('mode','node','flag',True),)
        rows=[];srcs=[]
        for scope in ('fit1','fit2'):
            for j in range(5):
                src=f'{scope}/src{j}';srcs.append(src);rows.append(h.Fact(f'{scope}/f{j}',scope,'x','a','y',src))
        for j,(g,first,second,alias) in enumerate(shapes):
            s=qs[j];m=s if alias else 'x'+str(j);z=s if alias else 'y'+str(j)
            if g is not None:
                rows.append(h.Fact(f'g{j}',S,s,'mode',g,'guard'))
                a,b=('a','b') if g=='day' else ('b','a')
                if first:rows.append(h.Fact(f'a{j}',S,s,a,m,'body'))
                if second:rows.append(h.Fact(f'b{j}',S,m,b,z,'body'))
        rows.extend(extra)
        # Keep a scope sentinel outside any demanded query to ensure current scope exists.
        rows.append(h.Fact('scope-sentinel',S,'z','a','x','sentinel'))
        w=h.Map(ent,roles,tuple(rows));fit=tuple((s,w.scope_versions[s]) for s in ('fit1','fit2'))
        ls=(h.Law('daylaw',('a','b'),'h',('mode','day'),tuple(sorted(srcs)),fit),h.Law('nightlaw',('b','a'),'h',('mode','night'),tuple(sorted(srcs)),fit))
        return w,ls,tuple(Query(s,'h') for s in qs)
    def read(self,w,ls,qs,cap=POST_WORK_RESERVE):
        return read_typed_post_bounded(self.b,w,owner=OWNER,context=S,laws=ls,queries=qs,budget=cap)
    def test_exact_shape_grant_and_independent_original_parity(self):
        shapes=list(itertools.product((None,'day','night'),(False,True),(False,True),(False,True)))
        for j,shape in enumerate(shapes):
            w,ls,qs=self.make((shape,shapes[(j+7)%len(shapes)],shapes[(j+13)%len(shapes)]))
            z=self.read(w,ls,qs);self.assertTrue(z.qualified,z.reason);self.assertLessEqual(z.work,POST_WORK_RESERVE)
            self.assertLessEqual(z.cost.shape_guard,252)
            for q,v in zip(qs,z.results):
                p,pc=caller_catalog_pin(self.b,w,ls,owner=OWNER,context=S)
                original=orchestrate_reused(self.b,w,LogicalTask(p,ls,q),budget=2048-pc)
                self.assertEqual(v.primary,original.primary);self.assertEqual(v.values,original.values);self.assertEqual(v.status,original.status)
                self.assertEqual(pc,80);self.assertLessEqual(v.work+pc,639)
        w,ls,qs=self.make((('day',True,True,False),)*3)
        p,pc=caller_catalog_pin(self.b,w,ls,owner=OWNER,context=S)
        self.assertFalse(orchestrate_reused(self.b,w,LogicalTask(p,ls,qs[0]),budget=641-pc).primary_qualified)
        self.assertTrue(orchestrate_reused(self.b,w,LogicalTask(p,ls,qs[0]),budget=642-pc).primary_qualified)
        self.assertEqual(self.read(w,ls,qs).results[0].primary_work,217)
        for cap in (0,1,642,POST_WORK_RESERVE-1):
            z=self.read(w,ls,qs,cap);self.assertFalse(z.qualified);self.assertFalse(z.results);self.assertLessEqual(z.work,cap)
    def test_unknown_future_suffix_counterexample_same_visible_advisory(self):
        h=self.h
        # q0 missing first a, provider can reveal a→x. x is unseen in current
        # query demand, with one or arbitrarily many b rows in two worlds.
        # Same observable feature/choice; different future narrow eligibility.
        shape=(('day',False,False,False),('day',True,True,False),('night',True,True,False))
        xrow=h.Fact('x.b',S,'x','b','y','old')
        w,ls,qs=self.make(shape,extra=(xrow,))
        bad=w.revise(add=tuple(h.Fact(f'dup{i}',S,'x','b','y','old') for i in range(800)))
        arow=h.Fact('q0.a',S,'q0','a','x','external')
        req=(RequestedSlot('q0','a','node'),);out=[]
        for current in (w,bad):
            provider=current.revise(add=(arow,));p,pc=caller_catalog_pin(self.b,current,ls,owner=OWNER,context=S)
            issue=issue_fixture_action_menu(self.b,current,provider,owner=OWNER,generation=current.version,context=S,scope_version=current.scope_versions[S],requested=req,withheld_keys=frozenset((arow.key,)),budget=4096)
            self.assertEqual(issue.status,'advertised')
            v=advise_current_fixture_voi(self.b,current,pin=p,laws=ls,queries=qs,menu_authority=issue.authority,policy_bytes=self.policy,budget=8192,mode='filtered_frozen')
            self.assertTrue(v.actual_current_demand_checked);self.assertEqual(v.suggested_index,0)
            out.append((v.features,v.suggested_index,self.read(provider,ls,qs)))
        self.assertEqual(out[0][:2],out[1][:2])
        self.assertTrue(out[0][2].qualified);self.assertFalse(out[1][2].qualified);self.assertFalse(out[1][2].results)
        self.assertIn('multiplicity',out[1][2].reason);self.assertLessEqual(out[1][2].work,GUARD_GRANT)
    def test_observed_head_unsupported_guard_and_fit_refused(self):
        h=self.h;w,ls,qs=self.make((('day',True,True,False),)*3)
        variants=(w.revise(add=(h.Fact('head',S,'q0','h','y','x'),)),w.revise(retract=('g0',),add=(h.Fact('badmode',S,'q0','mode','other','x'),)),w.revise(add=(h.Fact('stale-fit','fit1','x','b','y','new'),)))
        for v in variants:
            z=self.read(v,ls,qs);self.assertFalse(z.qualified);self.assertFalse(z.results);self.assertLessEqual(z.work,GUARD_GRANT)
if __name__=='__main__':unittest.main()

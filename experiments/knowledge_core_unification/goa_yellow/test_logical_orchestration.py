import os,unittest
from dataclasses import replace
try:
    from .logical_orchestration import *
    from .benchmark_proofs_hkb import load_core
    from .law_catalog import caller_catalog_pin
    from .hkb_direct import bind_hkb_read
    from .benchmark_recursive_reasoning import fixture as recursive_fixture
except ImportError:
    from logical_orchestration import *
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import fixture as recursive_fixture
S='scope'
@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class LogicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read)
    def make(self,kind):
        h=self.h;entities={x:'T' for x in ('a','b','c','d','e')}|{'yes':'Flag','no':'Flag'}
        roles=(h.Role('x','T','T',kind=='conflict'),h.Role('y','T','T',False),h.Role('mid','T','T',False),h.Role('head','T','T',kind=='derived_conflict'),h.Role('g','T','Flag',True))
        rows=[('a','x','b','s1'),('b','y','c','s2')];laws=()
        if kind in ('direct','flat_union','derived_conflict'):rows.append(('a','head','d','s3'))
        if kind in ('flat_union','flat','derived_conflict','unknown','conflict','stale','guard_missing'):laws=(h.Law('L',('x','y'),'head',guard=('g','yes') if kind=='guard_missing' else None,fit_versions=((S,'stale'),) if kind=='stale' else ()),)
        if kind in ('nested','nested_unknown','nested_conflict'):laws=(h.Law('L1',('x',),'mid'),h.Law('L2',('mid','y'),'head'))
        if kind in ('unknown','nested_unknown'):rows=[('a','x','b','s1')]
        if kind=='conflict':rows.append(('a','x','e','s4'))
        if kind=='nested_conflict':
            roles=tuple(h.Role(r.name,r.domain,r.target,True) if r.name=='x' else r for r in roles);rows.append(('a','x','e','s4'))
        w=h.Map(entities,roles,tuple(h.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)));q=Query('a','head');pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context=S)
        return w,LogicalTask(pin,laws,q)
    def test_exact_observed_and_flat_union(self):
        for k,op,vals in [('direct','observation',(('d','observed'),)),('flat','flat',(('c','conditional'),)),('flat_union','flat',(('c','conditional'),('d','observed'))),('nested','nested',(('c','conditional'),))]:
            w,t=self.make(k);r=orchestrate(self.b,w,t,budget=100000);self.assertEqual(r.operator,op);self.assertTrue(r.primary_qualified,(k,r.reason));self.assertEqual(r.values,vals);self.assertLessEqual(r.work,100000)
    def test_observed_only_does_not_evaluate_laws(self):
        w,t=self.make('flat_union');a=orchestrate(self.b,w,replace(t,intent='observed_fact_only'),budget=100000)
        self.assertEqual(a.status,'observed_slot_observed');self.assertEqual(a.values,(('d','observed'),));self.assertFalse(a.primary.laws_evaluated);self.assertTrue(a.primary.competing_law_keys)
    def test_unknown_questions_preserve_primary(self):
        for k in ('unknown','nested_unknown','guard_missing'):
            w,t=self.make(k);a=orchestrate(self.b,w,t,budget=100000);b=orchestrate(self.b,w,replace(t,diagnostics='both'),budget=100000)
            self.assertEqual(a.status,'unknown',(k,a.reason));self.assertTrue(a.primary_qualified);self.assertEqual(a.primary,b.primary);self.assertEqual(b.diagnostic.status,'qualified_current_demands');self.assertTrue(b.diagnostic.result);self.assertFalse(b.execution_permitted or b.write_permitted)
            for s,pred,target,_ in b.diagnostic.result:self.assertEqual(w.lookup(S,s,pred),());self.assertEqual(w.schema[pred].target,target)
    def test_conflict_repairs_no_promotion(self):
        for k in ('conflict','nested_conflict','derived_conflict'):
            w,t=self.make(k);version=w.version;a=orchestrate(self.b,w,t,budget=100000);b=orchestrate(self.b,w,replace(t,diagnostics='both'),budget=100000)
            self.assertEqual(a.status,'conflict',(k,a.reason));self.assertTrue(a.primary_qualified);self.assertEqual(a.primary,b.primary);self.assertEqual(b.values,());self.assertEqual(b.diagnostic.kind,'local_repair_hypotheses');self.assertEqual(w.version,version);self.assertFalse(b.execution_permitted or b.write_permitted)
    def test_recursive_and_stale_no_retry(self):
        w,q,laws=recursive_fixture(self.h,7,[(i,i+1) for i in range(6)],direction='right');pin,_=caller_catalog_pin(self.b,w,laws,owner='owner',context=S)
        t=LogicalTask(pin,laws,q);a=orchestrate(self.b,w,t,budget=100000);self.assertEqual(a.operator,'recursive');self.assertTrue(a.primary_qualified,a.reason)
        w,t=self.make('stale');a=orchestrate(self.b,w,replace(t,diagnostics='both'),budget=100000);self.assertFalse(a.primary_qualified);self.assertIsNone(a.diagnostic);self.assertEqual(a.operator,'none')
        w,t=self.make('flat');a=orchestrate(self.b,w,replace(t,laws=()),budget=100000);self.assertFalse(a.primary_qualified);self.assertIsNone(a.diagnostic)
        changed=w.revise(retract=('f0',));a=orchestrate(self.b,changed,t,budget=100000);self.assertEqual(a.reason,'foreign_or_stale_snapshot')
    def test_caps_and_static_control(self):
        w,t=self.make('flat_union')
        for policy in ('auto','cold_nested','cold_recursive','explicit_flat'):
            for cap in (0,1,16,128,512,1024,32768):
                a=orchestrate(self.b,w,t,budget=cap,policy=policy);self.assertLessEqual(a.work,cap)
                if a.primary_qualified:self.assertEqual(a.values,(('c','conditional'),('d','observed')))
                else:self.assertEqual(a.values,())

if __name__=='__main__':unittest.main()

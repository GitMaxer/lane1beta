"""Explicit public count-only compact finite-depth-one admission."""
import os,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternIntent,PatternVariable,PatternAtom,PatternBudget,_Meter
from .observed_treewidth import TreewidthIntent,TreewidthBudget,read_treewidth_count
from .observed_factorized import FactorizedIntent,FactorizedBudget,read_factorized_patterns
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count
from .observed_distinct_sources import DistinctSourceIntent
from .cognitive_menu import dispatch,ObservedFactorizedIntent,ObservedTreewidthCountIntent,ObservedCutsetCountIntent,ObservedConjunctiveIntent,ObservedSourceAllocationIntent,ResourceHint
from .fast_menu import dispatch as fast_dispatch
from .test_observed_conjunctive import fixture,raw_oracle
from .test_compact_observed_slots import same_result
from .stock_resource import intent_fingerprint
from .extraction import NavigationBatch
from .law_catalog import MAX_WORK


def arms(p,objective='count'):
    names=tuple(v.name for v in p.variables);selected=(tuple(v.subjects[0] for v in p.variables),) if objective=='selected' else ();expand=objective=='all'
    # width2 and factorized simple paths/triangles; matching separator covers
    # every edge in both 3-node triangle and 4-node path.
    t=TreewidthIntent(p,names,True,selected,expand);f=FactorizedIntent(p,(names[1],names[2]),True,selected,expand);k=CutsetIntent(p,(names[1],),tuple(x for x in names if x!=names[1]),True,selected,expand)
    yield ObservedTreewidthCountIntent(t,'bucket',slot_intake='compact_depth_one'),read_treewidth_count,{}
    yield ObservedTreewidthCountIntent(replace(t,include_tables=False),'stream_hash',slot_intake='compact_depth_one'),read_treewidth_count,{}
    for method in ('separator','separator_adaptive','enumerate'):
        q='support_keys';yield ObservedFactorizedIntent(f,method,q,slot_intake='compact_depth_one'),read_factorized_patterns,dict(qualification=q)
    for method in ('condition_bucket','condition_stream','condition_grouped'):
        yield ObservedCutsetCountIntent(k,method,slot_intake='compact_depth_one'),read_cutset_count,{}

class TestPublicCompactObservedSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_public_direct_fast_count_and_witness(self):
        for n,kind in enumerate(('path','triangle','skew_triangle','filtered','functional','missing','conflict')*2):
            w,p=fixture(self.c,41412+n,4,kind,bool(n%2));oracle,slots=raw_oracle(w,p)
            for objective in ('count','selected','all'):
                for i,fn,opts in arms(p,objective):
                    for cap in (0,1,128,4096,16384,1000000):
                        direct=fn(self.b,w,i.task,budget=cap,method=i.method,limits=i.limits,slot_intake='compact_depth_one',**opts)
                        r=dispatch(w,i,budget=cap,hkb_binding=self.b);f=fast_dispatch(w,i,budget=cap,hkb_binding=self.b)
                        self.assertEqual(r,f);self.assertEqual(r.result,direct);self.assertEqual(r.charged,direct.work_units);self.assertLessEqual(r.charged,cap);self.assertFalse(r.execution_permitted or r.independently_certified)
                        if direct.count_independently_verified:self.assertEqual((direct.pattern_count,direct.slots),(len(oracle),slots))
                        else:self.assertFalse(direct.current_edges or direct.slots)
                        if direct.expansion_independently_verified:self.assertEqual(direct.expanded_patterns,oracle)
                    base=dispatch(w,replace(i,slot_intake='generic'),budget=1000000,hkb_binding=self.b)
                    self.assertTrue(same_result(base.result,r.result),(kind,objective,i.method))
    def test_public_explicit_count_only_pins_budget_and_tamper(self):
        c=self.c;b=self.b;w,p=fixture(c,9157,4,'triangle');args=tuple(arms(p,'selected'))
        for i,fn,opts in args:
            with self.assertRaises(ValueError):replace(i,slot_intake='auto')
            with self.assertRaises(ValueError):replace(i,slot_intake=True)
            class Str(str):pass
            with self.assertRaises(ValueError):replace(i,slot_intake=Str('compact_depth_one'))
            with self.assertRaises(ValueError):intent_fingerprint(i)
            with self.assertRaises(ValueError):dispatch(w,i,budget=100000,hkb_binding=b,navigation=NavigationBatch(p.owner,p.generation,p.context,()))
            self.assertEqual(dispatch(w,i,budget=100000).status,'refused')
            self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=replace(b)).status,'refused')
            self.assertEqual(dispatch(w,i,budget=MAX_WORK+1,hkb_binding=b).status,'refused')
            x=w.revise(add=(c.Fact('later','foreign','s0-0','r0','s1-0','new'),));self.assertEqual(x.scope_versions[p.context],p.scope_version)
            self.assertEqual(dispatch(x,i,budget=100000,hkb_binding=b).status,'refused')
            stale=replace(i,task=replace(i.task,pattern=replace(p,scope_version='0'*64)))
            self.assertEqual(dispatch(w,stale,budget=100000,hkb_binding=b).status,'refused')
            foreign=replace(i,task=replace(i.task,pattern=replace(p,context='foreign')))
            self.assertEqual(dispatch(w,foreign,budget=100000,hkb_binding=b).status,'refused')
            hint=ResourceHint(p.owner,p.generation,30,200);r=dispatch(w,i,budget=100000,hkb_binding=b,resources=hint);self.assertEqual(r,fast_dispatch(w,i,budget=100000,hkb_binding=b,resources=hint));self.assertEqual(r.result,fn(b,w,i.task,budget=r.effective_budget,method=i.method,limits=i.limits,slot_intake='compact_depth_one',**opts));self.assertLessEqual(r.charged,r.effective_budget)
            malformed=replace(i);object.__setattr__(malformed,'slot_intake','auto');self.assertEqual(dispatch(w,malformed,budget=100000,hkb_binding=b).status,'refused')
        with self.assertRaises(TypeError):ObservedConjunctiveIntent(p,slot_intake='compact_depth_one')
        with self.assertRaises(TypeError):ObservedSourceAllocationIntent(DistinctSourceIntent(p,tuple(v.subjects[0] for v in p.variables)),'capacity','kuhn',slot_intake='compact_depth_one')
        # Real same-current valid producer output for other finite requested
        # subjects cannot pass the independently derived caller inventory.
        from . import compact_observed_slots as reader
        other=replace(p,variables=tuple(replace(v,subjects=v.subjects[1:]) for v in p.variables));receipt,variables,roles=reader._produce(b,w,other,PatternBudget(),_Meter(100000))
        with patch.object(reader,'_produce',return_value=(receipt,variables,roles)):
            for i,_,_ in args:
                r=dispatch(w,i,budget=100000,hkb_binding=b);self.assertEqual(r.status,'refused');self.assertFalse(r.result.current_edges or r.result.slots)
    def test_actual_malformed_local_type_and_conflict(self):
        c=self.c;b=self.b
        class Spoof(c.Fact):
            def __getattribute__(self,name):
                if name=='source':return 'fake'
                return super().__getattribute__(name)
        class RoleSpoof(c.Role):
            def __getattribute__(self,name):
                if name=='functional':return False
                return super().__getattribute__(name)
        w,p=fixture(c,711,4,'functional');raw=w.facts[0];role=w.roles[0]
        # Ensure locally encountered exact requested slot, not foreign row.
        raw=next(f for f in w.facts if f.scope==p.context and f.role==role.name)
        for world in (c.Map(w.entities,w.roles,tuple(Spoof(**vars(f)) if f is raw else f for f in w.facts)),c.Map(w.entities,tuple(RoleSpoof(**vars(r)) if r is role else r for r in w.roles),w.facts)):
            self.assertEqual(world.version,w.version)
            for i,_,_ in arms(p):
                r=dispatch(world,i,budget=100000,hkb_binding=b);self.assertEqual(r.status,'refused');self.assertFalse(r.result.current_edges or r.result.slots);self.assertEqual(r,fast_dispatch(world,i,budget=100000,hkb_binding=b))
        clash=next(x for x in p.variables[1].subjects if x!=raw.obj);z=w.revise(add=(c.Fact('clash','scope',raw.subject,raw.role,clash,'other'),));q=replace(p,generation=z.version,scope_version=z.scope_versions[p.context]);truth,slots=raw_oracle(z,q)
        for i,_,_ in arms(q):
            r=dispatch(z,i,budget=100000,hkb_binding=b);self.assertTrue(r.result.count_independently_verified);self.assertEqual((r.result.pattern_count,r.result.slots),(len(truth),slots));self.assertTrue(any(x.status=='functional_conflict' for x in r.result.slots))

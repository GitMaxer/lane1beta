"""Actual HKB constructor accepts Python Fact/Role subclasses: local guard."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,read_observed_patterns
from .observed_factorized import FactorizedIntent,read_factorized_patterns
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_cutset import CutsetIntent,read_cutset_count
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .observed_source_capacity import qualify_source_capacity
from .observed_source_stability import qualify_source_stability
from .observed_source_resilience import qualify_source_resilience
from .cognitive_menu import (dispatch,ObservedConjunctiveIntent,ObservedFactorizedIntent,ObservedTreewidthCountIntent,
    ObservedCutsetCountIntent,ObservedSourceAllocationIntent)
from .fast_menu import dispatch as fast_dispatch
from .benchmark_u16_local_scale import LocalProbe
from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
from .test_observed_conjunctive import raw_oracle

def path(c,w):
    return PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],
        (PatternVariable('x','N',('a',)),PatternVariable('y','N',('b','c')),PatternVariable('z','N',('d',))),
        (PatternAtom('x','r','y'),PatternAtom('y','s','z')))

def public_intents(p,selected=('a','b','d')):
    for method in ('hash','hash_mrv'):yield ObservedConjunctiveIntent(p,method)
    for method,qualification in (('separator','full_cartesian'),('separator_adaptive','support_keys'),('enumerate','support_keys'),('enumerate_independent','full_cartesian')):
        yield ObservedFactorizedIntent(FactorizedIntent(p,('y',)),method,qualification)
    for method in ('bucket','stream_hash'):yield ObservedTreewidthCountIntent(TreewidthIntent(p,('x','z','y')),method)
    for method in ('condition_bucket','condition_stream','condition_grouped'):
        yield ObservedCutsetCountIntent(CutsetIntent(p,('y',),('x','z')),method)
    q=DistinctSourceIntent(p,selected)
    for obj,method in (('distinct','augment'),('distinct','augment_free_first'),('capacity','kuhn'),('capacity','kuhn_free_first'),
                       ('stability','alternating'),('resilience','subset_bitset'),('resilience','subset_incidence')):
        yield ObservedSourceAllocationIntent(q,obj,method)

def direct(b,w,i,cap):
    if type(i)is ObservedConjunctiveIntent:return read_observed_patterns(b,w,i.task,budget=cap,method=i.method,limits=i.limits)
    if type(i)is ObservedFactorizedIntent:return read_factorized_patterns(b,w,i.task,budget=cap,method=i.method,limits=i.limits,qualification=i.qualification)
    if type(i)is ObservedTreewidthCountIntent:return read_treewidth_count(b,w,i.task,budget=cap,method=i.method,limits=i.limits)
    if type(i)is ObservedCutsetCountIntent:return read_cutset_count(b,w,i.task,budget=cap,method=i.method,limits=i.limits)
    fn={'distinct':qualify_distinct_sources,'capacity':qualify_source_capacity,'stability':qualify_source_stability,'resilience':qualify_source_resilience}[i.objective]
    return fn(b,w,i.task,budget=cap,method=i.method,limits=i.limits)

def exposed_source(c):
    reads=[]
    class SourceSpoof(c.Fact):
        def __getattribute__(self,name):
            if name=='source':
                reads.append(name);return 'spoofed-distinct'
            return super().__getattribute__(name)
    w=c.Map({'a':'N','b':'N','c':'N','d':'N'},(c.Role('r','N','N'),c.Role('s','N','N')),
            (c.Fact('r','scope','a','r','b','same'),SourceSpoof('s','scope','b','s','d','same')))
    reads.clear();return w,reads

def exposed_role(c):
    reads=[]
    class RoleSpoof(c.Role):
        def __getattribute__(self,name):
            if name=='functional':reads.append(name);return False
            return super().__getattribute__(name)
    w=c.Map({'a':'N','b':'N','c':'N','d':'N'},(RoleSpoof('r','N','N',True),c.Role('s','N','N')),
            (c.Fact('r1','scope','a','r','b','g1'),c.Fact('r2','scope','a','r','c','g2'),
             c.Fact('s1','scope','b','s','d','g3'),c.Fact('s2','scope','c','s','d','g4')))
    reads.clear();return w,reads

class TestObservedExactHKBComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_same_hash_public_fact_and_role_spoof_refused(self):
        for make in (exposed_source,exposed_role):
            w,reads=make(self.c);canon=self.c.Map.load(w.dump());self.assertEqual(w.version,canon.version);self.assertEqual(w.scope_versions,canon.scope_versions)
            p=path(self.c,w)
            for i in public_intents(p):
                for cap in (0,1,16,64,100000):
                    d=direct(self.b,w,i,cap);r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                    self.assertEqual(r.result,d);self.assertEqual(r.charged,d.work_units);self.assertLessEqual(r.charged,cap)
                    self.assertIn(r.status,('refused','deferred'));self.assertFalse(r.execution_permitted or r.independently_certified)
                    self.assertFalse(any(getattr(d,k,False) for k in ('qualified','complete_observed_enumeration','count_independently_verified','capacity_independently_verified','stability_independently_verified','resilience_independently_verified')))
                    self.assertFalse(any(getattr(d,k,()) for k in ('patterns','current_edges','slots','selected','expanded_patterns','choices','matched','occurrences','allocation','witness','deficit')))
                self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b),fast_dispatch(w,i,budget=100000,hkb_binding=self.b))
                self.assertEqual(dispatch(w,i,budget=100000,hkb_binding=self.b).status,'refused')
                d=direct(self.b,canon,i,100000);r=dispatch(canon,i,budget=100000,hkb_binding=self.b)
                self.assertEqual(r.result,d);self.assertNotIn(r.status,('refused','deferred'))
                if type(i)is ObservedConjunctiveIntent:self.assertEqual((d.patterns,d.slots),raw_oracle(canon,p))
            self.assertEqual(reads,[])  # public operation never executed malformed override
    def test_source_filter_and_independent_current_replay(self):
        w,reads=exposed_source(self.c);canon=self.c.Map.load(w.dump());p=path(self.c,w)
        p=replace(p,atoms=(p.atoms[0],replace(p.atoms[1],source_group='spoofed-distinct')))
        truth,slots=raw_oracle(canon,p);self.assertEqual(truth,())
        for i in public_intents(p):
            x=dispatch(w,i,budget=100000,hkb_binding=self.b)
            self.assertEqual(x.status,'refused')
            y=dispatch(canon,i,budget=100000,hkb_binding=self.b)
            if type(i)is ObservedSourceAllocationIntent:self.assertEqual(y.result.status,'unqualified_observed_pattern')
            elif type(i)is ObservedConjunctiveIntent:self.assertEqual(y.result.patterns,())
            else:self.assertEqual(y.result.pattern_count,0)
        q=GraphRequest(p.owner,p.generation,p.context,('s',),subjects=('b',),expected_scope_version=p.scope_version)
        limits=ExtractionBudget(max_work_units=1000,max_candidates=0,max_seeds=1,max_roles=1,max_rows=16,max_edges=16,max_nodes=16)
        view=extract_view(canon,q,limits,owner=p.owner,expected_fact_type=self.c.Fact)
        self.assertTrue(view.complete)
        v=verify_current_view(w,view,limits,owner=p.owner,expected_fact_type=self.c.Fact)
        self.assertFalse(v.ok);self.assertEqual(v.reason,'malformed_current_row_type');self.assertEqual(v.rows_inspected,1);self.assertEqual(reads,[])
    def test_malformed_row_attempt_charged_and_no_global_scan(self):
        c=self.c;reads=[]
        class Bad(c.Fact):
            def __getattribute__(self,name):
                if name=='source':reads.append(name);return 'spoof'
                return super().__getattribute__(name)
        roles=(c.Role('r','N','N'),c.Role('s','N','N'))
        facts=tuple(c.Fact(f'{j:03d}','scope','a','r','b','same') for j in range(30))+(Bad('zzz','scope','a','r','b','same'),c.Fact('s','scope','b','s','d','same'))
        w=c.Map({'a':'N','b':'N','c':'N','d':'N'},roles,facts);reads.clear();i=ObservedConjunctiveIntent(path(c,w))
        with LocalProbe(w,c) as probe:r=dispatch(w,i,budget=100000,hkb_binding=self.b)
        self.assertEqual(r.status,'refused');self.assertEqual(r.result.reason,'nonexact_HKB_Fact_type');self.assertEqual(reads,[])
        self.assertEqual(probe.calls['edge_validation'],30);self.assertGreaterEqual(r.result.cost.extraction,31)
        self.assertEqual(probe.calls['lookup'],1);self.assertEqual(probe.summary()['global_fact_loads'],0)
        self.assertEqual(probe.summary()['global_mapping_non_get_calls'],0)
        for cap in range(0,r.charged+1):
            z=dispatch(w,i,budget=cap,hkb_binding=self.b);self.assertLessEqual(z.charged,cap);self.assertFalse(z.result.complete_observed_enumeration)
    def test_actual_binding_and_exact_public_subclass_rejection(self):
        c=self.c;w,_=exposed_source(c);plain=c.Map.load(w.dump());p=path(c,plain)
        class AliasIntent(ObservedConjunctiveIntent):pass
        class AliasAtom(PatternAtom):pass
        class AliasVar(PatternVariable):pass
        class AliasString(str):pass
        class AliasMap(c.Map):pass
        with self.assertRaises(ValueError):dispatch(plain,AliasIntent(p),budget=100000,hkb_binding=self.b)
        with self.assertRaises(ValueError):replace(p,atoms=(AliasAtom('x','r','y'),p.atoms[1]))
        with self.assertRaises(ValueError):replace(p,variables=(AliasVar('x','N',('a',)),)+p.variables[1:])
        with self.assertRaises(ValueError):replace(p.atoms[0],source_group=AliasString('same'))
        fake=AliasMap(plain.entities,plain.roles,plain.facts);self.assertEqual(fake.version,plain.version)
        for i in public_intents(p):
            self.assertEqual(dispatch(fake,i,budget=100000,hkb_binding=self.b).status,'refused')
            self.assertEqual(dispatch(plain,i,budget=100000,hkb_binding=replace(self.b)).status,'refused')
if __name__=='__main__':unittest.main()

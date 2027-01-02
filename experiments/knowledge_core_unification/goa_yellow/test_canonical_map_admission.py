import os,gc,weakref,unittest
from dataclasses import replace
from types import MappingProxyType
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_conjunctive import fixture
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .cognitive_menu import (ObservedConjunctiveIntent,ObservedFactorizedIntent,ObservedTreewidthCountIntent,
    ObservedCutsetCountIntent,ObservedSourceAllocationIntent,dispatch)
from .observed_factorized import FactorizedIntent
from .observed_treewidth import TreewidthIntent
from .observed_cutset import CutsetIntent
from .observed_distinct_sources import DistinctSourceIntent
from . import canonical_map_admission as m

def admit(b,w,owner='caller',limits=m.CanonicalAdmissionBudget()):
    return m.issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=limits)

def kwargs(p):return dict(owner=p.owner,generation=p.generation,context=p.context,scope_version=p.scope_version)

class TestCanonicalMapAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_hashes_and_limits(self):
        c=self.c;b=self.b
        worlds=[fixture(c,6123+j,4,k)[0] for j,k in enumerate(('triangle','filtered','conflict','missing'))]
        # Unicode and escaping canonical JSON, no hidden source.
        worlds.append(c.Map({'конь\n"':'тип','木':'тип'},(c.Role('связь','тип','тип'),),
                    (c.Fact('ключ','контекст','конь\n"','связь','木','источник\\🟡'),)))
        worlds.append(c.Map({},(),()))
        for w in worlds:
            r=admit(b,w);self.assertEqual(r.status,'issued',r.reason)
            self.assertTrue(r.canonical_version_verified and r.scope_hashes_verified and r.index_integrity_verified)
            self.assertFalse(r.execution_permitted or r.write_permitted or r.empirical_independence)
            for cap in (0,1,r.work_units-1,r.work_units):
                x=admit(b,w,limits=m.CanonicalAdmissionBudget(max_work_units=cap));self.assertLessEqual(x.work_units,cap)
                self.assertEqual(x.status,'issued' if cap==r.work_units else 'deferred')
                if x.status!='issued':self.assertIsNone(x.lease)
            for cap in (0,r.cost.hash_bytes-1,r.cost.hash_bytes):
                x=admit(b,w,limits=m.CanonicalAdmissionBudget(max_hash_bytes=cap));self.assertLessEqual(x.cost.hash_bytes,cap)
                self.assertEqual(x.status,'issued' if cap==r.cost.hash_bytes else 'deferred')
            if w.facts:
                for field in ('max_records','max_roles','max_entities','max_index_slots','max_scopes'):
                    x=admit(b,w,limits=m.CanonicalAdmissionBudget(**{field:0}));self.assertEqual(x.status,'deferred');self.assertEqual(x.cost.record_checks,0)
    def test_hidden_and_exposed_subclasses_refused(self):
        c=self.c;b=self.b
        class Moving(c.Fact):
            def __getattribute__(self,name):
                if name=='subject':return 'b'
                return super().__getattribute__(name)
        class Source(c.Fact):
            def __getattribute__(self,name):
                if name=='source':return 'spoofed'
                return super().__getattribute__(name)
        class Role(c.Role):
            def __getattribute__(self,name):
                if name=='functional':return False
                return super().__getattribute__(name)
        for row,role in ((Moving('f','scope','a','r','b','g'),c.Role('r','N','N')),
                         (Source('f','scope','a','r','b','g'),c.Role('r','N','N')),
                         (c.Fact('f','scope','a','r','b','g'),Role('r','N','N',True))):
            w=c.Map({'a':'N','b':'N'},(role,),(row,));canon=c.Map.load(w.dump())
            self.assertEqual((w.version,w.scope_versions),(canon.version,canon.scope_versions))
            bad=admit(b,w);self.assertEqual(bad.status,'refused');self.assertIsNone(bad.lease)
            self.assertEqual(admit(b,canon).status,'issued')
    def test_lease_identity_weak_and_wrapper(self):
        c=self.c;b=self.b;w,p=fixture(c,234,4,'triangle');r=admit(b,w);lease=r.lease
        work=m.lease_check_work(**kwargs(p))
        self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=work-1,**kwargs(p)).ok)
        self.assertTrue(m.check_canonical_map_lease(b,w,lease,budget=work,**kwargs(p)).ok)
        for bad in (replace(lease),m.CanonicalMapLease(lease.owner,lease.generation,lease.shape)):
            self.assertFalse(m.check_canonical_map_lease(b,w,bad,budget=work,**kwargs(p)).ok)
        for x in (c.Map.load(w.dump()),w.revise()):
            self.assertEqual(x.version,w.version);self.assertFalse(m.check_canonical_map_lease(b,x,lease,budget=work,**kwargs(p)).ok)
        x=w.revise(add=(c.Fact('new','foreign','s0-0','r0','s1-0','late'),))
        self.assertFalse(m.check_canonical_map_lease(b,x,lease,budget=work,**kwargs(p)).ok)
        self.assertFalse(m.check_canonical_map_lease(replace(b),w,lease,budget=work,**kwargs(p)).ok)
        self.assertFalse(m.check_canonical_map_lease(bind_hkb_read(c.read),w,lease,budget=work,**kwargs(p)).ok)
        stale=kwargs(p);stale['scope_version']='0'*64
        self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=work,**stale).ok)
        stale=kwargs(p);stale['owner']='foreign';self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=10000,**stale).ok)
        i=ObservedConjunctiveIntent(p)
        for cap in (0,work,2*work,2*work+128,100000):
            z=m.dispatch_admitted_observed(b,w,lease,i,budget=cap)
            self.assertLessEqual(z.charged,cap)
            if cap<2*work:self.assertFalse(z.lease_verified);self.assertIsNone(z.result)
            else:
                self.assertTrue(z.lease_verified);self.assertEqual(z.result,dispatch(w,i,budget=cap-2*work,hkb_binding=b))
        # Weak registry must not retain actual world or binding.
        n=len(m._ISSUED);b2=bind_hkb_read(c.read);w2,p2=fixture(c,345,4,'path');r2=admit(b2,w2);l2=r2.lease
        wb,bb=weakref.ref(w2),weakref.ref(b2);self.assertEqual(len(m._ISSUED),n+1)
        del w2,b2,r2;gc.collect();self.assertIsNone(wb());self.assertIsNone(bb())
        del l2;gc.collect();self.assertEqual(len(m._ISSUED),n)
    def test_admitted_all_observed_purposes_exact_direct_parity(self):
        from .test_observed_treewidth import fixture as graph_fixture
        c=self.c;b=self.b;w,p,order=graph_fixture(c,327,3,'path3','filtered')
        lease=admit(b,w).lease;work=m.lease_check_work(**kwargs(p))
        selected=tuple(v.subjects[-1] for v in p.variables)
        q=DistinctSourceIntent(p,selected)
        arms=[*(ObservedConjunctiveIntent(p,x) for x in ('hash','hash_mrv')),
              *(ObservedFactorizedIntent(FactorizedIntent(p,('x1',)),x,y) for x,y in (
                   ('separator','full_cartesian'),('separator_adaptive','support_keys'),('enumerate','support_keys'),('enumerate_independent','full_cartesian'))),
              *(ObservedTreewidthCountIntent(TreewidthIntent(p,order),x) for x in ('bucket','stream_hash')),
              *(ObservedCutsetCountIntent(CutsetIntent(p,('x1',),('x0','x2')),x) for x in ('condition_bucket','condition_stream','condition_grouped')),
              *(ObservedSourceAllocationIntent(q,obj,x) for obj,x in (
                    ('distinct','augment'),('distinct','augment_free_first'),('capacity','kuhn'),('capacity','kuhn_free_first'),
                    ('stability','alternating'),('resilience','subset_bitset'),('resilience','subset_incidence')))]
        for i in arms:
            for cap in (0,work,2*work,2*work+128,100000):
                z=m.dispatch_admitted_observed(b,w,lease,i,budget=cap)
                self.assertLessEqual(z.charged,cap);self.assertFalse(z.execution_permitted or z.write_permitted)
                if cap<2*work:self.assertFalse(z.lease_verified);self.assertIsNone(z.result)
                else:
                    self.assertTrue(z.lease_verified)
                    expected=dispatch(w,i,budget=cap-2*work,hkb_binding=b)
                    self.assertEqual(z.result,expected);self.assertEqual(z.charged,expected.charged+2*work)
        with self.assertRaises(ValueError):m.dispatch_admitted_observed(b,w,lease,object(),budget=100000)
        stale=ObservedConjunctiveIntent(replace(p,scope_version='0'*64))
        self.assertIsNone(m.dispatch_admitted_observed(b,w,lease,stale,budget=100000).result)
    def test_canonical_hash_and_mapping_tamper_refusal(self):
        c=self.c;b=self.b;w,p=fixture(c,7891,4,'triangle')
        for field in ('scope_versions','records','schema','index','version'):
            x=c.Map.load(w.dump())
            if field=='scope_versions':
                data=dict(x.scope_versions);data[p.context]='0'*64;value=MappingProxyType(data)
            elif field=='records':
                data=dict(x.records);data[x.facts[0].key]=replace(x.facts[0]);value=MappingProxyType(data)
            elif field=='schema':
                data=dict(x.schema);data[x.roles[0].name]=replace(x.roles[0]);value=MappingProxyType(data)
            elif field=='index':
                data=dict(x.index);key=next(iter(data));data[key]=data[key]+(data[key][-1],);value=MappingProxyType(data)
            else:value='0'*64
            object.__setattr__(x,field,value)
            z=admit(b,x);self.assertEqual(z.status,'refused',(field,z))
            self.assertIsNone(z.lease)
        class AliasMap(c.Map):pass
        x=AliasMap(w.entities,w.roles,w.facts);self.assertEqual(x.version,w.version);self.assertEqual(admit(b,x).status,'refused')
        long=c.Map({'abcde':'N'},(),());z=admit(b,long,owner='x',limits=m.CanonicalAdmissionBudget(max_field_chars=2))
        self.assertEqual(z.status,'deferred');self.assertEqual(z.reason,'admission_field_char_budget');self.assertIsNone(z.lease)
    def test_reflection_guards_and_explicit_limit(self):
        c=self.c;b=self.b;w,p=fixture(c,234,4,'triangle');lease=admit(b,w).lease
        old=w.index;object.__setattr__(w,'index',MappingProxyType(dict(old)))
        self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=10000,**kwargs(p)).ok)
        object.__setattr__(w,'index',old)  # detected lease remains revoked
        self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=10000,**kwargs(p)).ok)
        self.assertEqual(admit(b,w).status,'issued')
        lease=admit(b,w).lease;object.__setattr__(lease,'shape',replace(lease.shape,records=0))
        self.assertFalse(m.check_canonical_map_lease(b,w,lease,budget=10000,**kwargs(p)).ok)
        # One-time verification checks exact index coverage, not just digest.
        wrong=dict(w.index);wrong.pop(next(iter(wrong)));object.__setattr__(w,'index',MappingProxyType(wrong))
        self.assertEqual(admit(b,w).status,'refused')
        object.__setattr__(w,'index',old)
        # Hostile in-place Fact mutation is explicitly outside the O(1)
        # identity lease guarantee. Re-admission detects changed hash.
        lease=admit(b,w).lease;row=w.facts[0];object.__setattr__(row,'source','hostile-reflection')
        self.assertTrue(m.check_canonical_map_lease(b,w,lease,budget=10000,**kwargs(p)).ok)
        self.assertEqual(admit(b,w).status,'refused')
if __name__=='__main__':unittest.main()

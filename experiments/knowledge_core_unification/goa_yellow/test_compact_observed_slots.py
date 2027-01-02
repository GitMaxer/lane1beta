import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternBudget,PatternIntent,PatternVariable,PatternAtom,_Meter,_slots,_project,_independent_project,PatternCost,_Limit,_Invalid
from .compact_observed_slots import _produce,_slots_compact,verify_compact_intake
from .test_observed_conjunctive import fixture
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_factorized import FactorizedIntent,read_factorized_patterns
from .observed_cutset import CutsetIntent,read_cutset_count
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .observed_source_capacity import qualify_source_capacity
from .observed_source_stability import qualify_source_stability
from .observed_source_resilience import qualify_source_resilience

def same_result(a,b):
    # Stability/resilience contains the original exact capacity receipt with
    # its own separate cost accounting; strip costs only, no evidence fields.
    if hasattr(a,'allocation') and a.allocation is not None and hasattr(a.allocation,'cost'):
        a=replace(a,allocation=replace(a.allocation,cost=b.allocation.cost))
    return replace(a,cost=b.cost)==b

def output_result(result):
    # All witnesses only emitted when existing downstream operator qualifies.
    return getattr(result,'current_edges',()) or getattr(result,'slots',())

class TestCompactObservedSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_intake_and_independent_projection(self):
        c=self.c;b=self.b
        for k,kind in enumerate(('path','triangle','square','skew_triangle','skew_square','repeated','self','functional','filtered','missing','conflict')*4):
            w,i=fixture(c,88100+k,4+k%8,kind,bool(k%2));limits=PatternBudget()
            a=_slots(b,w,i,limits,_Meter(10000000));z=_slots_compact(b,w,i,limits,_Meter(10000000))
            self.assertEqual([(x.edges,x.slots) for x in a[0]],[(x.edges,x.slots) for x in z[0]])
            self.assertEqual(a[1:],z[1:]);self.assertEqual(_project(i,*a,_Meter(10000000)),_project(i,*z,_Meter(10000000)));self.assertEqual(_independent_project(i,*a,_Meter(10000000)),_independent_project(i,*z,_Meter(10000000)))
    def test_full_count_selected_expansion_and_source_parity(self):
        c=self.c;b=self.b
        for k,kind in enumerate(('path','triangle','skew_triangle','filtered','functional','missing','conflict')*3):
            w,i=fixture(c,31009+k,4,kind,bool(k%2));names=tuple(v.name for v in i.variables);sel=tuple(v.subjects[0] for v in i.variables);q=DistinctSourceIntent(i,sel);expand=bool(k%2);selected=() if expand else (sel,)
            # All assignment enumeration remains identical existing operator;
            # optional input requalification does not alter proof/witness.
            args=[(read_treewidth_count,TreewidthIntent(i,names,include_tables=True,selected_assignments=selected,expand_all=expand),dict(method='bucket')),
                  (read_factorized_patterns,FactorizedIntent(i,(names[1],names[2]),include_blocks=True,selected_assignments=selected,expand_all=expand),dict(method='separator_adaptive',qualification='support_keys')),
                  (read_cutset_count,CutsetIntent(i,(names[1],),tuple(x for x in names if x!=names[1]),include_conditions=True,selected_assignments=selected,expand_all=expand),dict(method='condition_grouped')),
                  (qualify_distinct_sources,q,dict(method='augment_free_first')),(qualify_source_capacity,q,dict(method='kuhn_free_first')),(qualify_source_stability,q,dict(method='alternating')),(qualify_source_resilience,q,dict(method='subset_bitset'))]
            for fn,request,options in args:
                base=fn(b,w,request,budget=1000000,**options);new=fn(b,w,request,budget=1000000,slot_intake='compact_depth_one',**options)
                self.assertEqual(base.status,new.status,(kind,fn.__name__,base.status,new.status,new.reason));self.assertTrue(same_result(base,new),(kind,fn.__name__,base,new))
                for cap in (0,1,128,new.work_units-1,new.work_units):
                    r=fn(b,w,request,budget=cap,slot_intake='compact_depth_one',**options);self.assertLessEqual(r.work_units,cap)
                    if cap==new.work_units:self.assertEqual(r,new)
                    if r.status=='deferred':self.assertFalse(output_result(r))
    def test_tampered_current_receipt_and_scope(self):
        w,i=fixture(self.c,984,5,'triangle');r,_,_=_produce(self.b,w,i,PatternBudget(),_Meter(1000000));ok=verify_compact_intake(self.b,w,i,r,budget=1000000);self.assertTrue(ok.ok,ok.reason)
        first=r.views[0];slot=first.slots[0];e=first.edges[0]
        variants=[replace(r,owner='foreign'),replace(r,generation='0'*64),replace(r,scope_version='0'*64),replace(r,context='foreign'),replace(r,views=r.views[:-1]),replace(r,views=(replace(first,slots=first.slots[1:]),)+r.views[1:]),replace(r,views=(replace(first,slots=(replace(slot,status='missing' if slot.status!='missing' else 'observed'),)+first.slots[1:]),)+r.views[1:]),replace(r,views=(replace(first,edges=first.edges[1:]),)+r.views[1:]),replace(r,views=(replace(first,edges=(e,)+first.edges),)+r.views[1:])]
        for field in ('id','subject','predicate','object','context','source','version','scope_version'):
            variants.append(replace(r,views=(replace(first,edges=(replace(e,**{field:'forged'}),)+first.edges[1:]),)+r.views[1:]))
        for bad in variants:self.assertFalse(verify_compact_intake(self.b,w,i,bad,budget=1000000).ok)
        for cap in (0,1,ok.work_units-1,ok.work_units):
            x=verify_compact_intake(self.b,w,i,r,budget=cap);self.assertLessEqual(x.work_units,cap);self.assertEqual(x.ok,cap==ok.work_units)
        # Valid independent old result under same requested geometry/roles is
        # not reusable after source revision or different scope.
        z=w.revise(retract=(w.facts[0].key,),add=(replace(w.facts[0],source='changed'),));q=replace(i,generation=z.version,scope_version=z.scope_versions[i.context]);self.assertFalse(verify_compact_intake(self.b,z,q,r,budget=1000000).ok)
    def test_exact_local_component_fail_closed_and_bounds(self):
        c=self.c;b=self.b
        class Spoof(c.Fact):
            def __getattribute__(self,name):
                if name=='source':return 'fake'
                return super().__getattribute__(name)
        class RoleSpoof(c.Role):
            def __getattribute__(self,name):
                if name=='functional':return False
                return super().__getattribute__(name)
        for row,role in ((Spoof('f','s','a','r','b','g'),c.Role('r','N','N',True)),(c.Fact('f','s','a','r','b','g'),RoleSpoof('r','N','N',True))):
            w=c.Map({'a':'N','b':'N'},(role,),(row,));i=PatternIntent('caller',w.version,'s',w.scope_versions['s'],(PatternVariable('x','N',('a',)),PatternVariable('y','N',('b',))),(PatternAtom('x','r','y'),));q=TreewidthIntent(i,('x','y'))
            z=read_treewidth_count(b,w,q,budget=10000,slot_intake='compact_depth_one');self.assertEqual(z.status,'refused');self.assertFalse(z.current_edges)
        w,i=fixture(c,984,5,'triangle')
        for lim in (PatternBudget(max_rows=0),PatternBudget(max_slots=0),PatternBudget(max_nodes=0),PatternBudget(max_rows_per_slot=0)):
            with self.assertRaises(_Limit):_slots_compact(b,w,i,lim,_Meter(1000000))
        with self.assertRaises(ValueError):read_treewidth_count(b,w,TreewidthIntent(i,tuple(v.name for v in i.variables)),budget=10000,slot_intake='unsupported')
        # Exact shape rejects subclass receipt even if same visible fields.
        class P(PatternIntent):pass
        malformed=P(**vars(i))
        with self.assertRaises(_Invalid):_slots_compact(b,w,malformed,PatternBudget(),_Meter(1000000))

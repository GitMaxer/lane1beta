"""Actual same-hash malformed components through public direct/flat routes."""
import os,unittest
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,direct_hkb_read,DirectBudget
from .cognitive_menu import dispatch,RelationIntent,ObservationIntent,LogicalReuseIntent,Query,FactOnlyQuery
from .cognitive_types import ObservedSufficientTask,OBSERVED_SUFFICIENT_OBJECTIVE
from .fast_menu import dispatch as fast_dispatch
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .logical_orchestration import LogicalTask
from .observed_sufficient import read_observed_sufficient
from .fact_dispatch import read_fact_only,verify_fact_only,verify_fact_only_raw
from .path_extraction import PathPlan,PathSpec,extract_path_view
from .linear_path_extraction import extract_linear_view
from .path_plan_verify import verify_path_plan
from .extraction import ExtractionBudget
from .benchmark_u16_local_scale import LocalProbe

def fixture(c,kind,multiple=False):
    reads=[]
    class SourceSpoof(c.Fact):
        def __getattribute__(self,name):
            if name=='source':reads.append(name);return 'spoofed-distinct'
            return super().__getattribute__(name)
    class ObjectSpoof(c.Fact):
        def __getattribute__(self,name):
            if name=='obj':reads.append(name);return 'c'
            return super().__getattribute__(name)
    class RoleSpoof(c.Role):
        def __getattribute__(self,name):
            if name=='functional':reads.append(name);return False
            return super().__getattribute__(name)
    if kind=='source':
        w=c.Map({'a':'N','b':'N'},(c.Role('h','N','N'),c.Role('p','N','N')),(SourceSpoof('h','ctx','a','h','b','same'),c.Fact('p','ctx','a','p','b','same')))
        path=('p',);affected='h'
    elif kind=='object':
        w=c.Map({x:'N' for x in 'abc'},(c.Role('h','N','N'),c.Role('p','N','N')),(ObjectSpoof('p','ctx','a','p','b','g'),))
        path=('p',);affected='p'
    else:
        w=c.Map({x:'N' for x in 'abcd'},(c.Role('h','N','N'),RoleSpoof('p','N','N',True),c.Role('q','N','N')),(c.Fact('p1','ctx','a','p','b','g1'),c.Fact('p2','ctx','a','p','c','g2'),c.Fact('q1','ctx','b','q','d','g3'),c.Fact('q2','ctx','c','q','d','g4')))
        path=('p','q');affected='p'
    laws=(c.Law('l1',path,'h'),)+( (c.Law('l2',path,'h'),) if multiple else ())
    reads.clear();return w,laws,affected,reads

def public_arms(b,w,laws,affected):
    p=caller_catalog_pin(b,w,laws,owner='owner',context='ctx')[0];q=Query('a','h');task=LogicalTask(p,laws,q)
    yield RelationIntent('owner',w.version,'ctx',q,laws,False,'hkb_visible')
    yield RelationIntent('owner',w.version,'ctx',q,laws,True,'strict_path')
    yield task;yield LogicalReuseIntent(task)
    yield ObservedSufficientTask(p,laws,q,OBSERVED_SUFFICIENT_OBJECTIVE)
    yield RelationIntent('owner',w.version,'ctx',Query('a',affected))
    p=caller_catalog_pin(b,w,(),owner='owner',context='ctx')[0];cat=issue_law_catalog(b,w,(),p).catalog
    yield ObservationIntent(p,cat,FactOnlyQuery('a',affected,'observed_fact_only'))
    yield ObservationIntent(p,cat,FactOnlyQuery('a',affected,'observed_fact_only'),True,())

def no_positive(r):
    assert not(r.execution_permitted or r.independently_certified)
    z=r.result
    if z is None:return
    assert r.status not in ('hkb_supported','hkb_inferred','hkb_dependent_match','derived','fact','conditional_derived','observed_slot_observed','observed_sufficient')
    assert not getattr(z,'primary_qualified',False)
    assert not getattr(z,'conditional_qualified',False)
    if hasattr(z,'answer'):assert z.answer is None
    if hasattr(z,'observations') and type(z).__name__=='QualifiedFactRead':assert not z.observations
    if hasattr(z,'values'):assert not z.values
    if type(z).__name__=='PathRead':assert z.result is None

class TestDirectFlatLocalComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE') or os.environ.get('GOA_HKB_CORE_PATH')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_public_same_hash_source_object_role(self):
        for kind in ('source','object','role'):
            for multiple in (False,True):
                w,laws,affected,reads=fixture(self.c,kind,multiple);canon=self.c.Map.load(w.dump())
                self.assertEqual((w.version,w.scope_versions),(canon.version,canon.scope_versions))
                arms=tuple(public_arms(self.b,w,laws,affected));plain=tuple(public_arms(self.b,canon,laws,affected))
                for i,j in zip(arms,plain):
                    for cap in (0,1,16,64,256,100000):
                        r=dispatch(w,i,budget=cap,hkb_binding=self.b)
                        self.assertLessEqual(r.charged,r.effective_budget);no_positive(r)
                        self.assertEqual(r,fast_dispatch(w,i,budget=cap,hkb_binding=self.b))
                    r=dispatch(w,i,budget=100000,hkb_binding=self.b)
                    self.assertIn(r.status,('refused','unqualified','conditional_unqualified','unresolved'))
                    p=dispatch(canon,j,budget=100000,hkb_binding=self.b)
                    self.assertFalse(p.status=='unqualified',(kind,type(j).__name__,p.reason))
                    self.assertEqual(p,fast_dispatch(canon,j,budget=100000,hkb_binding=self.b))
                self.assertEqual(reads,[])
    def test_current_replay_and_path_extractor_fail_closed(self):
        for kind in ('source','object','role'):
            w,laws,affected,reads=fixture(self.c,kind);canon=self.c.Map.load(w.dump())
            p=caller_catalog_pin(self.b,w,(),owner='owner',context='ctx')[0]
            cat=issue_law_catalog(self.b,w,(),p).catalog
            plaincat=issue_law_catalog(self.b,canon,(),p).catalog
            q=FactOnlyQuery('a',affected,'observed_fact_only');positive=read_fact_only(plaincat,canon,p,q)
            self.assertTrue(positive.complete_observation_slot)
            self.assertFalse(read_fact_only(cat,w,p,q).complete_observation_slot)
            self.assertFalse(verify_fact_only(cat,w,p,q,positive).ok)
            self.assertFalse(verify_fact_only_raw(self.b,w,(),p,q,positive).ok)
            path=PathPlan('owner',w.version,'ctx','a','h',tuple(PathSpec.from_hkb(l) for l in laws),w.scope_versions['ctx'])
            limits=ExtractionBudget(max_work_units=1000,max_candidates=0,max_seeds=1,max_roles=8,max_rows=32,max_edges=32,max_nodes=32)
            for fn in (extract_path_view,extract_linear_view):
                valid=fn(canon,path,limits,owner='owner')
                self.assertTrue(valid.complete)
                replay=verify_path_plan(w,path,valid,limits,owner='owner',expected_plan_digest=path.digest,expected_laws=laws)
                self.assertFalse(replay.ok)
                x=fn(w,path,limits,owner='owner');self.assertFalse(x.complete);self.assertFalse(x.view.edges or x.view.slots or x.view.seeds)
                self.assertLessEqual(x.work_units,1000)
            self.assertEqual(reads,[])
    def test_observed_sufficient_exact_controls_reject_exposed_head(self):
        w,laws,_,reads=fixture(self.c,'source')
        p=caller_catalog_pin(self.b,w,laws,owner='owner',context='ctx')[0]
        task=ObservedSufficientTask(p,laws,Query('a','h'),OBSERVED_SUFFICIENT_OBJECTIVE)
        for mode in ('slot','view','legacy','catalog'):
            r=read_observed_sufficient(self.b,w,task,owner='owner',budget=100000,mode=mode)
            self.assertEqual(r.status,'unqualified');self.assertFalse(r.conditional_attempted or r.conditional_qualified)
            self.assertIsNone(r.observation);self.assertEqual(r.values,())
        self.assertEqual(reads,[])
    def test_direct_capture_attempt_charged_and_discarded(self):
        w,laws,_,reads=fixture(self.c,'source')
        with LocalProbe(w,self.c) as probe:
            r=direct_hkb_read(self.b,w,laws,'ctx','a',DirectBudget(max_visible_units=1000),owner='owner',generation=w.version,expected_scope_version=w.scope_versions['ctx'])
        self.assertEqual(r.status,'refused');self.assertEqual(r.reason,'nonexact_HKB_Fact_type');self.assertIsNone(r.answer)
        self.assertFalse(r.observations or r.slots);self.assertEqual(reads,[])
        # First ordinary premise row validated, second malformed head row
        # rejected before _edge but charged as attempted capture.
        self.assertEqual(probe.calls['edge_validation'],1);self.assertEqual(r.cost.capture_rows_checked,2)
        self.assertEqual(probe.calls['lookup'],2);self.assertEqual(probe.summary()['global_fact_loads'],0)
        self.assertEqual(probe.summary()['global_mapping_non_get_calls'],0)
        for cap in range(r.cost.visible_units+1):
            t=direct_hkb_read(self.b,w,laws,'ctx','a',DirectBudget(max_visible_units=cap),owner='owner',generation=w.version,expected_scope_version=w.scope_versions['ctx'])
            self.assertLessEqual(t.cost.visible_units,cap);self.assertIsNone(t.answer)
if __name__=='__main__':unittest.main()

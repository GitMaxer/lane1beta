"""Actual GOA facades + independent numeric tests. No physical event/tick."""
import os,sys,importlib.util
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import unittest
from .library import *
from .precision import Interval,NumericRank,interval_rank,verify_dot_rank
from .transport import Correspondence
from .intent import PartialIntent,ALL_REQ

def _test_explicit_intent_ambiguity_and_protection():
    d=dispatch(PartialIntent(family="pattern",available=ALL_REQ));assert d.status=="clarify"
    d=dispatch(PartialIntent(tag="count",family="pattern",available=ALL_REQ));assert d.status=="qualified" and d.payload.task=="count"
    d=dispatch(PartialIntent(tag="count",output="all",available=ALL_REQ));assert d.status=="refused"

def _test_numeric_precision_near_tie_and_verification():
    q=np.array([1.,1.]);k=np.array([[1.,0.],[1.,1e-8]])
    c=NumericDotCall(q,k,("a","b"),"case",NumericBudget(10000),"adaptive",NumericBudget(10000))
    r=dispatch(c);assert r.status=="unique_numeric_candidate" and r.payload.winner=="b" and r.payload.fp64_scores==2
    assert not r.execution_permitted and not r.source_authority
    assert dispatch(replace(c,budget=NumericBudget(1))).status=="deferred_precision_budget" or dispatch(replace(c,budget=NumericBudget(1))).status=="unqualified"
    tie=dispatch(replace(c,keys=np.array([[1.,0.],[1.,0.]])));assert tie.status=="ambiguous_numeric_candidates" and tie.payload.winner is None
    bad=replace(r.payload,winner="a");assert not verify_dot_rank(q,k,("a","b"),bad,request_pin="case",budget=NumericBudget(10000)).ok
    bad=replace(r.payload,intervals=(Interval("a",float("nan"),1.,"fp64"),));assert not verify_dot_rank(q,k,("a","b"),bad,request_pin="case",budget=NumericBudget(10000)).ok

def _test_precision_random_reference_and_subnormal_fallback():
    rng=np.random.default_rng(77)
    for d in (4,16,64):
        q=rng.normal(size=d);k=rng.normal(size=(8,d));ids=tuple(map(str,range(8)))
        r=dispatch(NumericDotCall(q,k,ids,"x",NumericBudget(100000),"adaptive",NumericBudget(100000)))
        assert r.status=="unique_numeric_candidate"and r.payload.winner==ids[int(np.argmax(k@q))]
    q=np.array([1e-45,1.]);k=np.array([[1.,0.],[0.,1.]])
    r=dispatch(NumericDotCall(q,k,("a","b"),"small",NumericBudget(10000),"adaptive",NumericBudget(10000)))
    assert r.status=="unique_numeric_candidate"and r.payload.winner=="b"and r.payload.fp64_scores==2

def _test_conditional_transport_bound_and_independent_witness():
    rng=np.random.default_rng(11);d=4;R=np.linalg.qr(rng.normal(size=(d,d)))[0]
    x=np.eye(d)[:2];y=x@R;q=np.array([.6,.8,0.,0.]);k=np.stack([q@R,-q@R])
    # Explicit model error accounts for rounded fixture construction, not a real source.
    rows=tuple(Correspondence(str(i),tuple(map(float,a)),tuple(map(float,b)),1e-12,"s"+str(i),"t"+str(i))for i,(a,b)in enumerate(zip(x,y)))
    c=ConditionalTransportCall(rows,q,k,("a","b"),"transport",NumericBudget(100000),2,NumericBudget(100000))
    r=dispatch(c);assert r.status=="conditional_unique_numeric_candidate"and r.payload.winner=="a"
    assert all(v.lower<=float(t)<=v.upper for v,t in zip(r.payload.intervals,k@(q@R),strict=True))
    assert dispatch(replace(c,max_witnesses=1)).status=="deferred_witness_budget"
    assert dispatch(replace(c,budget=NumericBudget(1))).status=="deferred_numeric_budget"
    assert not verify_transport(rows,q,k,("a","b"),replace(r.payload,winner="b"),request_pin="transport",budget=NumericBudget(100000))[0]

def actual_hkb():
    path=os.environ.get("GOA_HKB_CORE_PATH")
    if not path:raise unittest.SkipTest("actual pinned Ultimate core path required")
    name="goa_operator_actual_hkb";spec=importlib.util.spec_from_file_location(name,path);h=importlib.util.module_from_spec(spec);sys.modules[name]=h;spec.loader.exec_module(h)
    from ..goa_yellow.hkb_direct import bind_hkb_read
    return h,bind_hkb_read(h.read)

def structural_fixture(actual_hkb,observed=True):
    from ..goa_yellow.canonical_map_admission import issue_canonical_map_lease,CanonicalAdmissionBudget
    from ..goa_yellow.cognitive_types import RelationIntent,ObservedSufficientTask,OBSERVED_SUFFICIENT_OBJECTIVE
    from ..goa_yellow.proofs import Query
    from ..goa_yellow.law_catalog import caller_catalog_pin
    h,b=actual_hkb;roles=(h.Role("r","T","T"),h.Role("head","T","T"))
    facts=(h.Fact("one","ctx","a","r","b","src"),)+( (h.Fact("two","ctx","a","head","b","src2"),)if observed else ())
    w=h.Map({"a":"T","b":"T"},roles,facts);owner="owner"
    l=issue_canonical_map_lease(b,w,owner=owner,generation=w.version,limits=CanonicalAdmissionBudget());assert l.status=="issued"
    laws=(h.Law("copy",("r",),"head"),);p,_=caller_catalog_pin(b,w,laws,owner=owner,context="ctx")
    i=ObservedSufficientTask(p,laws,Query("a","head"),OBSERVED_SUFFICIENT_OBJECTIVE)
    c=StructuralCall("observed_sufficient",b,w,l.lease,i,owner,w.version,"ctx",w.scope_versions["ctx"],"case",10000)
    direct=replace(c,semantic="lookup",intent=RelationIntent(owner,w.version,"ctx",Query("a","r")))
    return c,direct

def _test_actual_yellow_direct_and_explicit_fallback(actual_hkb):
    for observed in (True,False):
        c,d=structural_fixture(actual_hkb,observed);before=c.world.dump()
        r=dispatch(d);assert r.payload.lease_verified and r.status=="fact"
        x=dispatch(c);assert x.payload.lease_verified and x.status==("observed_sufficient"if observed else"conditional_derived")
        assert c.world.dump()==before and not x.execution_permitted
        assert dispatch(replace(c,semantic="lookup")).status=="refused"
        stale=c.world.revise(add=(actual_hkb[0].Fact("revision","ctx","b","r","a","src"),))
        assert dispatch(replace(c,world=stale)).payload is None
        assert dispatch(replace(c,budget=1)).payload is None

def _test_actual_yellow_factorized_count(actual_hkb):
    from ..goa_yellow.canonical_map_admission import issue_canonical_map_lease,CanonicalAdmissionBudget
    from ..goa_yellow.observed_conjunctive import PatternIntent,PatternVariable,PatternAtom
    from ..goa_yellow.observed_factorized import FactorizedIntent,FactorizedBudget
    from ..goa_yellow.cognitive_menu import ObservedFactorizedIntent
    h,b=actual_hkb
    w=h.Map({"a":"A","b":"B","c":"C"},(h.Role("ab","A","B",False),h.Role("bc","B","C",False)),(h.Fact("f","ctx","a","ab","b","s"),h.Fact("g","ctx","b","bc","c","s")))
    p=PatternIntent("owner",w.version,"ctx",w.scope_versions["ctx"],(PatternVariable("a","A",("a",)),PatternVariable("b","B",("b",)),PatternVariable("c","C",("c",))),(PatternAtom("a","ab","b"),PatternAtom("b","bc","c")))
    l=issue_canonical_map_lease(b,w,owner="owner",generation=w.version,limits=CanonicalAdmissionBudget());assert l.status=="issued"
    i=ObservedFactorizedIntent(FactorizedIntent(p,("b",)),method="separator_adaptive",qualification="support_keys")
    c=StructuralCall("count",b,w,l.lease,i,"owner",w.version,"ctx",w.scope_versions["ctx"],"case",100000)
    r=dispatch(c);assert r.payload.evidence.result.pattern_count==1 and r.payload.evidence.result.count_independently_verified
    assert dispatch(replace(c,semantic="all")).status=="refused"

def geometry_fixture(curv=(0.,1.,-.5)):
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event
    from ..goa_orange_geometry.geometry import ProductChart
    from ..goa_unified.orange_nkb_candidate import OrangeNKBGeometry
    o=NativeKnowledgeCore(1,capacity=4);rng=np.random.default_rng(1)
    codes=[]
    for i,name in enumerate(("a","b")):
        h=HarmonicCode.from_fields(o.layout,[rng.normal(size=n)for n in o.layout.roles]);codes.append(h)
        a=o.plan(h,(1.,),(0.,),(0.,)*4,1);assert o.acquire(name,h,a,Event(h.fingerprint,i+1,0,1,1,1.,True,"test-fixture"))
    g=OrangeNKBGeometry(o,scope="test",context="ctx",chart_id="C",chart=ProductChart(o.layout.roles,curv));s=g.capture()
    p=GeometryPin(s.scope,s.context,s.chart_id,s.owner_revision,s.owner_sha,"case")
    return o,g,s,p,codes

def _test_actual_orange_rank_transport_caps_and_pin():
    from ..goa_orange_integration.transport import Transport
    from ..goa_orange_geometry.geometry import ProductChart
    o,g,s,p,codes=geometry_fixture((0.,0.,0.));before=o.fingerprint()
    r=dispatch(GeometryRankCall(g,s,codes[0],p,GeometryBudget(4,100000),limit=2));assert r.status=="geometry_candidates_only"and r.payload.candidates[0].page.key=="a"
    c=GeometryRankCall(g,s,codes[0],p,GeometryBudget(1,100000),limit=2);assert dispatch(c).status=="deferred"
    assert dispatch(replace(c,budget=GeometryBudget(4,1))).status=="deferred"
    assert dispatch(replace(c,budget=GeometryBudget(4,100000),pin=replace(p,context="other"))).status=="refused"
    t=Transport("test","ctx","C","D",np.eye(64),np.zeros(64),g.source_pins(s))
    x=dispatch(GeometryTransportCall(g,s,p,"a",t,ProductChart(o.layout.roles,(0.,0.,0.)),GeometryBudget(4,100000)))
    assert x.status=="unqualified_flat_transport_candidate"and not x.source_authority
    assert o.fingerprint()==before
    new=g.capture();assert dispatch(GeometryRankCall(g,s,codes[0],p,GeometryBudget(4,100000))).status=="refused"

def _test_actual_native_read_and_cross_authority_refusal(actual_hkb):
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,ROLES
    from ziwago.memory.native_knowledge_coordinates import CoordinateView
    from ziwago.memory.native_goa_read import NativeGOARead,IdentityReadProvider
    class Owner:pass
    o=Owner();o.chemistry=SimpleNamespace(tick=12,phase="awake",zone_atp=np.ones(2,dtype=np.float32),zone_ado=np.zeros(2,dtype=np.float32),s=SimpleNamespace(ach=.4,ne=.8,da=.3,ht=.6));o.moe_cortex=SimpleNamespace(n_columns=2,global_clock_tick=12,_last_col_spikes={0:np.array([0,1]),1:np.array([0,0])})
    bank=NativeKnowledgeCore(2);rng=np.random.default_rng(9)
    for i,key in enumerate(("a","b","c")):
        h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n)for n in bank.layout.roles])
        a=bank.plan(h,[1.,1.],[0.,0.],[.5]*4,2);assert bank.acquire(key,h,a,Event(h.fingerprint,i+1,0,1,1,.9,True))
    v=CoordinateView(o,bank);sel=tuple(v.address(k,r)for k,r in zip(("a","b","c"),ROLES,strict=True));l=v.compose(*sel);reader=NativeGOARead(o,bank,v);provider=IdentityReadProvider()
    before=bank.fingerprint();c=NativeReadCall(reader,l,sel,provider,dict.fromkeys(ROLES,1.),2,"case")
    r=dispatch(c);assert r.status=="candidate"and not r.physical_authority and reader.current(r.payload,lease=l,selected=sel,provider=provider)
    assert bank.fingerprint()==before and o.chemistry.tick==12
    assert dispatch(replace(c,selected=tuple(reversed(sel)))).status=="refused"
    sc,_=structural_fixture(actual_hkb);_,g,s,p,codes=geometry_fixture()
    gc=GeometryRankCall(g,s,codes[0],p,GeometryBudget(4,100000),limit=2)
    joint=dispatch(IndependentReadPair(sc,gc));assert joint.status=="separate_results_only"and len(joint.children)==2 and not joint.source_authority
    assert dispatch(IndependentReadPair(sc,gc,True)).status=="refused"

def _test_actual_qualified_native_crosswalk():
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout,ROLES,Event
    from ziwago.memory.native_knowledge_coordinates import CoordinateView
    from ziwago.memory.native_goa_read import NativeGOARead,IdentityReadProvider
    from ..hkb.bound_world import world
    from ..hkb.contract import Query as HKBQuery
    from ..hkb.superposition import Memory,address
    from ..yellow.y427.authority import QualifiedPacket
    try:from ..nkb2_coordinate.receiver import carrier
    except ModuleNotFoundError as ex:raise unittest.SkipTest(f"optional native crosswalk dependency: {ex.name}")
    from ..goa_native_read.fact_crosswalk import QualifiedFactGOA,SourcePageBinding
    w=world(14431,n=3);memory=Memory.acquire(w.body,("sense",),width=256,seed=1749)
    class Owner:pass
    o=Owner();o.chemistry=SimpleNamespace(tick=12,phase="awake",zone_atp=np.ones(2,dtype=np.float32),zone_ado=np.zeros(2,dtype=np.float32),s=SimpleNamespace(ach=.4,ne=.8,da=.3,ht=.6));o.moe_cortex=SimpleNamespace(n_columns=2,global_clock_tick=12,_last_col_spikes={0:np.array([0,1]),1:np.array([0,0])})
    b=NativeKnowledgeCore(2,Layout(width=256));keys=tuple(address(HKBQuery.parse(w.queries[k]))for k in sorted(w.queries));packets=tuple(QualifiedPacket.issue(memory,k)for k in keys)
    for i,p in enumerate(packets):
        h,_=carrier(memory,p.address,b.layout);a=b.plan(h,[1.,1.],[0.,0.],[.5]*4,2)
        assert b.acquire("page-"+str(i),h,a,Event(h.fingerprint,i+1,i%2,1,1,.9,True))
    v=CoordinateView(o,b);selected=tuple(v.address("page-"+str(i),r)for i,r in enumerate(ROLES));l=v.compose(*selected)
    reader=NativeGOARead(o,b,v);bindings=tuple(SourcePageBinding(a,p.address,p.packet.source_pin,p.packet.h_sha,p.owner)for a,p in zip(selected,packets,strict=True))
    bridge=QualifiedFactGOA(reader,memory,bindings);provider=IdentityReadProvider();before=b.fingerprint();source=w.body.dumps()
    c=QualifiedNativeReadCall(bridge,l,selected,packets,provider,dict.fromkeys(ROLES,1.),2,"case")
    r=dispatch(c);assert r.status=="candidate"and len(r.payload.facts)==3 and not r.source_authority
    assert b.fingerprint()==before and w.body.dumps()==source and o.chemistry.tick==12
    assert dispatch(replace(c,packets=(packets[1],packets[1],packets[2]))).status=="refused"
    w.body.revoke(w.receipts[packets[0].address[5]][0]);assert dispatch(c).status=="refused"

class OperatorLibraryTests(unittest.TestCase):
    def test_actual_qualified_native_crosswalk(self):_test_actual_qualified_native_crosswalk()
    def test_explicit_intent_ambiguity_and_protection(self):_test_explicit_intent_ambiguity_and_protection()
    def test_numeric_precision_near_tie_and_verification(self):_test_numeric_precision_near_tie_and_verification()
    def test_precision_random_reference_and_subnormal_fallback(self):_test_precision_random_reference_and_subnormal_fallback()
    def test_conditional_transport_bound_and_independent_witness(self):_test_conditional_transport_bound_and_independent_witness()
    def test_actual_yellow_direct_and_explicit_fallback(self):_test_actual_yellow_direct_and_explicit_fallback(actual_hkb())
    def test_actual_yellow_factorized_count(self):_test_actual_yellow_factorized_count(actual_hkb())
    def test_actual_orange_rank_transport_caps_and_pin(self):_test_actual_orange_rank_transport_caps_and_pin()
    def test_actual_native_read_and_cross_authority_refusal(self):_test_actual_native_read_and_cross_authority_refusal(actual_hkb())

if __name__=="__main__":unittest.main()

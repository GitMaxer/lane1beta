"""Actual typed HKB pair-oracle equivalence, compact audit and pins."""
from dataclasses import replace
from itertools import combinations
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import CompatibilityGraph
    from .grouped_fact_masks import *
except ImportError:
    from operators import CompatibilityGraph
    from grouped_fact_masks import *


def load_actual():
    try:
        from .fact_compatibility import classify_fact_pairs
        from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
    except (ImportError,ValueError):
        parent=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
        if not parent:raise unittest.SkipTest("current FactGraph package required")
        sys.path.insert(0,parent)
        from test_pkg.fact_compatibility import classify_fact_pairs
        from test_pkg.extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
    path=os.environ.get("GOA_HKB_CORE_PATH")
    if not path:raise unittest.SkipTest("pinned actual HKB core required")
    spec=importlib.util.spec_from_file_location("goa_grouped_actual_hkb",path)
    hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
    spec.loader.exec_module(hkb)
    return hkb,classify_fact_pairs,GraphRequest,ExtractionBudget,extract_view,verify_current_view


def make_universe(h):
    entities={"x":"T","y":"T","z":"T","b":"B"}
    roles=(h.Role("r","T","T",True),h.Role("rel","T","T",False),
           h.Role("toB","T","B",False),h.Role("fromB","B","T",False))
    facts=tuple(h.Fact(k,"C",s,p,o,src) for k,s,p,o,src in (
          ("a","x","r","y","s1"),("b","x","r","y","s2"),
          ("c","x","r","z","s1"),("d","x","rel","z","s1"),
          ("e","y","rel","x","s1"),("f","x","rel","x","s1"),
          ("g","x","toB","b","s1"),("h","b","fromB","y","s1"),
          ("i","x","r","x","s1")))
    return entities,roles,facts


def compare(world,keys,oracle,*,explain_all=False,cutoff=False):
    version=world.version;sv=world.scope_versions["C"]
    kwargs=dict(owner="owner",generation=version,scope="C",scope_version=sv)
    keys=tuple(keys)
    old=oracle(world,scope="C",version=version,scope_version=sv,keys=keys,
               budget=len(keys)+len(keys)*(len(keys)-1)//2)
    assert old.complete
    expected=CompatibilityGraph.from_edges(old.ids,old.compatible,old.forbidden)
    r=grouped_fact_graph(world,keys=keys,budget=10**9,**kwargs)
    assert r.ok and not r.certificate.closed_view_checked
    assert (r.graph.ids,r.graph.rows,r.graph.forbidden)==(expected.ids,expected.rows,expected.forbidden)
    audit=verify_group_certificate(world,r,owner="owner",budget=10**9)
    assert audit.ok
    if explain_all:
        for p in old.pair_receipts:
            explanation=explain_grouped_pair(world,r,p.left,p.right,owner="owner",budget=10000)
            assert explanation.status=="explained" and explanation.relation==p.relation,(p,explanation)
    elif old.pair_receipts:
        for p in (old.pair_receipts[0],old.pair_receipts[-1]):
            explanation=explain_grouped_pair(world,r,p.right,p.left,owner="owner",budget=10000)
            assert explanation.status=="explained" and explanation.relation==p.relation
    if cutoff:
        exact=grouped_fact_graph(world,keys=keys,budget=r.work,**kwargs)
        assert exact.ok and exact.work==r.work
        under=grouped_fact_graph(world,keys=keys,budget=r.work-1,**kwargs)
        assert under.status=="budget_exhausted" and not under.ok and under.graph is None and under.certificate is None
        assert under.work<=under.budget
        assert grouped_fact_graph(world,keys=keys,budget=0,**kwargs).status=="budget_exhausted"
        exact_audit=verify_group_certificate(world,r,owner="owner",budget=audit.work)
        assert exact_audit.ok and exact_audit.work==audit.work
        under_audit=verify_group_certificate(world,r,owner="owner",budget=audit.work-1)
        assert under_audit.status=="budget_exhausted" and not under_audit.ok
        if old.pair_receipts:
            p=old.pair_receipts[0]
            x=explain_grouped_pair(world,r,p.left,p.right,owner="owner",budget=10000)
            assert explain_grouped_pair(world,r,p.left,p.right,owner="owner",budget=x.work).status=="explained"
            assert explain_grouped_pair(world,r,p.left,p.right,owner="owner",budget=x.work-1).status=="budget_exhausted"
    assert world.version==version
    return r,old


class TestGroupedFactMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h,cls.oracle,cls.Request,cls.Budget,cls.extract,cls.verify=load_actual()
        # Functions assigned to class are descriptors; static references.
        cls.oracle=staticmethod(cls.oracle);cls.extract=staticmethod(cls.extract);cls.verify=staticmethod(cls.verify)

    def test_exhaustive_authored_actual_maps(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(f for i,f in enumerate(facts) if mask>>i&1)
            world=self.h.Map(entities,roles,obs)
            compare(world,(x.key for x in reversed(obs)),self.oracle,explain_all=True)

    def test_random_actual_maps_and_cutoffs(self):
        rng=random.Random(920272502);entities,roles,facts=make_universe(self.h)
        for n in (1,4,8,16,32):
            for _ in range(4):
                obs=[]
                for i in range(n):
                    role=rng.choice(roles)
                    subj=rng.choice([x for x,t in entities.items() if t==role.domain])
                    obj=rng.choice([x for x,t in entities.items() if t==role.target])
                    obs.append(self.h.Fact(f"r{i}","C",subj,role.name,obj,f"s{rng.randrange(4)}"))
                world=self.h.Map(entities,roles,tuple(obs))
                keys=[x.key for x in obs];rng.shuffle(keys)
                compare(world,keys,self.oracle,explain_all=n<=8,cutoff=True)

    def test_lookup_only_no_global_enumeration(self):
        entities,roles,facts=make_universe(self.h);world=self.h.Map(entities,roles,facts)
        class Lookup:
            def __init__(self,data):self._data=data
            def get(self,key,default=None):return self._data.get(key,default)
            def __iter__(self):raise AssertionError("global iteration")
            def items(self):raise AssertionError("global enumeration")
            def values(self):raise AssertionError("global enumeration")
        class Guarded:
            version=world.version
            records=Lookup(world.records);schema=Lookup(world.schema)
            entities=Lookup(world.entities);scope_versions=Lookup(world.scope_versions)
        r=grouped_fact_graph(Guarded(),keys=tuple(f.key for f in facts),owner="owner",
                            generation=world.version,scope="C",scope_version=world.scope_versions["C"],budget=100000)
        assert r.ok and verify_group_certificate(Guarded(),r,owner="owner",budget=100000).ok

    def test_tamper_and_current_pins(self):
        entities,roles,facts=make_universe(self.h)
        foreign=self.h.Fact("foreign","other","x","r","y","s1")
        world=self.h.Map(entities,roles,facts+(foreign,))
        r,old=compare(world,[f.key for f in facts],self.oracle)
        kwargs=dict(owner="owner",generation=world.version,scope="C",scope_version=world.scope_versions["C"])
        for bad in (("a","a"),("a","foreign"),("a","missing")):
            assert grouped_fact_graph(world,keys=bad,budget=100000,**kwargs).status=="refused"
        assert grouped_fact_graph(world,keys=("a",),budget=100000,**{**kwargs,"generation":"stale"}).status=="refused"
        assert verify_group_certificate(world,r,owner="wrong",budget=100000).status=="refused"
        assert explain_grouped_pair(world,r,"a","b",owner="wrong",budget=100000).status=="refused"
        assert explain_grouped_pair(world,r,"a","foreign",owner="owner",budget=100000).status=="refused"
        changed=world.revise(retract=("c",))
        assert verify_group_certificate(changed,r,owner="owner",budget=100000).status=="refused"
        assert explain_grouped_pair(changed,r,"a","b",owner="owner",budget=100000).status=="refused"
        cert=r.certificate
        for bad in (
            replace(cert,propositions=cert.propositions[:-1]),
            replace(cert,functional_slots=()),
            replace(cert,source_subjects=()),
            replace(cert,typed_joins=()),
            replace(cert,ids=cert.ids[:-1]),
            replace(cert,owner="wrong"),replace(cert,scope="other")):
            assert verify_group_certificate(world,replace(r,certificate=bad),owner="owner",budget=100000).status=="refused"
        # Change one actual positive edge symmetrically, still valid graph.
        i=r.graph.ids.index("a");j=r.graph.ids.index("b")
        rows=list(r.graph.rows);rows[i]&=~(1<<j);rows[j]&=~(1<<i)
        wrong=CompatibilityGraph(r.graph.ids,tuple(rows),r.graph.forbidden)
        tamper=replace(r,graph=wrong)
        assert verify_group_certificate(world,tamper,owner="owner",budget=100000).status=="refused"
        assert explain_grouped_pair(world,tamper,"a","b",owner="owner",budget=100000).status=="refused"
        class BadType:
            version=world.version;records=world.records;schema=world.schema
            entities={**world.entities,"x":"B"};scope_versions=world.scope_versions
        assert grouped_fact_graph(BadType(),keys=("a",),budget=100000,**kwargs).status=="refused"

    def test_qualified_current_view(self):
        entities,roles,facts=make_universe(self.h);world=self.h.Map(entities,roles,facts)
        req=self.Request("owner",world.version,"C",("r","rel","toB","fromB"),2,
                         subjects=("x",),expected_scope_version=world.scope_versions["C"])
        eb=self.Budget(max_work_units=100000,max_edges=64,max_nodes=64,max_lookups=128,max_rows=128)
        view=self.extract(world,req,eb,owner="owner")
        assert view.complete
        if __package__:
            call=lambda view,budget:qualified_grouped_fact_graph(world,view,eb,owner="owner",budget=budget)
        else:
            from grouped_fact_masks import _qualified_view_build
            call=lambda view,budget:_qualified_view_build(world,view,eb,"owner",budget,self.verify)
        result,verification=call(view,100000)
        assert verification.ok and result.ok and result.certificate.closed_view_checked
        assert verify_group_certificate(world,result,owner="owner",budget=100000).ok
        exact,_=call(view,result.work)
        assert exact.ok and exact.work==result.work
        cutoff,_=call(view,result.work-1)
        assert cutoff.status=="budget_exhausted" and not cutoff.ok
        for bad in (replace(view,complete=False),replace(view,edges=view.edges[:-1])):
            refused,_=call(bad,100000)
            assert refused.status=="refused" and not refused.ok


if __name__=="__main__":
    unittest.main()

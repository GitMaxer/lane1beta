"""Trusted current-view reuse, shape-only bound and exact pair parity."""
from dataclasses import replace
import random
import unittest

try:
    from .view_representation_selector import shape_gate_for,select_verified_view_representation
    from .test_grouped_fact_masks import load_actual,make_universe
    from .constructor_selector import build_selected_from_explicit_pairs
except ImportError:
    from view_representation_selector import shape_gate_for,select_verified_view_representation,_verified_view_select
    from test_grouped_fact_masks import load_actual,make_universe
    from constructor_selector import build_selected_from_explicit_pairs


class TestViewRepresentationSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,oracle,Request,Budget,extract,verify=load_actual()
        cls.h=h;cls.oracle=staticmethod(oracle);cls.Request=Request;cls.Budget=Budget
        cls.extract=staticmethod(extract);cls.verify=staticmethod(verify)

    def call(self,world,view,eb,total):
        if __package__:
            return select_verified_view_representation(world,view,eb,owner="owner",total_budget=total)
        return _verified_view_select(world,view,eb,"owner",total,self.verify)

    def view(self,world):
        keys=[f for f in world.facts if f.scope=="C"]
        subjects=tuple(sorted({f.subject for f in keys}))
        roles=tuple(r.name for r in world.roles)
        req=self.Request("owner",world.version,"C",roles,1,subjects=subjects,
                         expected_scope_version=world.scope_versions["C"])
        n=len(keys)
        eb=self.Budget(max_work_units=10**7,max_edges=max(1,n),max_nodes=max(2,2*n+2),
                      max_seeds=max(1,n),max_lookups=max(16,n*len(roles)),
                      max_rows=max(1,n),max_role_checks=max(16,n*len(roles)))
        view=self.extract(world,req,eb,owner="owner")
        assert view.complete and len(view.edges)==n
        return view,eb

    def check(self,world,cutoff=True):
        view,eb=self.view(world);keys=tuple(e.id for e in view.edges);n=len(keys)
        old=self.oracle(world,scope="C",version=world.version,scope_version=world.scope_versions["C"],
                        keys=keys,budget=n+n*(n-1)//2)
        b=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
        r=self.call(world,view,eb,10**9);assert r.ok and r.work<=r.total_budget
        selected=r.representation
        assert (selected.graph.ids,selected.graph.rows,selected.graph.forbidden)==(b.graph.ids,b.graph.rows,b.graph.forbidden)
        gate=r.shape_gate
        assert gate.provable_reference==(gate.optimistic_grouped_lower>=gate.pessimistic_fixed_pair_upper)
        assert old.work+b.work<=gate.pessimistic_fixed_pair_upper
        if gate.provable_reference:
            assert selected.reason=="shape_abstain_reference" and selected.decision is None
        elif selected.decision.route=="grouped":
            assert selected.grouped.certificate.closed_view_checked and selected.group_audit.ok
            assert selected.work<old.work+b.work
        if selected.grouped is None:
            assert tuple((p.left,p.right,p.relation) for p in selected.pair_receipts)==tuple(
                (p.left,p.right,p.relation) for p in old.pair_receipts)
        if cutoff:
            exact=self.call(world,view,eb,r.work);assert exact.ok and exact.work==r.work
            under=self.call(world,view,eb,r.work-1)
            assert not under.ok and under.representation.graph is None and under.work<=under.total_budget
            zero=self.call(world,view,eb,0);assert not zero.ok and zero.work==0
        return r,view,eb

    def test_authored_actual_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1)
            world=self.h.Map(entities,roles,obs)
            self.check(world,cutoff=False)

    def test_dense_forbidden_sparse_and_shape(self):
        for n in (1,2,4,8,10,12,16,32,64):
            entities={f"a{i}":"T" for i in range(n+1)}
            roles=(self.h.Role("r","T","T",False),self.h.Role("f","T","T",True))
            for mode in ("dense","forbidden","sparse"):
                obs=[]
                for i in range(n):
                    if mode=="dense":s,p,o,src="a0","r",f"a{i+1}","shared"
                    elif mode=="forbidden":s,p,o,src="a0","f",f"a{i+1}",f"s{i%4}"
                    else:s,p,o,src=f"a{i}","r",f"a{i+1}",f"s{i}"
                    obs.append(self.h.Fact(f"r{i}","C",s,p,o,src))
                world=self.h.Map(entities,roles,tuple(obs))
                r,_,_=self.check(world)
                if n<=10:assert r.shape_gate.provable_reference
                if n>=32 and mode!="sparse":assert r.representation.decision.route=="grouped"

    def test_view_tamper_and_stale(self):
        entities,roles,facts=make_universe(self.h)
        world=self.h.Map(entities,roles,facts);view,eb=self.view(world)
        variants=(replace(view,complete=False),replace(view,edges=view.edges[:-1]),
                  replace(view,edges=(view.edges[0],)+view.edges),
                  replace(view,owner="wrong"),replace(view,scope_version="bad"),
                  replace(view,edges=(replace(view.edges[0],object="z"),)+view.edges[1:]))
        for bad in variants:
            r=self.call(world,bad,eb,1000000)
            assert not r.ok and r.representation.graph is None
        changed=world.revise(retract=("a",))
        assert not self.call(changed,view,eb,1000000).ok

    def test_no_new_records_read_after_verification(self):
        n=64;entities={f"a{i}":"T" for i in range(n+1)};roles=(self.h.Role("r","T","T",False),)
        for dense in (False,True):
            obs=tuple(self.h.Fact(f"r{i}","C","a0" if dense else f"a{i}","r",f"a{i+1}",
                                 "shared" if dense else f"s{i}") for i in range(n))
            world=self.h.Map(entities,roles,obs);view,eb=self.view(world)
            class Lookup:
                def __init__(self,data):self._data=data;self.reads=0
                def get(self,key,default=None):self.reads+=1;return self._data.get(key,default)
                def __iter__(self):raise AssertionError("global record iteration")
                def items(self):raise AssertionError("global record enumeration")
            class Guarded:
                version=world.version;schema=world.schema
                entities=world.entities;scope_versions=world.scope_versions
                lookup=staticmethod(world.lookup)
                def __init__(self):self.records=Lookup(world.records)
            baseline=Guarded();vr=self.verify(baseline,view,eb,owner="owner");assert vr.ok
            base_reads=baseline.records.reads
            g=Guarded();r=self.call(g,view,eb,10**9);assert r.ok
            expected=base_reads+(n if r.representation.grouped is not None else 0)
            assert g.records.reads==expected,(g.records.reads,expected)

    def test_shape_fee_and_bound(self):
        for n in range(513):
            gate=shape_gate_for(n)
            assert gate.provable_reference==(gate.optimistic_grouped_lower>=gate.pessimistic_fixed_pair_upper)
        assert shape_gate_for(1).provable_reference and shape_gate_for(8).provable_reference
        assert not shape_gate_for(64).provable_reference


if __name__=="__main__":
    unittest.main()

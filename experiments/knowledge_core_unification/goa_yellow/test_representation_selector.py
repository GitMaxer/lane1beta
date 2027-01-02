"""Actual current HKB count-interval and conservative choice controls."""
import os
import random
import unittest

try:
    from .representation_selector import select_fact_representation
    from .grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from .constructor_selector import build_selected_from_explicit_pairs
    from .test_grouped_fact_masks import load_actual,make_universe
except ImportError:
    from representation_selector import select_fact_representation
    from grouped_fact_masks import grouped_fact_graph,verify_group_certificate
    from constructor_selector import build_selected_from_explicit_pairs
    from test_grouped_fact_masks import load_actual,make_universe


def verify_case(world,keys,oracle,*,cutoff=False):
    keys=tuple(keys);n=len(keys)
    kwargs=dict(owner="owner",generation=world.version,scope="C",scope_version=world.scope_versions["C"])
    old=oracle(world,scope="C",version=world.version,scope_version=world.scope_versions["C"],
               keys=keys,budget=n+n*(n-1)//2)
    builder=build_selected_from_explicit_pairs(old.ids,old.compatible,old.forbidden,budget=10**9)
    assert builder.ok
    r=select_fact_representation(world,keys=keys,budget=10**9,**kwargs)
    assert r.ok and r.owner=="owner" and r.generation==world.version
    assert (r.graph.ids,r.graph.rows,r.graph.forbidden)==(builder.graph.ids,builder.graph.rows,builder.graph.forbidden)
    d=r.decision
    e=len(old.compatible)+len(old.forbidden)
    assert d.occupied_lower<=e<=d.occupied_upper
    assert d.positive_lower<=len(old.compatible)<=d.positive_upper
    assert d.forbidden_exact==len(old.forbidden)
    assert d.fixed_pair_lower<=old.work+builder.work
    if d.route=="grouped":
        assert r.grouped is not None and r.group_audit.ok and not r.pair_receipts
        assert d.grouped_lower<=r.route_work+r.build_work+r.audit_work<=d.grouped_upper
        assert r.work<old.work+builder.work
        assert d.reason=="guaranteed_grouped"
    else:
        assert r.grouped is None and r.group_audit is None
        assert d.pair_lower<=r.route_work+r.build_work<=d.pair_upper
        assert tuple((p.left,p.right,p.relation) for p in r.pair_receipts)==tuple(
            (p.left,p.right,p.relation) for p in old.pair_receipts)
    if cutoff:
        exact=select_fact_representation(world,keys=keys,budget=r.work,**kwargs)
        assert exact.ok and exact.work==r.work
        under=select_fact_representation(world,keys=keys,budget=r.work-1,**kwargs)
        assert under.status=="budget_exhausted" and not under.ok and under.graph is None and under.grouped is None
        assert not under.pair_receipts and under.work<=under.budget
        assert select_fact_representation(world,keys=keys,budget=0,**kwargs).status=="budget_exhausted"
    return r


class TestRepresentationSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h,oracle,*_=load_actual()
        cls.h=h;cls.oracle=staticmethod(oracle)

    def test_authored_actual_subsets(self):
        entities,roles,facts=make_universe(self.h)
        for mask in range(1,1<<len(facts)):
            obs=tuple(x for i,x in enumerate(facts) if mask>>i&1)
            world=self.h.Map(entities,roles,obs)
            verify_case(world,[x.key for x in reversed(obs)],self.oracle)

    def test_random_actual_and_cutoffs(self):
        rng=random.Random(920272602);entities,roles,facts=make_universe(self.h)
        for n in (4,8,16,32):
            for _ in range(6):
                obs=[]
                for i in range(n):
                    role=rng.choice(roles)
                    subj=rng.choice([x for x,t in entities.items() if t==role.domain])
                    obj=rng.choice([x for x,t in entities.items() if t==role.target])
                    obs.append(self.h.Fact(f"r{i}","C",subj,role.name,obj,f"s{rng.randrange(4)}"))
                world=self.h.Map(entities,roles,tuple(obs));keys=[x.key for x in obs];rng.shuffle(keys)
                verify_case(world,keys,self.oracle,cutoff=True)

    def test_guaranteed_group_dense_and_sparse_reference(self):
        n=128
        entities={**{f"a{i}":"T" for i in range(n+1)}}
        roles=(self.h.Role("r","T","T",False),self.h.Role("f","T","T",True))
        for mode in ("dense","forbidden","sparse"):
            obs=[]
            for i in range(n):
                if mode=="dense":s,p,o,src="a0","r",f"a{i+1}","shared"
                elif mode=="forbidden":s,p,o,src="a0","f",f"a{i+1}",f"s{i%4}"
                else:s,p,o,src=f"a{i}","r",f"a{i+1}",f"s{i}"
                obs.append(self.h.Fact(f"r{i}","C",s,p,o,src))
            world=self.h.Map(entities,roles,tuple(obs))
            r=verify_case(world,[x.key for x in obs],self.oracle,cutoff=True)
            assert r.decision.occupied_lower==r.decision.occupied_upper
            if mode=="sparse":assert r.decision.route=="pair"
            else:assert r.decision.route=="grouped",r.decision

    def test_no_hidden_inventory_reread(self):
        n=64;entities={f"a{i}":"T" for i in range(n+1)}
        roles=(self.h.Role("r","T","T",False),)
        for dense in (False,True):
            obs=tuple(self.h.Fact(f"r{i}","C","a0" if dense else f"a{i}","r",
                                  f"a{i+1}","shared" if dense else f"s{i}") for i in range(n))
            world=self.h.Map(entities,roles,obs)
            class Lookup:
                def __init__(self,data):self._data=data;self.reads=0
                def get(self,key,default=None):self.reads+=1;return self._data.get(key,default)
                def __iter__(self):raise AssertionError("global iteration")
                def items(self):raise AssertionError("global enumeration")
                def values(self):raise AssertionError("global enumeration")
            class Guarded:
                version=world.version;records=Lookup(world.records);schema=Lookup(world.schema)
                entities=Lookup(world.entities);scope_versions=Lookup(world.scope_versions)
            g=Guarded()
            r=select_fact_representation(g,keys=tuple(x.key for x in obs),owner="owner",
                      generation=world.version,scope="C",scope_version=world.scope_versions["C"],budget=10**9)
            assert r.ok
            # One inventory read per fact; grouped required audit explicitly
            # re-reads current facts, pair does not.
            assert g.records.reads==n*(2 if r.decision.route=="grouped" else 1)

    def test_pins_and_bad_inventory(self):
        entities,roles,facts=make_universe(self.h)
        foreign=self.h.Fact("foreign","other","x","r","y","s1")
        world=self.h.Map(entities,roles,facts+(foreign,))
        kw=dict(owner="owner",generation=world.version,scope="C",scope_version=world.scope_versions["C"],budget=100000)
        for keys in (("a","a"),("foreign",),("z",),["a"]):
            assert select_fact_representation(world,keys=keys,**kw).status=="refused"
        assert select_fact_representation(world,keys=("a",),**{**kw,"generation":"stale"}).status=="refused"
        class BadType:
            version=world.version;records=world.records;schema=world.schema
            entities={**world.entities,"x":"B"};scope_versions=world.scope_versions
        assert select_fact_representation(BadType(),keys=("a",),**kw).status=="refused"


if __name__=="__main__":
    unittest.main()

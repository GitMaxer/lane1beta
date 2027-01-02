"""Independent finite oracle, adversarial receipts, and actual HKB adapter."""
from itertools import combinations
from dataclasses import replace
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import CompatibilityGraph
    from .component_clique import (component_max_clique, component_maximal_cliques,
        verify_component_result, verify_component_enumeration, groups_from_current_fact_graph)
except ImportError:
    from operators import CompatibilityGraph
    from component_clique import (component_max_clique, component_maximal_cliques,
        verify_component_result, verify_component_enumeration, groups_from_current_fact_graph)


def fixture(n,states):
    ids=tuple(f"v{i}" for i in range(n))
    pairs=tuple(combinations(ids,2))
    e=[p for p,s in zip(pairs,states) if s==1]
    f=[p for p,s in zip(pairs,states) if s==2]
    return CompatibilityGraph.from_edges(ids,e,f),{frozenset(p) for p in e}


def oracle(ids,edges):
    maximal=[]
    for n in range(len(ids),-1,-1):
        for subset in combinations(ids,n):
            s=frozenset(subset)
            if (not any(s<t for t in maximal) and
                    all(frozenset(p) in edges for p in combinations(subset,2))):
                maximal.append(s)
    return set(maximal)


def check(g,expected,budget,groups=(),output_limit=128):
    size=max(map(len,expected))
    r=component_max_clique(g,budget,groups=groups)
    assert r==component_max_clique(g,budget,groups=groups)
    assert verify_component_result(g,r,budget=budget,groups=groups),r
    assert len(r.search.witness)<=size<=r.search.upper_bound<=r.independent_upper
    if r.search.complete: assert len(r.search.witness)==size
    if r.independently_certified: assert len(r.search.witness)==size
    e=component_maximal_cliques(g,budget,output_limit=output_limit)
    assert e==component_maximal_cliques(g,budget,output_limit=output_limit)
    assert verify_component_enumeration(g,e,budget=budget,output_limit=output_limit),e
    assert {frozenset(w) for w in e.result.witnesses}<=expected
    if e.result.complete:
        assert {frozenset(w) for w in e.result.witnesses}==expected
    return r,e


class TestComponents(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(6):
            m=n*(n-1)//2
            for mask in range(1<<m):
                g,e=fixture(n,[(mask>>i)&1 for i in range(m)])
                r,c=check(g,oracle(g.ids,e),100000)
                assert r.search.complete and c.result.complete

    def test_random_budget(self):
        rng=random.Random(920270102)
        for n in (6,8,10):
            for _ in range(10):
                g,e=fixture(n,[rng.randrange(3) for _ in range(n*(n-1)//2)])
                expected=oracle(g.ids,e)
                for b in (0,1,16,64,256,1024,100000):
                    r,c=check(g,expected,b,output_limit=16)
                    if b==100000: assert r.search.complete

    def test_group_duplicates_and_negatives(self):
        ids=("a","b","c","d","e")
        edges=[("a","b"),("a","d"),("b","d"),("c","d"),("d","e")]
        forbidden=[("a","c"),("b","c")]
        g=CompatibilityGraph.from_edges(ids,edges,forbidden)
        groups=((("a","b"),("c",)),)
        expected=oracle(ids,{frozenset(p) for p in edges})
        r,e=check(g,expected,100000,groups)
        assert len(r.search.witness)==3 and r.search.complete
        assert r.verified_groups==groups
        for bad in (
            ((("a",),("d",)),), # positive compatibility, cannot declare forbidden
            ((("c",),("e",)),), # unknown, not explicit forbidden
            ((("a","b"),("c",)),(("a",),("c",))), # overlap
            ((("a","a"),("c",)),), # duplicate
            ((("a",),("z",)),), # unknown id
        ):
            with self.assertRaises(ValueError):
                component_max_clique(g,100000,groups=bad)
        # When budget interrupts verification no proposed group becomes trusted.
        r=component_max_clique(g,20,groups=groups)
        assert not r.verified_groups
        assert verify_component_result(g,r,budget=20,groups=groups)

    def test_receipt_tampering(self):
        g,e=fixture(6,[1,1,0,0,0,1,0,0,0,0,0,0,1,0,1])
        r,c=check(g,oracle(g.ids,e),100000)
        assert r.partition_complete and r.bounds
        for changed in (
            replace(r,independent_upper=0),
            replace(r,bounds=r.bounds[:-1]),
            replace(r,bounds=(replace(r.bounds[0],colors=(r.bounds[0].vertices,)),)+r.bounds[1:]),
            replace(r,bounds=(replace(r.bounds[0],group_upper=0),)+r.bounds[1:]),
            replace(r,partition_complete=False),
            replace(r,search=replace(r.search,epistemic_kind="fact")),
        ):
            assert not verify_component_result(g,changed,budget=100000),changed
        # Splitting a positive-edge component while retaining all vertices
        # is not an admissible no-cross-edge partition.
        parts=list(c.components)
        first=next(i for i,p in enumerate(parts) if len(p)>1)
        p=parts.pop(first);parts.extend(((p[0],),p[1:]))
        assert not verify_component_enumeration(g,replace(c,components=tuple(parts)),budget=100000)
        assert not verify_component_enumeration(g,replace(c,components=()),budget=100000)
        assert not verify_component_enumeration(g,replace(c,result=replace(c.result,
                     witnesses=(("v0",),))),budget=100000)

    def test_output_limit(self):
        g,e=fixture(6,[0]*15)
        r,c=check(g,oracle(g.ids,e),100000,output_limit=3)
        assert c.result.status=="output_limit" and len(c.result.witnesses)==3
        r,c=check(g,oracle(g.ids,e),100000,output_limit=6)
        assert c.result.complete

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_actual_hkb(self):
        # Integrated package uses same FactGraph adapter; standalone uses
        # root's published staging source, not a local reimplementation.
        try:
            from .fact_compatibility import fact_graph
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg: self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph
        path=os.environ["GOA_HKB_CORE_PATH"]
        spec=importlib.util.spec_from_file_location("goa_component_actual_hkb",path)
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        entities={"p":"person","q":"person","x":"city","y":"city","z":"city","r":"region","s":"region"}
        roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True),
               hkb.Role("likes","person","city",False))
        observations=[
            ("a","p","born","x","s1"),("b","p","born","x","s2"),
            ("c","p","born","y","s3"),("d","q","born","z","s1"),
            ("e","q","born","y","s4"),("f","x","region","r","s1"),
            ("g","x","region","s","s2"),("h","x","region","r","s5"),
            ("i","p","likes","y","s1"),("j","q","likes","x","s4"),
        ]
        world=hkb.Map(entities,roles,tuple(hkb.Fact(key,"C",sub,role,obj,source)
                                                for key,sub,role,obj,source in observations))
        version=world.version
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                          keys=[x[0] for x in observations],budget=55)
        # Different module import in standalone mode; reconstruct immutable
        # validated graph object only, retaining the actual adapter bit rows.
        actual=replace(actual,graph=CompatibilityGraph(actual.graph.ids,actual.graph.rows,actual.graph.forbidden))
        groups=groups_from_current_fact_graph(world,actual,1000)
        assert groups.complete and len(groups.groups)==3
        assert any(("a","b") in group for group in groups.groups)
        edges={frozenset((actual.graph.ids[i],actual.graph.ids[j]))
               for i,j in combinations(range(actual.graph.size),2) if actual.graph.rows[i] & (1<<j)}
        expected=oracle(actual.graph.ids,edges)
        for b in (0,64,256,1024,100000):
            check(actual.graph,expected,b,groups.groups)
        assert world.version==version
        partial=groups_from_current_fact_graph(world,actual,1)
        assert not partial.complete and partial.groups==()
        with self.assertRaises(ValueError):
            groups_from_current_fact_graph(world,replace(actual,complete=False),1000)
        changed=world.revise(retract=("c",))
        with self.assertRaises(ValueError):
            groups_from_current_fact_graph(changed,actual,1000)


if __name__=="__main__":
    unittest.main()

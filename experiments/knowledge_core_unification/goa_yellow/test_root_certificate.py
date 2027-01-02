"""Independent root-bound and finite clique oracles."""
from itertools import combinations
from dataclasses import replace
import random
import os
import sys
import importlib.util
import unittest

try:
    from .operators import CompatibilityGraph
    from .root_certificate import root_certificate_max_clique,verify_root_certificate
except ImportError:
    from operators import CompatibilityGraph
    from root_certificate import root_certificate_max_clique,verify_root_certificate


def fixture(n,states):
    ids=tuple(f"v{i}" for i in range(n));pairs=tuple(combinations(ids,2))
    e=[p for p,s in zip(pairs,states) if s==1]
    f=[p for p,s in zip(pairs,states) if s==2]
    return CompatibilityGraph.from_edges(ids,e,f),{frozenset(p) for p in e}


def oracle(ids,e):
    for n in range(len(ids),-1,-1):
        for subset in combinations(ids,n):
            if all(frozenset(p) in e for p in combinations(subset,2)):
                return n
    raise AssertionError


def check(g,e,expected,budget,groups=(),lazy=False):
    r=root_certificate_max_clique(g,budget,groups=groups,lazy_groups=lazy)
    assert r==root_certificate_max_clique(g,budget,groups=groups,lazy_groups=lazy)
    assert verify_root_certificate(g,r,budget=budget,groups=groups,lazy_groups=lazy),r
    assert len(r.search.witness)<=expected<=r.search.upper_bound<=r.independent_upper
    if r.search.complete or r.independently_certified:
        assert len(r.search.witness)==expected
    return r


class TestRootCertificate(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(6):
            m=n*(n-1)//2
            for mask in range(1<<m):
                g,e=fixture(n,[(mask>>i)&1 for i in range(m)])
                expected=oracle(g.ids,e)
                r=check(g,e,expected,100000)
                assert r.search.complete

    def test_random_cutoffs(self):
        rng=random.Random(920270502)
        for n in (6,8,10,12):
            for _ in range(8):
                g,e=fixture(n,[rng.randrange(3) for _ in range(n*(n-1)//2)])
                expected=oracle(g.ids,e)
                for b in (0,1,16,64,256,1024,100000):
                    r=check(g,e,expected,b)
                    if b==100000:assert r.search.complete

    def test_forged_rounds_and_coloring(self):
        # Triangle plus an isolated vertex yields provable degree peeling.
        g=CompatibilityGraph.from_edges(("a","b","c","d"),
             [("a","b"),("b","c"),("a","c"),("a","d")])
        r=root_certificate_max_clique(g,100000)
        assert r.independently_certified and r.proof.elimination_rounds
        for changed in (
            replace(r,independent_upper=2),
            replace(r,proof=replace(r.proof,elimination_rounds=(g.all_vertices,))),
            replace(r,proof=replace(r.proof,floor=0)),
            replace(r,proof=replace(r.proof,color_order=(0,1,2),color_bounds=(1,1,1))),
            replace(r,proof=replace(r.proof,active_groups=((1,2),))),
            replace(r,search=replace(r.search,epistemic_kind="fact")),
        ):
            assert not verify_root_certificate(g,changed,budget=100000),changed

    def test_actual_lazy_tightening_and_unknown_refusal(self):
        # Search deterministic small independent fixtures for a route that
        # truly tightens; this is a mechanism test, not benchmark selection.
        rng=random.Random(91821)
        used=None
        for _ in range(200):
            n=9;ids=tuple(f"v{i}" for i in range(n))
            # Three conflict groups with three distinct value buckets each.
            groups=tuple(tuple((ids[i],) for i in range(s,s+3)) for s in (0,3,6))
            edges=[];forbidden=[]
            for i,j in combinations(range(n),2):
                if i//3==j//3:forbidden.append((ids[i],ids[j]))
                elif rng.random()<.75:edges.append((ids[i],ids[j]))
            order=list(ids);rng.shuffle(order)
            g=CompatibilityGraph.from_edges(order,edges,forbidden)
            e={frozenset(p) for p in edges};truth=oracle(ids,e)
            r=check(g,e,truth,100000,groups,True)
            if r.group_used:
                used=(g,e,groups,truth,r,edges,forbidden);break
        assert used is not None,"no actual tightening exercised"
        g,e,groups,truth,r,edges,forbidden=used
        assert r.independently_certified
        # Remove one actively validated forbidden pair; unknown is not enough.
        active=r.proof.active_groups[0]
        a=(active[0]&-active[0]).bit_length()-1
        b=(active[1]&-active[1]).bit_length()-1
        target=frozenset((g.ids[a],g.ids[b]))
        bad=CompatibilityGraph.from_edges(g.ids,edges,[x for x in forbidden if frozenset(x)!=target])
        with self.assertRaises(ValueError):
            root_certificate_max_clique(bad,100000,groups=groups,lazy_groups=True)
        assert not verify_root_certificate(bad,r,budget=100000,groups=groups,lazy_groups=True)
        # Disallowed overlapping proposal rejected when inspected.
        with self.assertRaises(ValueError):
            root_certificate_max_clique(g,100000,groups=groups+(groups[0],),lazy_groups=True)
        # A budget can interrupt inspection or validation; no unverified
        # group proof committed. Deterministic check across boundaries.
        for b in range(0,r.search.work+1,19):
            check(g,e,truth,b,groups,True)

    def test_no_group_validation_if_already_certified(self):
        g=CompatibilityGraph.from_edges(("a","b"),[("a","b")])
        # Invalid proposal is unused and never granted authority.
        r=root_certificate_max_clique(g,100000,groups=((("a",),("b",)),),lazy_groups=True)
        assert r.independently_certified and not r.group_attempted and not r.group_used
        assert verify_root_certificate(g,r,budget=100000,
                   groups=((("a",),("b",)),),lazy_groups=True)

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_pinned_hkb(self):
        try:
            from .fact_compatibility import fact_graph
            from .component_clique import groups_from_current_fact_graph
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg:self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph
            from component_clique import groups_from_current_fact_graph
        spec=importlib.util.spec_from_file_location("goa_root_cert_hkb",os.environ["GOA_HKB_CORE_PATH"])
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        entities={"p":"person","x":"city","y":"city","r":"region"}
        roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True))
        facts=tuple(hkb.Fact(k,"C",s,rel,o,src) for k,s,rel,o,src in (
          ("a","p","born","x","s1"),("b","p","born","x","s2"),
          ("c","p","born","y","s3"),("d","x","region","r","s1"),
          ("e","y","region","r","s3"),("f","x","region","r","s4")))
        world=hkb.Map(entities,roles,facts);version=world.version
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                          keys=[f.key for f in facts],budget=21)
        actual=replace(actual,graph=CompatibilityGraph(actual.graph.ids,actual.graph.rows,actual.graph.forbidden))
        groups=groups_from_current_fact_graph(world,actual,1000)
        assert groups.complete and len(groups.groups)==1
        e={frozenset((actual.graph.ids[i],actual.graph.ids[j]))
           for i,j in combinations(range(actual.graph.size),2) if actual.graph.rows[i] & (1<<j)}
        truth=oracle(actual.graph.ids,e)
        for budget in (0,32,128,100000):
            check(actual.graph,e,truth,budget,groups.groups,True)
        assert world.version==version


if __name__=="__main__":
    unittest.main()

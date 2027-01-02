"""Offline charged minimum, exact cutoffs, parity and invalid-route controls."""
from itertools import combinations,product
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import CompatibilityGraph
    from .graph_builder import build_from_explicit_pairs,build_from_masks,build_from_pair_receipts
    from .transpose_graph import (TransposeCompatibilityGraph,build_transpose_from_explicit_pairs,
                                  build_transpose_from_masks,build_transpose_from_pair_receipts,
                                  transpose_constructor_schedule)
    from .constructor_selector import *
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import build_from_explicit_pairs,build_from_masks,build_from_pair_receipts
    from transpose_graph import (TransposeCompatibilityGraph,build_transpose_from_explicit_pairs,
                                 build_transpose_from_masks,build_transpose_from_pair_receipts,
                                 transpose_constructor_schedule)
    from constructor_selector import *


def make(n,states,ids=None):
    if ids is None:ids=tuple(f"v{i}" for i in range(n))
    pairs=tuple(combinations(ids,2))
    names=("unknown","same_proposition","functional_conflict")
    rs=tuple((a,b,names[s]) for (a,b),s in zip(pairs,states))
    e=tuple(p for p,s in zip(pairs,states) if s==1)
    f=tuple(p for p,s in zip(pairs,states) if s==2)
    return ids,rs,e,f


def check(ids,rs,e,f,receipt_type=None,masks_only=False):
    original=CompatibilityGraph.from_edges(ids,e,f)
    routes=(
      (lambda b:build_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type),
       lambda b:build_transpose_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type),
       lambda b:build_selected_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type),True),
      (lambda b:build_from_explicit_pairs(ids,e,f,budget=b),
       lambda b:build_transpose_from_explicit_pairs(ids,e,f,budget=b),
       lambda b:build_selected_from_explicit_pairs(ids,e,f,budget=b),False),
      (lambda b:build_from_masks(ids,original.rows,original.forbidden,budget=b),
       lambda b:build_transpose_from_masks(ids,original.rows,original.forbidden,budget=b),
       lambda b:build_selected_from_masks(ids,original.rows,original.forbidden,budget=b),False),
    )
    if masks_only:routes=routes[-1:]
    for old,new,select,closed in routes:
        o,t,r=old(10**9),new(10**9),select(10**9)
        assert o.ok and t.ok and r.ok and r.receipt_coverage_checked==closed
        assert (r.graph.ids,r.graph.rows,r.graph.forbidden)==(original.ids,original.rows,original.forbidden)
        ingestion=o.work-o.constructor_work
        assert ingestion==t.work-t.constructor_work
        O=o.constructor_work;V=t.constructor_work-transpose_constructor_schedule(len(ids)).schedule_scalar
        assert r.original_validation_charge==O and r.transpose_validation_charge==V
        assert r.selector_work==SELECTOR_FEE
        assert r.constructor_work==min(O,V)
        assert r.work==ingestion+SELECTOR_FEE+min(O,V)
        assert r.work<=min(o.work,t.work)+SELECTOR_FEE
        assert r.selected_constructor==("original" if O<=V else "transpose")
        assert type(r.graph) is (CompatibilityGraph if O<=V else TransposeCompatibilityGraph)
        exact=select(r.work);assert exact.ok and exact.work==r.work
        under=select(r.work-1)
        assert not under.ok and under.status=="budget_exhausted" and under.graph is None
        assert under.work<=under.budget and under.constructor_work==0
        fee_under=select(ingestion+SELECTOR_FEE-1)
        assert not fee_under.ok and fee_under.status=="budget_exhausted" and fee_under.selector_work==0
        assert fee_under.selected_constructor is None
        fee_exact=select(ingestion+SELECTOR_FEE)
        assert not fee_exact.ok and fee_exact.selector_work==SELECTOR_FEE
        assert fee_exact.selected_constructor==r.selected_constructor and fee_exact.constructor_work==0
        assert select(0).status=="budget_exhausted"


def actual_worlds(hkb):
    city_ids=[f"c{i}" for i in range(24)]
    persons=[f"p{i}" for i in range(10)]
    entities={**{p:"person" for p in persons},**{c:"city" for c in city_ids}}
    roles=(hkb.Role("born","person","city",True),hkb.Role("likes","person","city",False))
    sparse=tuple(hkb.Fact(f"r{i}","C",persons[i], "likes",city_ids[i],f"s{i}") for i in range(10))
    dense=tuple(hkb.Fact(f"r{i}","C",persons[0],"likes",c,"shared") for i,c in enumerate(city_ids))
    forbidden=tuple(hkb.Fact(f"r{i}","C",persons[0],"born",c,f"s{i}") for i,c in enumerate(city_ids))
    foreign=hkb.Fact("foreign","other",persons[0],"born",city_ids[0],"outside")
    return [("sparse",hkb.Map(entities,roles,sparse+(foreign,))),
            ("dense",hkb.Map(entities,roles,dense+(foreign,))),
            ("forbidden",hkb.Map(entities,roles,forbidden+(foreign,)))]


class TestConstructorSelector(unittest.TestCase):
    def test_exhaustive_three_state(self):
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                check(*make(n,states))

    def test_random_sparse_dense_forbidden(self):
        rng=random.Random(920272302)
        for n in (6,16,30,64,100,128,255,512):
            for p,f in ((.05,.05),(.75,.05),(.05,.85)):
                states=[]
                for _ in range(n*(n-1)//2):
                    u=rng.random();states.append(1 if u<p else 2 if u<p+f else 0)
                ids=[f"v{i}" for i in range(n)];rng.shuffle(ids)
                check(*make(n,states,tuple(ids)),masks_only=n>=255)

    def test_asymmetric_both_routes(self):
        # Sparse even directed count, invalid missing reverse edges.
        ids=tuple(f"v{i}" for i in range(6))
        r=build_selected_from_masks(ids,(2,4,0,0,0,0),(0,)*6,budget=100000)
        assert r.status=="refused" and r.selected_constructor=="original" and r.graph is None
        assert r.constructor_work>0
        # Dense even count remains dense after dropping two one-way entries.
        n=128;ids=tuple(f"v{i}" for i in range(n));full=(1<<n)-1
        rows=[full^(1<<i) for i in range(n)]
        rows[0]&=~2;rows[2]&=~8
        r=build_selected_from_masks(ids,tuple(rows),(0,)*n,budget=10**9)
        assert r.status=="refused" and r.selected_constructor=="transpose" and r.graph is None
        assert r.constructor_work>0
        cut=build_selected_from_masks(ids,tuple(rows),(0,)*n,budget=r.work-1)
        assert cut.status=="budget_exhausted" and cut.graph is None

    def test_malformed_ingestion_no_selector(self):
        ids=("a","b","c")
        for r in (
           build_selected_from_explicit_pairs(ids,(("a","b"),("b","a")),(),budget=10000),
           build_selected_from_masks(ids,(2,1,0),(2,1,0),budget=10000),
           build_selected_from_masks(ids,(1,0,0),(0,0,0),budget=10000),
           build_selected_from_explicit_pairs(ids,(("a","z"),),(),budget=10000),
           build_selected_from_explicit_pairs(("a","a"),(),(),budget=10000),
           build_selected_from_pair_receipts(ids,(("a","b","unknown"),),budget=10000)):
            assert r.status=="refused" and r.graph is None and r.selector_work==0 and r.selected_constructor is None

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_actual_hkb(self):
        try:
            from .fact_compatibility import fact_graph,PairReceipt
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg:self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph,PairReceipt
        spec=importlib.util.spec_from_file_location("goa_selector_hkb",os.environ["GOA_HKB_CORE_PATH"])
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        chosen=set()
        for name,world in actual_worlds(hkb):
            version=world.version
            keys=tuple(sorted(f.key for f in world.facts if f.scope=="C"))
            cap=len(keys)+len(keys)*(len(keys)-1)//2
            actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],keys=keys,budget=cap)
            rs=actual.pair_receipts
            e=tuple((r.left,r.right) for r in rs if r.relation in ("same_proposition","coobserved_typed_join","coobserved_subject"))
            f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
            check(actual.graph.ids,rs,e,f,PairReceipt)
            r=build_selected_from_pair_receipts(actual.graph.ids,rs,budget=10**9,receipt_type=PairReceipt)
            assert r.graph.rows==actual.graph.rows and r.graph.forbidden==actual.graph.forbidden
            chosen.add(r.selected_constructor)
            assert world.version==version
            with self.assertRaises(ValueError):
                fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                           keys=("foreign",),budget=cap)
        assert chosen=={"original","transpose"}


if __name__=="__main__":
    unittest.main()

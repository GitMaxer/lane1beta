"""Parity, exact builder cutoffs, tampering and pinned current HKB fixtures."""
from dataclasses import replace
from itertools import combinations,product
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import CompatibilityGraph
    from .graph_builder import *
except ImportError:
    from operators import CompatibilityGraph
    from graph_builder import *


def make(n,states,ids=None):
    if ids is None:ids=tuple(f"v{i}" for i in range(n))
    pairs=tuple(combinations(ids,2))
    names=("unknown","same_proposition","functional_conflict")
    receipts=tuple((a,b,names[s]) for (a,b),s in zip(pairs,states))
    e=tuple(p for p,s in zip(pairs,states) if s==1)
    f=tuple(p for p,s in zip(pairs,states) if s==2)
    return ids,receipts,e,f


def check(ids,receipts,e,f,receipt_type=None):
    original=CompatibilityGraph.from_edges(ids,e,f)
    routes=(
        (lambda b:build_from_pair_receipts(ids,receipts,budget=b,receipt_type=receipt_type),True),
        (lambda b:build_from_explicit_pairs(ids,e,f,budget=b),False),
        (lambda b:build_from_masks(ids,original.rows,original.forbidden,budget=b),False),
    )
    for call,closed in routes:
        r=call(10**9)
        assert r.ok and r.graph==original and r.receipt_coverage_checked==closed
        assert r.compatible_pairs==len(e) and r.forbidden_pairs==len(f)
        assert r.unknown_pairs==len(ids)*(len(ids)-1)//2-len(e)-len(f)
        assert 0<r.constructor_work<=r.work
        exact=call(r.work)
        assert exact.ok and exact.graph==original and exact.work==r.work
        under=call(r.work-1)
        assert not under.ok and under.status=="budget_exhausted" and under.graph is None
        assert under.work<=under.budget and not under.receipt_coverage_checked
        assert call(0).status=="budget_exhausted"
    assembly=assemble_masks_from_pair_receipts(ids,receipts,budget=10**9,receipt_type=receipt_type)
    assert assembly.ok and assembly.receipt_coverage_checked
    assert assembly.rows==original.rows and assembly.forbidden==original.forbidden
    exact=assemble_masks_from_pair_receipts(ids,receipts,budget=assembly.work,receipt_type=receipt_type)
    assert exact.ok and exact.work==assembly.work
    under=assemble_masks_from_pair_receipts(ids,receipts,budget=assembly.work-1,receipt_type=receipt_type)
    assert under.status=="budget_exhausted" and under.rows is None and not under.receipt_coverage_checked


class TestGraphBuilder(unittest.TestCase):
    def test_exhaustive_three_state(self):
        for n in range(5):
            for states in product(range(3),repeat=n*(n-1)//2):
                check(*make(n,states))

    def test_random_permuted_order(self):
        rng=random.Random(920271902)
        for n in (5,8,16,64,128):
            for _ in range(5):
                ids=[f"v{i}" for i in range(n)];rng.shuffle(ids)
                check(*make(n,[rng.randrange(3) for _ in range(n*(n-1)//2)],tuple(ids)))

    def test_receipt_tampering(self):
        ids,rs,e,f=make(3,(1,0,2))
        bads=(rs[:-1],rs+(rs[0],),
              (rs[1],rs[0],rs[2]),(rs[0],rs[0],rs[2]),
              (("a","z","same_proposition"),)+rs[1:],
              ((rs[0][0],rs[0][1],"verified_fact"),)+rs[1:],
              ((rs[0][0],rs[0][1]),)+rs[1:],
              list(rs),iter(rs))
        for bad in bads:
            r=build_from_pair_receipts(ids,bad,budget=100000)
            assert r.status=="refused" and r.graph is None and not r.receipt_coverage_checked,bad

    def test_explicit_and_mask_tampering(self):
        ids=("a","b","c")
        for e,f in (
            ((("a","b"),("b","a")),()), # duplicate reverse
            ((("a","b"),),(("a","b"),)), # overlap
            ((("a","z"),),()),
            ((("a","a"),),()),
            ([],()),(iter(()),()),
        ):
            r=build_from_explicit_pairs(ids,e,f,budget=100000)
            assert r.status=="refused" and r.graph is None
        for rows,forbidden in (
            ((2,4,0),(0,0,0)), # even directed count but asymmetric
            ((2,0,0),(0,0,0)), # odd directed count
            ((2,1,0),(2,1,0)), # overlap
            ((1,0,0),(0,0,0)), # self
            ((0,0,2**100000),(0,0,0)), # oversized before popcount
            ((True,0,0),(0,0,0)),((-1,0,0),(0,0,0)),
            ([0,0,0],(0,0,0)),((0,0),(0,0,0)),
        ):
            r=build_from_masks(ids,rows,forbidden,budget=100000)
            assert r.status=="refused" and r.graph is None
        for ids in (("a","a"),("","b"),(["a"],),list("abc"),tuple(str(i) for i in range(513))):
            r=build_from_explicit_pairs(ids,(),(),budget=100000)
            assert r.status=="refused" and r.graph is None
        for b in (-1,True,"10",3.1):
            with self.assertRaises(ValueError):build_from_explicit_pairs(("a",),(),(),budget=b)

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_actual_hkb_distinct_fixtures(self):
        try:
            from .fact_compatibility import fact_graph,PairReceipt
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg:self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph,PairReceipt
        spec=importlib.util.spec_from_file_location("goa_builder_actual_hkb",os.environ["GOA_HKB_CORE_PATH"])
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        entities={"p":"person","q":"person","x":"city","y":"city","r":"region","s":"region"}
        roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True),
               hkb.Role("likes","person","city",False))
        observations=(
          (("a","C","p","born","x","s1"),("b","C","p","born","x","s2"),
           ("c","C","p","born","y","s3"),("d","C","x","region","r","s1"),
           ("e","C","x","region","s","s2"),("f","C","p","likes","y","s1")),
          (("a","C","p","likes","x","s1"),("b","C","p","likes","y","s1"),
           ("c","C","x","region","r","s1"),("d","C","y","region","s","s2"),
           ("e","C","q","born","x","s3"),("f","C","q","likes","y","s3"),
           ("g","C","x","region","r","s4")),
          (("a","C","p","born","x","s1"),("b","C","p","born","y","s2"),
           ("c","C","x","region","r","s1"),("d","other","p","born","x","s1"),
           ("e","other","x","region","s","s1"),("f","C","q","likes","x","s3"))
        )
        for obs in observations:
            world=hkb.Map(entities,roles,tuple(hkb.Fact(*x) for x in obs));version=world.version
            keys=tuple(sorted(x[0] for x in obs if x[1]=="C"))
            cap=len(keys)+len(keys)*(len(keys)-1)//2
            actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                              keys=keys,budget=cap)
            rs=actual.pair_receipts
            e=tuple((r.left,r.right) for r in rs if r.relation in POSITIVE)
            f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
            check(actual.graph.ids,rs,e,f,PairReceipt)
            r=build_from_pair_receipts(actual.graph.ids,rs,budget=100000,receipt_type=PairReceipt)
            assert r.graph.rows==actual.graph.rows and r.graph.forbidden==actual.graph.forbidden
            assert world.version==version
            with self.assertRaises(ValueError):
                fact_graph(world,scope="C",version="stale",scope_version=world.scope_versions["C"],
                           keys=keys,budget=cap)
            if any(x[1]!="C" for x in obs):
                with self.assertRaises(ValueError):
                    fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                               keys=keys+("d",),budget=100)


if __name__=="__main__":
    unittest.main()

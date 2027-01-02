"""Independent transpose oracle, invariants, parity, budgets and actual HKB."""
from dataclasses import FrozenInstanceError
from itertools import product,combinations
import importlib.util
import os
import random
import sys
import unittest

try:
    from .operators import CompatibilityGraph,max_clique
    from .budget_audit import audit_search_result
    from .graph_builder import build_from_explicit_pairs,build_from_masks,build_from_pair_receipts
    from .transpose_graph import *
except ImportError:
    from operators import CompatibilityGraph,max_clique
    from budget_audit import audit_search_result
    from graph_builder import build_from_explicit_pairs,build_from_masks,build_from_pair_receipts
    from transpose_graph import *


def naive(rows):
    n=len(rows)
    return tuple(sum(2**i for i in range(n) if rows[i]//(2**j)%2) for j in range(n))


def parity(ids,rows,forbid):
    try:
        g=CompatibilityGraph(ids,rows,forbid)
    except ValueError:
        with unittest.TestCase().assertRaises(ValueError):
            TransposeCompatibilityGraph(ids,rows,forbid)
        return
    h=TransposeCompatibilityGraph(ids,rows,forbid)
    assert isinstance(h,CompatibilityGraph)
    assert (h.ids,h.rows,h.forbidden)==(g.ids,g.rows,g.forbidden)


def check(ids,rs,e,f,receipt_type=None):
    original=CompatibilityGraph.from_edges(ids,e,f)
    routes=(
      (lambda b:build_transpose_from_pair_receipts(ids,rs,budget=b,receipt_type=receipt_type),True),
      (lambda b:build_transpose_from_explicit_pairs(ids,e,f,budget=b),False),
      (lambda b:build_transpose_from_masks(ids,original.rows,original.forbidden,budget=b),False),
    )
    for call,closed in routes:
        r=call(10**9)
        assert r.ok and type(r.graph) is TransposeCompatibilityGraph and r.receipt_coverage_checked==closed
        assert (r.graph.ids,r.graph.rows,r.graph.forbidden)==(original.ids,original.rows,original.forbidden)
        assert r.constructor_work==transpose_constructor_schedule(len(ids)).total
        exact=call(r.work)
        assert exact.ok and exact.work==r.work
        under=call(r.work-1)
        assert not under.ok and under.status=="budget_exhausted" and under.graph is None
        assert under.work<=under.budget and not under.receipt_coverage_checked
        assert call(0).status=="budget_exhausted"


class TestTransposeGraph(unittest.TestCase):
    def test_naive_transpose_all_binary_matrices(self):
        for n in range(5):
            for rows in product(range(1<<n),repeat=n):
                assert transpose_rows(rows)==naive(rows)
        rng=random.Random(920272102)
        for n in (5,9,31,63,65,127,129,255,257,511,512):
            rows=tuple(rng.getrandbits(n) for _ in range(n))
            assert transpose_rows(rows)==naive(rows)
            assert transpose_rows(transpose_rows(rows))==rows

    def test_all_directed_three_state_invariants(self):
        for n in range(4):
            ids=tuple(f"v{i}" for i in range(n))
            edges=[(i,j) for i in range(n) for j in range(n) if i!=j]
            for states in product(range(3),repeat=len(edges)):
                pos=[0]*n;forbid=[0]*n
                for (i,j),s in zip(edges,states):
                    if s==1:pos[i]|=1<<j
                    elif s==2:forbid[i]|=1<<j
                parity(ids,tuple(pos),tuple(forbid))

    def test_invalid_shapes_and_masks(self):
        for ids,rows,forbid in (
            (["a","b"],(0,0),(0,0)),(("a","a"),(0,0),(0,0)),
            (("","b"),(0,0),(0,0)),(("a","b"),[0,0],(0,0)),
            (("a","b"),(0,),(0,0)),(("a","b"),(1,0),(0,0)),
            (("a","b"),(2,1),(2,1)),(("a","b"),(2,0),(0,0)),
            (("a","b"),(0,0),(2,0)),(("a","b"),(-1,0),(0,0)),
            (("a","b"),(True,0),(0,0)),(("a","b"),(2.0,0),(0,0)),
            (("a","b"),(2**10000,0),(0,0)),
            (tuple(str(i) for i in range(513)),(0,)*513,(0,)*513)):
            parity(ids,rows,forbid)
        # Even directed counts but asymmetric, through the metered route.
        r=build_transpose_from_masks(("a","b","c"),(2,4,0),(0,0,0),budget=100000)
        assert r.status=="refused" and r.graph is None and r.constructor_work>0

    def test_random_symmetry_and_cutoffs(self):
        rng=random.Random(920272103)
        for n in (0,1,6,16,30,64,100,128,255,512):
            ids=tuple(f"v{i}" for i in range(n))
            for p,f in ((.05,.05),(.75,.05),(.05,.85)):
                e=[];bad=[];rs=[]
                for a,b in combinations(ids,2):
                    u=rng.random()
                    if u<p:e.append((a,b));label="same_proposition"
                    elif u<p+f:bad.append((a,b));label="functional_conflict"
                    else:label="unknown"
                    rs.append((a,b,label))
                g=CompatibilityGraph.from_edges(ids,e,bad)
                parity(ids,g.rows,g.forbidden)
                # Full budget/cutoff for mask route even at512; all
                # receipt routes on smaller shapes, benchmark covers all.
                r=build_transpose_from_masks(ids,g.rows,g.forbidden,budget=10**9)
                assert r.ok and r.constructor_work==transpose_constructor_schedule(n).total
                assert build_transpose_from_masks(ids,g.rows,g.forbidden,budget=r.work).ok
                assert not build_transpose_from_masks(ids,g.rows,g.forbidden,budget=r.work-1).ok
                if n<=128:check(ids,tuple(rs),tuple(e),tuple(bad))
                if n>=2:
                    # Flip exactly one directed relation without overlap
                    # to create asymmetry in an otherwise symmetric graph.
                    rows=list(g.rows);forbid=list(g.forbidden)
                    forbid[0]&=~2;rows[0]^=2
                    parity(ids,tuple(rows),tuple(forbid))

    def test_frozen_and_existing_operator(self):
        g=TransposeCompatibilityGraph(("a","b","c"),(6,5,3),(0,0,0))
        with self.assertRaises(FrozenInstanceError):g.rows=(0,0,0)
        with self.assertRaises(FrozenInstanceError):g.x=0
        r=max_clique(g,10000)
        assert r.complete and len(r.witness)==3
        assert audit_search_result(g,r,operator=r.operator,solver_budget=10000,audit_budget=10000).ok
        sch=transpose_constructor_schedule(129)
        assert sch.padded_size==256 and sch.row_words==3 and sch.padded_words==4

    @unittest.skipUnless(os.environ.get("GOA_HKB_CORE_PATH"),"pinned actual HKB core required")
    def test_actual_hkb(self):
        try:
            from .fact_compatibility import fact_graph,PairReceipt
        except (ImportError,ValueError):
            pkg=os.environ.get("GOA_FACT_COMPAT_PACKAGE_PARENT")
            if not pkg:self.skipTest("FactGraph package not supplied")
            sys.path.insert(0,pkg)
            from test_pkg.fact_compatibility import fact_graph,PairReceipt
        spec=importlib.util.spec_from_file_location("goa_transpose_hkb",os.environ["GOA_HKB_CORE_PATH"])
        hkb=importlib.util.module_from_spec(spec);sys.modules[spec.name]=hkb
        spec.loader.exec_module(hkb)
        entities={"p":"person","x":"city","y":"city","r":"region"}
        roles=(hkb.Role("born","person","city",True),hkb.Role("region","city","region",True))
        facts=tuple(hkb.Fact(k,sco,s,rel,o,src) for k,sco,s,rel,o,src in (
          ("a","C","p","born","x","s1"),("b","C","p","born","x","s2"),
          ("c","C","p","born","y","s3"),("d","C","x","region","r","s1"),
          ("e","C","y","region","r","s3"),("f","C","x","region","r","s4"),
          ("g","other","p","born","x","s5")))
        world=hkb.Map(entities,roles,facts);version=world.version
        actual=fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],
                          keys=[f.key for f in facts if f.scope=="C"],budget=21)
        rs=actual.pair_receipts
        e=tuple((r.left,r.right) for r in rs if r.relation in ("same_proposition","coobserved_typed_join","coobserved_subject"))
        f=tuple((r.left,r.right) for r in rs if r.relation=="functional_conflict")
        check(actual.graph.ids,rs,e,f,PairReceipt)
        r=build_transpose_from_pair_receipts(actual.graph.ids,rs,budget=100000,receipt_type=PairReceipt)
        assert r.graph.rows==actual.graph.rows and r.graph.forbidden==actual.graph.forbidden
        assert world.version==version
        with self.assertRaises(ValueError):
            fact_graph(world,scope="C",version="stale",scope_version=world.scope_versions["C"],keys=("a",),budget=20)
        with self.assertRaises(ValueError):
            fact_graph(world,scope="C",version=version,scope_version=world.scope_versions["C"],keys=("a","g"),budget=20)


if __name__=="__main__":
    unittest.main()

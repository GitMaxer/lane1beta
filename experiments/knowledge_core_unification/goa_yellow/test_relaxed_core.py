"""Independent exhaustive set-based relaxed-graph oracles."""
from itertools import combinations
from dataclasses import replace
from fractions import Fraction
import random
import unittest

try:
    from .operators import CompatibilityGraph
    from .relaxed_core import relaxed_core_max,verify_relaxed_core
except ImportError:
    from operators import CompatibilityGraph
    from relaxed_core import relaxed_core_max,verify_relaxed_core


def fixture(n,states):
    ids=tuple(f"v{i}" for i in range(n));pairs=tuple(combinations(ids,2))
    e=[p for p,s in zip(pairs,states) if s==1]
    f=[p for p,s in zip(pairs,states) if s==2]
    return (CompatibilityGraph.from_edges(ids,e,f),
            {frozenset(p) for p in e},{frozenset(p) for p in f})


def oracle(ids,e,f,*,k=None,numerator=None,denominator=None):
    valid=[]
    for n in range(len(ids)+1):
        for subset in combinations(ids,n):
            pairs=tuple(frozenset(p) for p in combinations(subset,2))
            if any(p in f for p in pairs):continue
            d=[sum(v in p and p in e for p in pairs) for v in subset]
            if k is not None:
                yes=all(n-1-x < k for x in d)
            else:
                yes=all(x>=Fraction(numerator,denominator)*(n-1) for x in d)
            if yes:valid.append(frozenset(subset))
    return set(valid)


PARAMS=[{"k":1},{"k":2},{"k":3}]+[
    {"numerator":a,"denominator":b} for a,b in ((1,3),(1,2),(2,3),(1,1))]
MODES=("seeded","pruned")


def check(g,e,f,truth,budget,mode,**param):
    expected=max(map(len,truth))
    r=relaxed_core_max(g,budget,mode=mode,**param)
    assert r==relaxed_core_max(g,budget,mode=mode,**param)
    assert verify_relaxed_core(g,r,budget=budget,mode=mode,**param),r
    assert frozenset(r.search.witness) in truth,r
    assert r.search.epistemic_kind=="hypothesis"
    assert len(r.search.witness)<=expected<=r.search.upper_bound
    if r.search.complete:assert len(r.search.witness)==expected
    return r


class TestRelaxedCore(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(6):
            m=n*(n-1)//2
            for mask in range(1<<m):
                g,e,f=fixture(n,[(mask>>i)&1 for i in range(m)])
                for param in PARAMS:
                    truth=oracle(g.ids,e,f,**param)
                    for mode in MODES:
                        r=check(g,e,f,truth,100000,mode,**param)
                        assert r.search.complete

    def test_random_cutoffs(self):
        rng=random.Random(920271402)
        for n in (6,8,10,12):
            for _ in range(6):
                g,e,f=fixture(n,[rng.randrange(3) for _ in range(n*(n-1)//2)])
                for param in PARAMS:
                    truth=oracle(g.ids,e,f,**param)
                    for b in (0,1,16,64,256,1024,1000000):
                        for mode in MODES:
                            r=check(g,e,f,truth,b,mode,**param)
                            if b==1000000:assert r.search.complete

    def test_nonhereditary_qc_and_unknown(self):
        # (a,b) invalid at gamma=1/2; (a,b,c) valid because c joins both.
        # Greedy seed might not find the full set; exact QC must.
        ids=("a","b","c")
        e={frozenset(("a","c")),frozenset(("b","c"))}
        f=set()
        g=CompatibilityGraph.from_edges(ids,[tuple(p) for p in e])
        param={"numerator":1,"denominator":2}
        truth=oracle(ids,e,f,**param)
        assert frozenset(("a","b")) not in truth and frozenset(ids) in truth
        r=check(g,e,f,truth,100000,"pruned",**param)
        assert r.search.witness==ids and r.search.missing_pairs==(("a","b"),)
        # Reclassifying exactly that unknown pair as hard conflict forbids
        # the otherwise valid QC AND k-plex.
        f={frozenset(("a","b"))}
        g=CompatibilityGraph.from_edges(ids,[tuple(p) for p in e],[("a","b")])
        for param in ({"k":2},{"numerator":1,"denominator":2}):
            r=check(g,e,f,oracle(ids,e,f,**param),100000,"pruned",**param)
            assert len(r.search.witness)==2

    def test_actual_pruning_and_tamper(self):
        rng=random.Random(199)
        g,e,f=fixture(12,[rng.randrange(3) for _ in range(12*11//2)])
        truth=oracle(g.ids,e,f,k=2)
        r=check(g,e,f,truth,100000,"pruned",k=2)
        assert r.reduction_work>0 and (r.degree_removed+r.allowance_removed+r.rejected_branches)>0
        for tamper in (
            replace(r,seed_work=r.search.work+1),
            replace(r,mode="seeded"),
            replace(r,parameter=(3,)),
            replace(r,search=replace(r.search,epistemic_kind="fact")),
            replace(r,search=replace(r.search,witness=("v0","v0"))),
            replace(r,search=replace(r.search,missing_pairs=(("x","y"),))),
        ):
            assert not verify_relaxed_core(g,tamper,budget=100000,k=2)

    def test_invalid_parameters(self):
        g,e,f=fixture(2,[1])
        for p in ({"k":0},{"k":True},{"k":513},{"k":1,"numerator":1,"denominator":2},
                  {"numerator":0,"denominator":1},{"numerator":2,"denominator":1},
                  {"numerator":True,"denominator":1},{"numerator":1,"denominator":0},
                  {},{"k":2,"mode":"invalid"}):
            with self.assertRaises(ValueError):relaxed_core_max(g,1000,**p)
        for b in (True,-1,"3",3.1):
            with self.assertRaises(ValueError):relaxed_core_max(g,b,k=2)


if __name__=="__main__":
    unittest.main()

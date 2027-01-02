import os,itertools,unittest,random,math
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_distinct_sources import oracle,fixture
from .benchmark_observed_distinct_sources_random import make
from .benchmark_observed_source_capacity import deficient
from . import observed_source_stability as m
from .observed_conjunctive import _Meter
from .observed_source_capacity import _kuhn
from .observed_distinct_sources import SourceChoice

def max_mask(support):
    labels={}
    for a,g in enumerate(support):
        for x in g:labels[x]=labels.get(x,0)|(1<<a)
    possible={0}
    for _,mask in labels.items():
        nextset=set(possible)
        for t in possible:
            rem=mask&~t
            while rem:
                part=rem&-rem;rem^=part;nextset.add(t|part)
        possible=nextset
    return max(x.bit_count() for x in possible)

def raw_stability(w,q,brute=False):
    status,groups=oracle(w,q)
    if status=='unqualified_observed_pattern':return None,(),groups
    capacity=max_mask(groups);expected=[]
    for a,g in enumerate(groups):
        removed=tuple({} if j==a else s for j,s in enumerate(groups))
        essential=max_mask(removed)<capacity;allowed=[]
        for label,ids in g.items():
            rest=tuple({k:v for k,v in s.items() if k!=label} for s in removed)
            if 1+max_mask(rest)==capacity:allowed.append((label,frozenset(ids)))
        expected.append((essential,tuple(sorted(allowed))))
    if brute and math.prod(1+len(s) for s in groups)<=65536:
        best=-1;allowed=[set() for _ in groups];essential=[True]*len(groups)
        for t in itertools.product(*((None,)+tuple(s) for s in groups)):
            used=[g for g in t if g is not None]
            if len(set(used))!=len(used) or len(used)<best:continue
            if len(used)>best:best=len(used);allowed=[set() for _ in groups];essential=[True]*len(groups)
            for a,g in enumerate(t):
                if g is None:essential[a]=False
                else:allowed[a].add(g)
        assert best==capacity
        assert tuple((essential[a],tuple(sorted((g,frozenset(groups[a][g])) for g in allowed[a]))) for a in range(len(groups)))==tuple(expected)
    return capacity,tuple(expected),groups

def check(w,q,r,cap,truth=None):
    if truth is None:truth=raw_stability(w,q,True)
    capacity,expected,groups=truth
    assert r.work_units<=cap and not(r.global_fact_completeness or r.logical_proof or r.empirical_independence or r.identity_verified or r.execution_permitted or r.write_permitted or r.jointly_feasible_allowed_edges)
    if not r.qualified:
        assert r.allocation is None and not(r.occurrences or r.stability_independently_verified)
        return
    if capacity is None:
        assert r.status=='unqualified_observed_pattern' and r.allocation.capacity is None and not(r.occurrences or r.stability_independently_verified)
        return
    assert r.stability_independently_verified and r.allocation.capacity_independently_verified and r.allocation.capacity==capacity
    assert tuple(x.atom for x in r.occurrences)==tuple(range(len(groups)))
    actual=tuple((x.essential,tuple((g.source_group,frozenset(g.edge_ids)) for g in x.allowed)) for x in r.occurrences)
    assert actual==expected,(actual,expected)

class TestSourceStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_oracle_held_random(self):
        for j,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict','common_pool','disjoint_deficits')):
            for n in (2,3,5,8):
                w,q=deficient(self.c,885734+j*100+n,max(4,n),regime) if regime in ('common_pool','disjoint_deficits') else make(self.c,885734+j*100+n,n,regime)
                truth=raw_stability(w,q,True)
                for method in ('alternating','forced','forced_classes'):
                    r=m.qualify_source_stability(self.b,w,q,budget=1000000,method=method)
                    self.assertTrue(r.qualified,r.reason);check(w,q,r,1000000,truth)
                    for cap in (0,1,r.work_units-1,r.work_units):check(w,q,m.qualify_source_stability(self.b,w,q,budget=cap,method=method),cap,truth)
    def test_optional_not_intrinsic(self):
        w,q=fixture(self.c,877,8,'hall');r=m.qualify_source_stability(self.b,w,q,budget=1000000)
        self.assertEqual(r.allocation.capacity,7);self.assertEqual(sum(x.essential for x in r.occurrences),0)
        self.assertTrue(all(len(x.allowed)==7 for x in r.occurrences));check(w,q,r,1000000)
        w,q=fixture(self.c,877,8,'subset_hall');r=m.qualify_source_stability(self.b,w,q,budget=1000000)
        self.assertEqual(sum(x.essential for x in r.occurrences),5);check(w,q,r,1000000)
    def test_exhaustive_abstract_incidence_theorem(self):
        # Algorithmic algebraic check only, separate from actual HKB panels.
        for masks in itertools.product(range(1,8),repeat=3):
            groups=tuple({f'g{j}':(f'f{a}-{j}',) for j in range(3) if mask>>j&1} for a,mask in enumerate(masks))
            meter=_Meter(100000);R=_kuhn(groups,meter)
            base=SimpleNamespace(capacity=len(R),matched=tuple(SourceChoice(a,g,groups[a][g][0]) for g,a in R.items()))
            actual=m._alternating(groups,base,meter)
            self.assertEqual(actual,m._forced(groups,base,meter,False))
            self.assertEqual(actual,m._forced(groups,base,meter,True))
            self.assertEqual(actual,m._independent_replay(groups,base,meter))
    def test_tamper_stale(self):
        w,q=fixture(self.c,877,8,'rich');read=lambda w,q:m.qualify_source_stability(self.b,w,q,budget=1000000)
        r=read(w,q);self.assertTrue(r.stability_independently_verified)
        original=m._alternating
        def omit(*args):
            a=original(*args);return ((a[0][0],set()),)+a[1:]
        with patch.object(m,'_alternating',omit):self.assertEqual(read(w,q).status,'refused')
        def essential(*args):
            a=original(*args);return ((not a[0][0],a[0][1]),)+a[1:]
        with patch.object(m,'_alternating',essential):self.assertEqual(read(w,q).status,'refused')
        bad=w.revise(add=(self.c.Fact('new','foreign','x0','r0','x1','foreign'),))
        self.assertEqual(read(bad,q).status,'refused')
        self.assertEqual(read(w,replace(q,pattern=replace(q.pattern,scope_version='wrong'))).status,'refused')
if __name__=='__main__':unittest.main()

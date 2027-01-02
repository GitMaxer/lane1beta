import os,itertools,unittest,random
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import _Meter
from .test_observed_distinct_sources import oracle,fixture
from .test_observed_source_stability import max_mask
from .benchmark_observed_distinct_sources_random import make
from .benchmark_observed_source_capacity import deficient
from . import observed_source_resilience as m
METHODS=('subset_bitset','subset_incidence','flow_classes','flow_scalar')

def raw_resilience(w,q,brute=False):
    status,groups=oracle(w,q)
    if status=='unqualified_observed_pattern':return None,groups
    n=len(groups);labels=set().union(*(set(g) for g in groups))
    minimum=max(0,1+min(len(set().union(*(set(groups[a]) for a in aa)))-len(aa) for k in range(1,n+1) for aa in itertools.combinations(range(n),k)))
    if brute and len(labels)<=12:
        for k in range(len(labels)+1):
            found=False
            for cut in itertools.combinations(labels,k):
                after=tuple({g:ids for g,ids in s.items() if g not in cut} for s in groups)
                if max_mask(after)<n:found=True;break
            if found:
                assert minimum==k;break
    return minimum,groups

def check(w,q,r,cap,truth=None):
    if truth is None:truth=raw_resilience(w,q,True)
    minimum,groups=truth
    assert r.work_units<=cap and not(r.global_fact_completeness or r.logical_proof or r.empirical_independence or r.identity_verified or r.execution_permitted or r.write_permitted or r.deletion_permitted)
    if not r.qualified:
        assert r.allocation is None and r.minimum_removals is None and r.guaranteed_safe_deletions is None and r.witness is None and not r.resilience_independently_verified
        return
    if minimum is None:
        assert r.status=='unqualified_observed_pattern' and r.allocation.capacity is None and r.minimum_removals is None and r.witness is None and not r.resilience_independently_verified
        return
    assert r.resilience_independently_verified and r.minimum_removals==minimum and r.allocation.capacity_independently_verified
    assert r.guaranteed_safe_deletions==(minimum-1 if minimum else None)
    assert r.distinct_labels_considered==len(set().union(*(set(g) for g in groups)))
    assert r.independent_subsets_checked==((1<<len(groups))-1 if minimum else 0)
    proof=r.witness;A=proof.hall_atoms;N=set().union(*(set(groups[a]) for a in A))
    assert len(set(A))==len(A)>0 and N==set(proof.neighborhood)
    cut=set(proof.removed_labels);assert len(cut)==len(proof.removed_labels)==minimum and cut<=N
    assert len(N-cut)<len(A)
    assert max_mask(tuple({g:ids for g,ids in s.items() if g not in cut} for s in groups))<len(groups)

class TestSourceResilience(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_fresh_and_cap(self):
        for j,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict','common_pool','disjoint_deficits')):
            for n in (2,3,5,8):
                w,q=deficient(self.c,885734+j*100+n,max(4,n),regime) if regime in ('common_pool','disjoint_deficits') else make(self.c,885734+j*100+n,n,regime)
                truth=raw_resilience(w,q,True)
                for method in METHODS:
                    r=m.qualify_source_resilience(self.b,w,q,budget=1000000,method=method)
                    self.assertTrue(r.qualified,r.reason);check(w,q,r,1000000,truth)
                    for cap in (0,1,r.work_units-1,r.work_units):check(w,q,m.qualify_source_resilience(self.b,w,q,budget=cap,method=method),cap,truth)
    def test_rich_already_deficit_and_missing(self):
        w,q=fixture(self.c,177,8,'rich');r=m.qualify_source_resilience(self.b,w,q,budget=1000000)
        self.assertEqual((r.minimum_removals,r.guaranteed_safe_deletions),(5,4));check(w,q,r,1000000)
        w,q=fixture(self.c,177,8,'hall');r=m.qualify_source_resilience(self.b,w,q,budget=1000000)
        self.assertEqual((r.minimum_removals,r.guaranteed_safe_deletions),(0,None));check(w,q,r,1000000)
        w,q=fixture(self.c,177,8,'missing');r=m.qualify_source_resilience(self.b,w,q,budget=1000000)
        self.assertIsNone(r.minimum_removals);self.assertEqual(r.status,'unqualified_observed_pattern')
    def test_tamper_stale(self):
        w,q=fixture(self.c,177,8,'rich');read=lambda w,q:m.qualify_source_resilience(self.b,w,q,budget=1000000)
        r=read(w,q);self.assertTrue(r.resilience_independently_verified)
        with patch.object(m,'_subset_bitset',return_value=(0,1)):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_subset_bitset',return_value=(4,1)):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_witness',return_value=replace(r.witness,removed_labels=('foreign',)+r.witness.removed_labels[1:])):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_witness',return_value=replace(r.witness,neighborhood=r.witness.neighborhood[:-1])):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_witness',return_value=replace(r.witness,hall_atoms=(0,0))):self.assertEqual(read(w,q).status,'refused')
        bad=w.revise(add=(self.c.Fact('new','foreign','x0','r0','x1','foreign'),))
        self.assertEqual(read(bad,q).status,'refused')
        self.assertEqual(read(w,replace(q,pattern=replace(q.pattern,scope_version='wrong'))).status,'refused')
    def test_exhaustive_abstract_incidence(self):
        # Separate algebraic theorem test on all nonempty 3x3 incidence maps.
        for masks in itertools.product(range(1,8),repeat=3):
            groups=tuple({f'g{j}':(f'f{a}-{j}',) for j in range(3) if mask>>j&1} for a,mask in enumerate(masks))
            meter=_Meter(100000);a=m._subset_bitset(groups,meter)
            self.assertEqual(a[0],m._subset_incidence(groups,meter)[0])
            self.assertEqual(a[0],m._flow(groups,meter,True)[0])
            self.assertEqual(a[0],m._flow(groups,meter,False)[0])
            self.assertEqual(a[0],m._independent_bound(groups,meter)[0][0])
if __name__=='__main__':unittest.main()

import os,itertools,unittest
from dataclasses import replace
from unittest.mock import patch
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .test_observed_distinct_sources import fixture,oracle
from .benchmark_observed_distinct_sources_random import make
from . import observed_source_capacity as m

def capacity_oracle(w,q):
    status,support=oracle(w,q)
    if status=='unqualified_observed_pattern':return None,support
    # General Hall deficit identity; independently evaluate every subset.
    n=len(support);deficit=max((len(aa)-len(set().union(*(set(support[a]) for a in aa))) for k in range(n+1) for aa in itertools.combinations(range(n),k)),default=0)
    return n-deficit,support

def check(w,q,r,cap):
    expect,support=capacity_oracle(w,q)
    assert r.work_units<=cap and not(r.global_fact_completeness or r.logical_proof or r.empirical_independence or r.identity_verified or r.execution_permitted or r.write_permitted)
    if not r.qualified:
        assert r.capacity is None and r.shortage is None and not(r.matched or r.cover or r.unmatched_atoms or r.slots or r.current_edges or r.capacity_independently_verified)
        return
    if expect is None:
        assert r.status=='unqualified_observed_pattern' and r.capacity is None and r.shortage is None and not(r.matched or r.cover or r.unmatched_atoms or r.capacity_independently_verified)
        return
    assert r.status=='exact_source_label_capacity' and r.capacity_independently_verified and r.capacity==expect and r.shortage==len(support)-expect
    assert len({c.atom for c in r.matched})==len({c.source_group for c in r.matched})==len(r.matched)==expect
    assert all(c.edge_id in support[c.atom][c.source_group] for c in r.matched)
    assert set(r.unmatched_atoms)==set(range(len(support)))-{c.atom for c in r.matched}
    assert r.cover and len(r.cover.atoms)+len(r.cover.source_groups)==expect
    assert all(a in r.cover.atoms or g in r.cover.source_groups for a,s in enumerate(support) for g in s)

class TestSourceCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def test_exact_capacity_all_modes(self):
        for j,regime in enumerate(('dense_hall','sparse_hall','guaranteed','dense_guaranteed','random','filtered','missing','conflict','strict')):
            for n in (2,3,5,8):
                w,q=make(self.c,781924+j*100+n,n,regime)
                for method in ('kuhn','kuhn_free_first','hopcroft_karp','subset_dp'):
                    r=m.qualify_source_capacity(self.b,w,q,budget=1000000,method=method)
                    self.assertTrue(r.qualified,r.reason);check(w,q,r,1000000)
                    for cap in (0,1,r.work_units-1,r.work_units):check(w,q,m.qualify_source_capacity(self.b,w,q,budget=cap,method=method),cap)
    def test_equal_cover_guard_and_stale(self):
        w,q=fixture(self.c,773,8,'hall');read=lambda w,q:m.qualify_source_capacity(self.b,w,q,budget=1000000)
        r=read(w,q);self.assertEqual((r.capacity,r.shortage),(7,1))
        with patch.object(m,'_cover',return_value=m.SourceVertexCover((),())):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_cover',return_value=replace(r.cover,source_groups=('foreign',)+r.cover.source_groups[1:])):self.assertEqual(read(w,q).status,'refused')
        with patch.object(m,'_kuhn',return_value={}):self.assertEqual(read(w,q).status,'refused')
        bad=w.revise(add=(self.c.Fact('new','foreign','x0','r0','x1','foreign'),))
        self.assertEqual(read(bad,q).status,'refused')
        self.assertEqual(read(w,replace(q,pattern=replace(q.pattern,scope_version='wrong'))).status,'refused')
    def test_maximum_not_early_deficit(self):
        w,q=fixture(self.c,773,8,'subset_hall');r=m.qualify_source_capacity(self.b,w,q,budget=1000000);check(w,q,r,1000000)
        self.assertEqual(r.shortage,1);self.assertEqual(r.capacity,7)
        w,q=fixture(self.c,773,8,'missing');r=m.qualify_source_capacity(self.b,w,q,budget=1000000);self.assertIsNone(r.capacity);self.assertEqual(r.status,'unqualified_observed_pattern')
if __name__=='__main__':unittest.main()

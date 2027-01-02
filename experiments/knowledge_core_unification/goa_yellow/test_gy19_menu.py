"""Public explicit structural alternatives and bounded recurrent diagnostics."""
import os
from dataclasses import replace
import gzip,hashlib,json
from pathlib import Path
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .test_navigation_clarification import fixture
from .law_catalog import caller_catalog_pin,select_laws_scan
from .cognitive_menu import (dispatch,GraphIntent,FocusTopKIntent,
                             ClarificationSequenceIntent,HypothesisRefinementIntent)
from .clarification_depth_sequence import DepthOffer,clarify_depth_sequence
from .hypothesis_refinement import refine,RefinementBudget
from .extraction import GraphRequest
from .proofs import Query

@pytest.fixture
def actual():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('actual pinned HKB required')
    h=load_core(path);return h,bind_hkb_read(h.read)

def test_depth_sequence_capped_exact(actual):
    h,b=actual;w,n,batch,menu=fixture(h,987701,kind='trap')
    offers=(DepthOffer(1,'bounded_exact',30000),DepthOffer(2,'bounded_exact',30000),DepthOffer(3,'bounded_exact',30000))
    i=ClarificationSequenceIntent(n,menu,offers)
    for cap in (0,4096,32768,200000):
        r=dispatch(w,i,budget=cap,hkb_binding=b,navigation=batch)
        expected=clarify_depth_sequence(b,w,n,batch,menu=menu,offers=offers,total_work_units=cap)
        assert r.result==expected and r.charged==expected.work_units<=cap and not r.execution_permitted
    assert r.result.best_stage is not None and not r.result.identity_verified
    with pytest.raises(ValueError):replace(i,offers=offers[::-1])

def test_focused_and_hard_interval_public(actual):
    h,b=actual
    w=h.Map({'a':'T','b':'T','c':'T','d':'T'},
            (h.Role('f','T','T',True),h.Role('r','T','T',False)),
            (h.Fact('p1','C','a','f','b','g1'),h.Fact('p2','C','a','f','c','g2'),
             h.Fact('p3','C','a','r','d','g1'),h.Fact('p4','C','a','r','d','g2')))
    q=GraphRequest('owner',w.version,'C',('f','r'),subjects=('a',),expected_scope_version=w.scope_versions['C'])
    for method in ('topology','forced_source','forced_full'):
        i=FocusTopKIntent(q,('a','f'),top_k=2,method=method)
        for cap in (0,64,256,1024,100000):
            r=dispatch(w,i,budget=cap,hkb_binding=b)
            assert r.charged<=cap and not r.execution_permitted
            if r.result is not None:
                assert r.result.epistemic_kind=='competing_structural_hypotheses'
                assert r.independently_certified==r.result.ranking_complete
        assert r.status=='conditional_structural_rank_complete' and {a.object for a in r.result.alternatives}=={'b','c'}
        assert dispatch(w,i,budget=100000,hkb_binding=replace(b)).status=='refused'
    with pytest.raises(ValueError):FocusTopKIntent(q,('a','f'),top_k=17)
    for purpose in ('kplex_interval','quasiclique_interval'):
        for method in ('hard_cover','disjoint_cover'):
            i=GraphIntent(q,purpose,method)
            for cap in (0,64,256,1024,100000):
                r=dispatch(w,i,budget=cap,hkb_binding=b)
                assert r.charged<=cap and not r.execution_permitted
                if r.result is not None:assert r.result.epistemic_kind=='hypothesis' and r.result.L<=3<=r.result.U
            assert r.status=='relaxed_hypothesis_interval'

def test_hypothesis_refinement_public_fresh_vs_prior(actual):
    h,b=actual
    w=h.Map({x:'T' for x in ('a','b','c','d')},tuple(h.Role(r,'T','T',False) for r in ('p','q','h')),
        (h.Fact('p','C','a','p','b','s1'),h.Fact('q','C','b','q','c','s2'),h.Fact('missing','other','a','p','d','s3')))
    laws=(h.Law('walk',('p','q'),'h'),h.Law('direct',('p',),'h'))
    def make(w,prior=None,method='greedy'):
        p,_=caller_catalog_pin(b,w,laws,owner='owner',context='C')
        s=select_laws_scan(b,w,laws,p,'h');return HypothesisRefinementIntent(p,laws,s,Query('a','h'),method,prior)
    i=make(w)
    for cap in (0,128,4096,100000):
        r=dispatch(w,i,budget=cap,hkb_binding=b)
        expect=refine(b,w,laws,i.pin,i.selection,i.query,budget=replace(i.limits,max_work_units=min(cap,i.limits.max_work_units)),method=i.method)
        assert r.result==expect and r.charged==expect.work<=cap and not r.execution_permitted
    assert r.result.complete
    changed=w.revise(retract=('q',))
    old=r.result
    assert dispatch(changed,i,budget=100000,hkb_binding=b).status=='refused'
    j=make(changed,old,'prior_cost')
    r=dispatch(changed,j,budget=100000,hkb_binding=b)
    fresh=dispatch(changed,make(changed),budget=100000,hkb_binding=b)
    assert r.result.complete and fresh.result.complete and r.result.values==fresh.result.values
    assert not r.result.hkb_write_permitted

def test_lossless_benchmark_archive_manifest():
    p=Path(__file__).parent
    for row in json.loads((p/'GY19_BENCHMARK_ARCHIVES.json').read_text()):
        compressed=(p/row['archive_name']).read_bytes()
        assert len(compressed)==row['compressed_bytes']
        assert hashlib.sha256(compressed).hexdigest()==row['compressed_sha256']
        raw=gzip.decompress(compressed)
        assert len(raw)==row['raw_bytes']
        assert hashlib.sha256(raw).hexdigest()==row['raw_sha256']

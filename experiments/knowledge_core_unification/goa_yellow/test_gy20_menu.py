"""Public explicit source diagnostic/role read and structural source-set rank."""
import os
from dataclasses import replace
import gzip,hashlib,json
from pathlib import Path
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .cognitive_menu import (dispatch,MultiRoleReadIntent,SourceCutsIntent,FocusSourceTopKIntent,EvidenceSequenceIntent)
from .navigation_multirole import read_multirole_navigation
from .nested_source_cuts import minimal_source_cuts,CutBudget
from .evidence_source_sequence import EvidenceOffer,plan_evidence_sequence
from .extraction import GraphRequest

@pytest.fixture
def actual():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('actual pinned HKB required')
    h=load_core(path);return h,bind_hkb_read(h.read)

def test_multirole_public_exact(actual):
    from .test_navigation_multirole import fixture
    h,b=actual;w,t,n=fixture(h,987801,nroles=4)
    for method in ('union','per_role'):
        i=MultiRoleReadIntent(t,method)
        for cap in (0,4096,32768,200000):
            direct=read_multirole_navigation(b,w,t,n,budget=cap,method=method)
            r=dispatch(w,i,budget=cap,hkb_binding=b,navigation=n)
            assert r.result==direct and r.charged==direct.work_units<=cap and not r.execution_permitted
        assert r.result.complete_all_roles and not r.result.identity_verified

def test_source_exclusion_public_current_and_cap(actual):
    from .test_nested_source_cuts import make
    h,b=actual;w,q,laws=make(h);pin,_=caller_catalog_pin(b,w,laws,owner='owner',context='scope')
    catalog=issue_law_catalog(b,w,laws,pin).catalog
    i=SourceCutsIntent(pin,catalog,laws,q,'c',limits=CutBudget(max_cut_size=2))
    for cap in (0,256,4096,1000000):
        direct=minimal_source_cuts(w,q,target='c',binding=b,catalog=catalog,pin=pin,laws=laws,total_work_units=cap,cut_budget=i.limits)
        r=dispatch(w,i,budget=cap,hkb_binding=b)
        assert r.result==direct and r.charged==direct.work<=cap and not r.execution_permitted
    assert r.result.complete and r.result.cuts
    assert not r.result.hkb_support_qualified and not r.result.write_permitted
    assert dispatch(w.revise(retract=('f0',)),i,budget=1000000,hkb_binding=b).status=='refused'

def test_explicit_evidence_sequence_public_current(actual):
    from .test_nested_source_independence import fixture
    h,b=actual;w,laws,q=fixture(h,safe=True);pin,_=caller_catalog_pin(b,w,laws,owner='owner',context='scope')
    offers=(EvidenceOffer('source',100000),EvidenceOffer('frontier',100000))
    i=EvidenceSequenceIntent(pin,laws,q,offers)
    for cap in (0,4096,32768,200000):
        d=plan_evidence_sequence(b,w,q,pin=pin,laws=laws,offers=offers,total_work_units=cap)
        r=dispatch(w,i,budget=cap,hkb_binding=b)
        assert r.result==d and r.charged==d.work_units<=cap and not r.execution_permitted
    assert r.result.best_frontier is not None and not r.result.hkb_support_qualified

def test_source_set_topk_public_explicit(actual):
    h,b=actual
    w=h.Map({'a':'T','b':'T','c':'T','d':'T'},
            (h.Role('f','T','T',True),h.Role('r','T','T',False)),
            (h.Fact('p1','C','a','f','b','g1'),h.Fact('p2','C','a','f','c','g2'),
             h.Fact('p3','C','a','f','b','g3'),h.Fact('p4','C','a','r','d','g2')))
    q=GraphRequest('owner',w.version,'C',('f','r'),subjects=('a',),expected_scope_version=w.scope_versions['C'])
    for method in ('topology_heap','topology_dp','forced_source_heap'):
        i=FocusSourceTopKIntent(q,('a','f'),top_k=4,method=method)
        for cap in (0,64,256,1024,100000):
            r=dispatch(w,i,budget=cap,hkb_binding=b)
            assert r.charged<=cap and not r.execution_permitted
            if r.result is not None:
                assert r.result.epistemic_kind=='competing_structural_hypotheses'
                assert r.independently_certified==r.result.ranking_complete
        assert r.result.ranking_complete and len({(a.object,a.sources) for a in r.result.alternatives})==len(r.result.alternatives)
        assert dispatch(w,i,budget=100000,hkb_binding=replace(b)).status=='refused'

def test_lossless_archive_and_external_source_pin_metadata():
    p=Path(__file__).parent
    for row in json.loads((p/'GY20_BENCHMARK_ARCHIVES.json').read_text()):
        compressed=(p/row['archive_name']).read_bytes()
        assert len(compressed)==row['compressed_bytes'] and hashlib.sha256(compressed).hexdigest()==row['compressed_sha256']
        raw=gzip.decompress(compressed)
        assert len(raw)==row['raw_bytes'] and hashlib.sha256(raw).hexdigest()==row['raw_sha256']
    pins=json.loads((p/'U16_TRANSFER_SOURCE_PINS.json').read_text())
    assert pins['commit']=='8cfbb195f8884e46a73074b7478d3adc4c03ca13' and len(pins['files'])==62

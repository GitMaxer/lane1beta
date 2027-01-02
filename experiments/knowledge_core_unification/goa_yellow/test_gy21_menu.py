"""Public explicit context/cut routes and opt-in fast facade full fallback."""
import os
from dataclasses import replace
import gzip,hashlib,json
from pathlib import Path
import pytest
from .benchmark_proofs_hkb import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .cognitive_menu import dispatch,ContextReadIntent,RecursiveSourceCutsIntent
from .fast_menu import dispatch as fast_dispatch
from .context_comparison import read_context_comparison
from .context_comparison_groups import ContextPairRequest,read_context_comparison_groups,read_context_requested_pairs
from .recursive_source_cuts import recursive_source_cuts
from .nested_source_cuts import CutBudget

@pytest.fixture
def actual():
    path=os.environ.get('GOA_HKB_CORE_PATH')
    if not path:pytest.skip('actual pinned HKB required')
    h=load_core(path);return h,bind_hkb_read(h.read)

def test_context_public_current_exact_modes(actual):
    from .test_context_comparison import fixture
    h,b=actual;w,t=fixture(h,987901,nsubjects=3,nroles=2,nscopes=3,kind='source_only')
    req=(ContextPairRequest(t.subjects[0],t.scopes[0].constraints[0],t.scopes[0].context,t.scopes[1].context),)
    for mode,requests in (('full_pairs',None),('groups',None),('groups',req),('requested_pairs',req)):
        i=ContextReadIntent(t,mode=mode,pair_requests=requests)
        for cap in (0,128,4096,100000):
            if mode=='full_pairs':d=read_context_comparison(b,w,t,budget=cap)
            else:
                op=read_context_comparison_groups if mode=='groups' else read_context_requested_pairs
                d=op(b,w,t,budget=cap,pair_requests=requests)
            r=dispatch(w,i,budget=cap,hkb_binding=b)
            assert r.result==d and r.charged==d.work_units<=cap and not r.execution_permitted
        assert r.result.complete_all_slots and not r.result.cross_scope_truth and not r.result.temporal_order_inferred
        assert fast_dispatch(w,i,budget=100000,hkb_binding=b)==r

def test_recursive_source_cut_public_exact_current(actual):
    from .test_recursive_source_cuts import make
    h,b=actual;w,q,laws=make(h,fit=False);pin,_=caller_catalog_pin(b,w,laws,owner='owner',context='scope')
    for method in ('symbolic','implicit','exhaustive'):
        i=RecursiveSourceCutsIntent(pin,laws,q,'c',limits=CutBudget(max_cut_size=2),method=method,linear_mode='auto')
        for cap in (0,128,4096,1000000):
            d=recursive_source_cuts(b,w,pin,q,laws,target='c',total_work_units=cap,cut_budget=i.limits,method=method,linear_mode='auto')
            r=dispatch(w,i,budget=cap,hkb_binding=b)
            assert r.result==d and r.charged==d.work<=cap and not r.execution_permitted
        assert r.result.complete and not r.result.hkb_support_qualified and not r.result.write_permitted
        assert fast_dispatch(w,i,budget=1000000,hkb_binding=b)==r
        assert dispatch(w.revise(retract=('f0',)),i,budget=1000000,hkb_binding=b).status=='refused'

def test_archive_manifest_exact():
    p=Path(__file__).parent
    for row in json.loads((p/'GY21_BENCHMARK_ARCHIVES.json').read_text()):
        z=(p/row['archive_name']).read_bytes()
        assert len(z)==row['compressed_bytes'] and hashlib.sha256(z).hexdigest()==row['compressed_sha256']
        raw=gzip.decompress(z)
        assert len(raw)==row['raw_bytes'] and hashlib.sha256(raw).hexdigest()==row['raw_sha256']

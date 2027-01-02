import os,json
from pathlib import Path
import pytest
from .witness import load_pinned,run,PINS

def check(r):
    assert r['yellow_head']==PINS['yellow_head']and r['hkb_ultimate_head']==PINS['hkb_ultimate_head']
    assert len(r['rows'])==3 and not r['source_identity_verified']and not r['production_association_permitted']and r['native_ticks']==0
    for row in r['rows']:
        assert row['geometric_winner_unchanged_after_revoke']
        cases=row['cases'];assert len(cases)==16
        for k in ('full_same','full_ambiguous_geometry_same'):
            a=cases[k];assert a['status']=='detached_conditional_agreement'and tuple(a['conditional_values'])==('x',)
            assert a['orange_scope_complete']and a['yellow_complete']and a['yellow_qualified']
        for k,a in cases.items():
            assert not a.get('execution_permitted',False)and not a.get('production_association_permitted',False)and not a.get('source_identity_verified',False)
            if k not in ('full_same','full_ambiguous_geometry_same','independent_yellow_same'):assert not a.get('conditional_values')
        assert cases['lazy_same_blocked']['orange_unread']>0 and cases['lazy_same_blocked']['yellow_status'] is None
        assert cases['unread_loser_revoke_full']['orange_status']=='partial_scope'
        assert cases['full_ambiguous_geometry_same']['orange_status']=='ambiguous_geometry'
        assert cases['omitted_alternative']['status']=='explicit_selected_inventory_mismatch'
        assert cases['map_clone']['orange_calls']==cases['map_aba']['orange_calls']==cases['orange_clone']['orange_calls']==0

def test_stored_exact_fixture_boundary():
    r=json.loads((Path(__file__).parent/'RESULTS.json').read_text());check(r)
    assert r['actual_imported_module_pins']['logical_alternatives.py']==PINS['yellow_files']['logical_alternatives.py']

def test_actual_pinned_yellow_gy17_current_scope():
    h=os.environ.get('G59_HKB_CORE');y=os.environ.get('G59_YELLOW_SOURCE')
    if not h or not y:pytest.skip('independently supplied exact GY17/HKB source required')
    h,m,used=load_pinned(h,y);r=run(h,m);check(r)
    assert len(used)==30

"""Pinned actual interface test opt-in; archive schema invariant portable."""
import json,os
from pathlib import Path
import pytest
from .witness import load,run_pair


def test_stored_exact_schema_matrix_no_production_association():
    p=Path(__file__).parent/'RESULTS.json';r=json.loads(p.read_bytes())
    assert r['schemas']['Fact']==['key','scope','subject','role','obj','source','origin']
    assert r['schemas']['ObservedSourceClaim']==['fact','native','event','observed_event_receipt']
    assert 'clock_incarnation'in r['schemas']['PhysicalSessionCut']and 'epoch'in r['schemas']['RecursiveAssociationBatch']
    assert len(r['rows'])==2 and all(len(x['refusals'])==12 for x in r['rows'])
    for x in r['rows']:
        assert x['same_content_clone_version_equal']and x['aba_version_equal']and x['label_coincidence_only']
        for k in ('matrix','map_after_source_revision'):
            y=x[k];assert y['status']=='separate_current_observations_no_production_association'and not y['source_identity_joined']and not y['production_association_permitted']and not y['execution_permitted']
    assert r['native_ticks']==r['graph_search_calls']==0


def test_pinned_actual_u16_core_and_latest_yellow_missing_producer_refused():
    h=os.environ.get('N20_HKB_CORE');y=os.environ.get('N20_YELLOW_SOURCE')
    if not h or not y:pytest.skip('independently supplied exact HKB-U16/Yellow source files required; not vendored')
    core,modules=load(h,y);r=run_pair(core,modules,28461)
    assert r['actual_u16_map_type']=='Map'and r['same_content_clone_version_equal']and r['aba_version_equal']
    assert len(r['refusals'])==12 and r['refusals']['yellow_observed_source_claim_missing']=='ValueError: explicit current observed source claim required'
    assert r['refusals']['yellow_recursive_association_missing_producer']=='ValueError: independent current recursive source/cut authority required'
    assert r['refusals']['yellow_physical_sidecar_missing_current_cut']=='ValueError: explicit current native physical owner cut required'
    assert not r['matrix']['production_association_permitted']and r['native_ticks']==r['graph_search_calls']==0

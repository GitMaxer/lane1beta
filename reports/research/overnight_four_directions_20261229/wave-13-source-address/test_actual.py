import json
from pathlib import Path
import pytest
HERE=Path(__file__).parent

@pytest.mark.parametrize('seed',[153,154])
def test_instrumented_capture_reproduces_earlier_physical_run(seed):
    a=json.loads((HERE.parent/'overnight-wave12-ca3-competition'/f'scale_{seed}.json').read_text())['result']
    b=json.loads((HERE/f'address_scale_{seed}.json').read_text())['result']
    assert a['rows']==b['rows'] and a['checkpoints']==b['checkpoints']
    assert len(b['queries'])==len(a['queries'])==15
    for x,y in zip(b['queries'],a['queries']):assert {k:v for k,v in x.items() if k not in ('query_codes_native','query_codes_aux','mismatch')}==y

@pytest.mark.parametrize('seed',[155,156])
def test_actual_structural_source_distinct_and_byte_invariant(seed):
    r=json.loads((HERE/f'struct_{seed}.json').read_text())['result'];assert r['distinct']['detail']['population']==32
    assert len({q['source_sha'] for q in r['rows']})==32
    v=[s for s in json.loads((HERE/'segmentation.json').read_text()) if s['seed']==seed]
    assert len(v)==32 and all(q['actual_owner_ref_equal'] for q in v)

@pytest.mark.parametrize('seed',[159,160])
def test_actual_owner_ledger_lifecycle(seed):
    d=next(x for x in json.loads((HERE/'ledger.json').read_text())['runs'] if x['seed']==seed)
    assert d['owners']==7 and len(d['checks'])==13
    by={v['name']:v['result'] for v in d['checks']}
    assert by['same_bytes_alt_segmentation_ambiguous']==[None,'ambiguous']
    assert by['DHT independent eviction']==[None,'stale']
    assert by['resident independent eviction']==[None,'stale']
    assert by['candidate population mutation']==[None,'stale_candidate']
    assert by['atomic rebuild unique'][1]=='admitted'

def validate_live(rows):
    for q in rows:
        assert any(c['top_k']==5 for c in q['calls'])
        for c in q['calls']:
            if c['top_k']==5:
                e=next(e for e in q['events'] if e['tick']==c['tick'])
                assert e['recalled']==c['chosen']['top_episode_ids']
            if q['arm'] in ('literal_guard','packed_guard'):
                if q['kind']!='known':assert not c['chosen']['top_episode_ids']
                else:assert c['chosen']['top_episode_ids'] in ([],q['expected'])
                if q['arm']=='literal_guard':assert c['dual_cost']<=c['dual_budget']

@pytest.mark.parametrize('seed',[157,158])
def test_actual_live_literal_guard(seed):
    d=json.loads((HERE/f'live_struct_{seed}.json').read_text())['result'];validate_live(d['rows'])
    assert d['owners']==34
    assert any(q['kind']=='ambiguous' for q in d['rows'])

def test_actual_live_alternate_segmentation_ambiguity():
    for d in json.loads((HERE/'ledger_live.json').read_text())['runs']:
        validate_live(d['rows'])
        for q in d['rows']:
            if q['arm']=='literal_guard' and q['kind']=='ambiguous':
                assert all(c['reason']=='ambiguous' for c in q['calls'])

def test_actual_live_packed():
    d=json.loads((HERE/'packed_live.json').read_text())['result'];validate_live(d['rows'])
    assert d['owners']==34
    for q in d['rows']:
        if q['arm']=='packed_guard':
            assert all(c['packed_scans']==34 for c in q['calls'])

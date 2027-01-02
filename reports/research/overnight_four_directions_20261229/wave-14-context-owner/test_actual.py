"""Archived real receipts: regression contracts, not independent new experiments."""
import json
from pathlib import Path
import pytest
from summarize import summarize,primary,direct,retained,voteowners,same_replay
D=Path(__file__).parent
def run(f):return json.loads((D/f).read_text())['result']
@pytest.mark.parametrize('f',['context_164.json','context_165.json','context_166.json','event_168.json','event_169.json'])
def test_all_actual_known_and_negative(f):
    r=run(f);s=summarize(r)
    for arm in ('fixed','chem'):
        a=s['arms'][arm];assert a['known_direct']==a['known_retained']==a['known']
        assert a['negative_direct']==a['negative_retained']==a['wrong_direct']==0
        assert s['matched'][arm]['source_physical']==2*s['groups']
        assert a['no_primary']==0
@pytest.mark.parametrize('f',['context_165.json','context_166.json','event_168.json','event_169.json'])
def test_actual_pool_c_ancestry(f):
    s=summarize(run(f))
    for arm in ('fixed','chem'):
        a=s['arms'][arm];assert a['evidence_available']==a['queries']
        assert a['positive_target']>0 and a['positive_wrong']==a['positive_negative']==0
        assert a['positive_target']>=s['arms']['stock']['positive_target']
def test_scale_late_cannot_recover_truncated():
    s=summarize(run('context_166.json'))['arms']['stock'];assert s['rank']['late']['top5']==15
    assert s['rank']['fixed']['top5']==s['known']==37
@pytest.mark.parametrize('f',['event_168.json','event_169.json'])
def test_public_interval_not_fake_tick_adjacency(f):
    a=run(f)
    for w in a['owners']:
        p,q=w['history'];assert p['end']+1==q['start'] and q['end']+1==w['onset']
        assert p['end']>p['start'] and q['end']>q['start']
        assert [x['tick'] for x in p['frames']]==list(range(p['start'],p['end']+1))
        assert [x['role'] for x in p['frames'][:2]]==['source','motor']
    for r in a['queries']:
        if r['variant']=='gap':assert not r['receipt_history']
        if r['target'] is not None:assert r['receipt_history']
def test_real_public_distinct_first_tokens_not_acquired():
    for f in ('event_168.json','event_169.json'):
        s=summarize(run(f))
        for a in s['arms'].values():assert len(a['decoder_target_tokens'])==2 and a['decoder_first_target']==0
        assert all(r['decoder']==[50256] for r in run(f)['queries'] if r['target'] is not None)
def test_lifecycle_and_batch():
    l=run('lifecycle.json');assert len(l['checks'])==18
    b=run('batch.json');assert b['candidate_comparisons']==216 and len(b['checks'])==12
def test_observed_occurrence_not_new_owner():
    runs=json.loads((D/'occurrences.json').read_text())['runs']
    for r in runs:
        assert r['attempts']==6 and r['owners']==3
        assert sum(x['classification']=='exact_duplicate_refused' for x in r['data'])==3
        assert all(x['terminal_store_observed'] and x['sll']==2 for x in r['data'])
        assert len({x['store']['context_sha'] for x in r['data']})==6
        assert r['checks'][1]['result']==[None,'ambiguous']
        assert r['checks'][-1]['result'][1]=='admitted_observed_association'
def test_detached_noise_calibration_and_negative():
    data=json.loads((D/'noise_summary.json').read_text());assert data['calibration']['selected_delta']==0
    for r in data['results']:
        a=r['all']['arms'];assert a['fixed']['top5']==a['low']['top5']==a['high']['top5']==a['band0']['top5']
    assert data['results'][-1]['all']['arms']['fixed']['top5']<data['results'][-1]['all']['n']
def test_occurrence_live_before_after_conflict():
    r=run('occurrence_live.json');assert r['attempts']==5 and r['owners']==3
    a=[x for x in r['queries'] if x['arm']=='occurrence'];known=[x for x in a if x['target'] is not None];neg=[x for x in a if x['target'] is None]
    assert len(known)==3 and len(neg)==5
    assert all(direct(x)=={x['target']} for x in known)
    assert all(not direct(x) and not voteowners(x) for x in neg)
    assert sum(x['target'] in voteowners(x) for x in known)==2
    assert any(primary(x)['reason']=='ambiguous' for x in neg)
def test_public_bpe_exact():
    r=json.loads((D/'public_bpe.json').read_text())
    assert r['n']==288 and r['unique']==10 and len(r['rows'])==288
def test_instrumented_replay_exact():
    a=run('context_164.json');b=run('replay/context_164.json')
    assert same_replay(a,b)
    s=summarize(b);assert s['arms']['fixed']['evidence_available']==82
    assert s['arms']['fixed']['positive_target']==53 and s['arms']['fixed']['positive_wrong']==0

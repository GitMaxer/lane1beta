"""Offline replay checks on the actual new runtime archives, not simulated neural state."""
import collections,hashlib,json,os
from pathlib import Path
import pytest
from frame import witness,canonical,key
from history_role import resolve_with_history
from witness import validated
from event_receipt import event_key
from literal_ledger import source_from_key
from receipt import classify
from layout import raw
ROOT=Path(__file__).parent
FILES=['role_193.json','role_194.json','history_193.json','history_180_public.json']
if os.environ.get('WAVE19_RECOVERY','')=='1':FILES+=['role_193_recovery.json','role_194_recovery.json']
@pytest.fixture(scope='module')
def vocab():return {v:k for k,v in json.loads((ROOT.parent/'lane-web-r2-assets/data/gpt2/vocab.json').read_text()).items()}
@pytest.fixture(scope='module',params=FILES)
def archive(request):
    p=ROOT/request.param
    assert p.exists(),str(p)
    z=json.loads(p.read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b';assert z['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
    return request.param,z['result']

def test_actual_writer_role_source(archive,vocab):
    name,r=archive;counts=collections.Counter();assert r['projector_before']==r['projector_after']
    for o in r['owners']:
        assert o['accepted'] and o['sll']==0 and o['projector_before']==o['projector_after']
        source,ids=source_from_key(vocab,o['key']);assert source==o['source'].encode()
        hist=(event_key if r['event_mode'] else validated)(o['history'],o['onset'],vocab);assert hist is not None
        frame,why=resolve_with_history(o['source'],vocab,list(ids),o['history'],o['onset'],r['event_mode']) if name.startswith('history') else witness(o['source'],vocab,list(ids))
        assert list(frame['frame'])==o['declared_frame'];assert frame['source_sha']==hashlib.sha256(source).hexdigest();counts[key(frame['frame'],hist)]+=1
    assert sorted(counts.values())==[1,1,1,1,1,2,2]

def test_actual_motor_evidence(archive,vocab):
    _,r=archive;sc=collections.Counter(o['source'] for o in r['owners'])
    for q in r['queries']:
        c=classify(q,sc);ids=q['decoder'];es=50256
        b=raw(vocab,ids[:-1] if ids and ids[-1]==es else ids)
        assert b.hex()==q['produced_bytes_hex'];assert q['byte_complete']==(q['expected_bytes_hex'] is not None and b.hex()==q['expected_bytes_hex'] and q['observed_eos'])
        for d in q['distributions']:
            assert d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha'] and d['presented_match_count']>=1
        if q['mode'].startswith(('frame','witness')):
            if q['kind']=='negative':assert q['lease_owner'] is None and not c['all_positions_supported'] and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
            elif q['kind']=='known':assert q['lease_owner'] in (None,q['expected_owner'])
        if c['all_positions_supported']:assert q['lease_owner'] is not None and q['observed_eos'] and c['source_position_supported']==len(ids)

def test_actual_independent_observation_and_role_reversal(archive,vocab):
    name,r=archive
    for q in r['queries']:
        if q['kind']=='known':
            h=(event_key if r['event_mode'] else validated)(q['history'],q['onset'],vocab);assert h is not None
            owner=next(o for o in r['owners'] if o['eid']==q['expected_owner']);assert h==tuple(z['text'] for z in owner['history'][-2:])
    if name.startswith('history'):
        x,y=r['owners'][:2];assert x['source']==y['source']==r['same_final_text'] and x['declared_frame'][1:]==y['declared_frame'][1:][::-1] and x['eid']!=y['eid'] and x['targets']!=y['targets']
        for o in (x,y):
            assert [z['text'] for z in o['history']]==['agent='+o['declared_frame'][1],'patient='+o['declared_frame'][2]]
            assert len(o['writer_role_witness']['independent_prior_witness'])==2

@pytest.mark.parametrize('seed',[193,194])
def test_exact_recovery_zero_replay(seed):
    p=ROOT/f'role_{seed}_recovery.json'
    if os.environ.get('WAVE19_RECOVERY','')!='1':return
    a=json.loads((ROOT/f'role_{seed}.json').read_text())['result'];b=json.loads(p.read_text())['result'];by={q['i']:q for q in a['queries'] if q['mode']=='frame_reference'}
    zero=[q for q in b['queries'] if q['mode']=='frame_recovery_0'];assert len(zero)==11
    for q in zero:
        x=by[q['i']];assert q['decoder']==x['decoder'] and q['prep_stats']==x['prep_stats'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in x['distributions']]
    for k in ('frame_recovery_1','frame_recovery_4'):
        got=[q for q in b['queries'] if q['mode']==k and q['kind']=='known'];assert sum(q['byte_complete'] for q in got)==(3 if seed==193 else 4)

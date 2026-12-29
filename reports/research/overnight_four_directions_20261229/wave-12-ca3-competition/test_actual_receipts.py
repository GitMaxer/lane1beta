import json
from pathlib import Path
import pytest
import torch
from followup import reconstruct
ROOT=Path(__file__).parent

@pytest.mark.parametrize('name',['cal_135','cal_136','held_137','held_138'])
def test_exact_actual_writer_replay(name):
    d=json.loads((ROOT/(name+'.json')).read_text());m=d['metadata']
    b,src,audit=reconstruct(m)
    assert len(b.labels)==len(m['admissions']) and audit['n_writes']==m['ticks']
    assert 0< audit['source_mass_fraction']<1 and audit['clipped_entries']==0
    assert all(r['event']['accepted'] for r in m['admissions'])

@pytest.mark.parametrize('seed',[135,137])
def test_actual_relay_local_parity(seed):
    d=json.loads((ROOT/f'drift_{seed}.json').read_text())['result']
    f=json.loads((ROOT/f'factor_{seed}.json').read_text())['result']
    assert len(d['training'])==len(f['rows'])
    for a,b in zip(d['training'],f['rows']):
        for x,y in zip(a['frames'],b['old_frames']):
            assert all(x[k]==y[k] for k in ('input_sha','ec_sha','dg_sha','context_sha'))
            assert x['relay']['sha']==y['relay']['sha'] and x['ca3']['cue_sha']==y['ca3']['cue_sha']
        assert all(v['cross']['0000']['unique'] for v in b['stages'])

@pytest.mark.parametrize('seed',[151,152])
def test_actual_gated_consumer(seed):
    d=json.loads((ROOT/f'live_{seed}.json').read_text())['result']
    for i in range(0,len(d['rows']),2):
        a,b=d['rows'][i:i+2]
        assert a['source']==b['source'] and a['warm']==b['warm']
        l=next(e for e in a['events'] if e['phase']=='source');r=next(e for e in b['events'] if e['phase']=='source')
        assert all(l[k]==r[k] for k in ('input','ec','dg','ca3','context'))
        for q in (a,b):
            assert any(c['top_k']==5 for c in q['calls'])
            for c in q['calls']:
                if c['top_k']==5:
                    e=next(e for e in q['events'] if e['tick']==c['tick'])
                    assert e['recalled']==c['chosen']['top_episode_ids']
                if q['owner'] is None:assert c['verified'] is None

@pytest.mark.parametrize('seed',[153,154])
def test_actual_neurogenesis_reference(seed):
    d=json.loads((ROOT/f'scale_{seed}.json').read_text())['result']
    assert d['owners']==56 and d['births'][0]['tick']==500
    assert d['births'][0]['changed_rows']==d['births'][0]['count']>0
    assert d['initial']==d['frozen'] and d['final']!=d['initial']
    for x in d['checkpoints']:assert x['metrics']['frozen']['source_cue_exact']==x['owners']

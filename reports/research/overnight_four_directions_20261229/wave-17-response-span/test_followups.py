"""Archived actual follow-up receipts: reconstruct raw-byte truth, native gain and owner checks."""
import collections,json
from pathlib import Path
import pytest
from layout import raw
ROOT=Path(__file__).parent
VOCAB={i:t for t,i in json.loads((ROOT.parent/'lane-web-r2-assets/data/gpt2/vocab.json').read_text()).items()};EOS=50256
PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
DIGEST='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
def get(name):
    p=json.loads((ROOT/name).read_text());assert p['source']==PIN and p['runtime_source_sha256']==DIGEST;return p['result']
def check_free(q):
    decisions=q['decisions'];eos=bool(decisions and decisions[-1]==EOS and EOS not in decisions[:-1]);produced=raw(VOCAB,decisions[:-1] if eos else decisions)
    expected=raw(VOCAB,q['targets'][:-1]);assert q['bytes_hex']==produced.hex() and q['expected_hex']==expected.hex()
    assert q['observed_eos']==eos and q['literal_equal']==(produced==expected) and q['complete']==(produced==expected and eos)
    assert q['ticks']>0 and all(r['vocab_size']==50257 and r['after']>r['before'] for r in q['rows'])
@pytest.mark.parametrize('seed,arm',[(175,'prepared'),(175,'raw_alt'),(180,'prepared'),(180,'raw_alt'),(180,'raw_shared_suffix'),(192,'raw_alt'),(192,'raw_shared_suffix'),(193,'raw_alt'),(193,'raw_shared_suffix'),(194,'raw_alt'),(194,'raw_shared_suffix')])
def test_qualified_actual_byte_completion(seed,arm):
    r=get(f'qualified_{seed}_{arm}.json')
    for q in r['free']:check_free(q)
    if arm=='prepared':assert r['replay']['identical'] and all(q['complete'] for q in r['free']) and len(r['preparations'])==24
    if seed==175 and arm=='raw_alt':assert not r['baseline']['accepted'] and all(q['complete'] for q in r['free'])
@pytest.mark.parametrize('seed',[180,193,194])
def test_frequency_actual_local_gain_scope(seed):
    r=get(f'frequency_{seed}_scaled.json');freq={int(k):v for k,v in r['freq'].items()}
    for u in r['updates']:
        f=1 if u['target']==EOS else 1/freq[u['target']];assert u['factor']==f and abs(u['gain']-u['original_gain']*f)<1e-12
        assert u['protected'] is False or u['target']==EOS
    assert any(u['factor']==.5 for u in r['updates'])
    for q in r['free']:check_free(q)
    assert all(q['complete'] for q in r['free']) and r['sll']==len(r['updates'])
def test_unscaled_native_result_reproduces_earlier_run():
    a=get('frequency_193_native.json');b=get('qualified_193_raw_shared_suffix.json')
    assert all(u['factor']==1 for u in a['updates']);assert a['sll']==b['sll']
    assert [q['decisions'] for q in a['free']]==[q['decisions'] for q in b['free']]
    assert [[r['logit_sha'] for r in q['rows']] for q in a['free']]==[[r['logit_sha'] for r in q['rows']] for q in b['free']]
@pytest.mark.parametrize('seed,arm',[(195,'native'),(195,'continuation_inverse'),(195,'continuation_floor'),(196,'native'),(196,'all_inverse')])
def test_group_credit_factors_and_actual_outputs(seed,arm):
    r=get(f'group_{seed}_{arm}.json');freq={(x['pos'],x['target']):x['count'] for x in r['freq']};assert len(r['free'])==12
    for u in r['updates']:
        p,t=u['position'],u['target'];expected=1.
        if t!=EOS and (arm=='all_inverse' or (arm in ('continuation_inverse','continuation_floor') and p>0)):
            expected=1/freq[(p,t)];expected=max(.5,expected) if arm=='continuation_floor' else expected
        assert u['factor']==expected and abs(u['gain']-u['original_gain']*expected)<1e-12
    for q in r['free']:check_free(q)
@pytest.mark.parametrize('seed,arm',[(193,'span_trust'),(193,'bank_span'),(194,'span_trust'),(194,'bank_span')])
def test_span_credit_actual_shared_suffix(seed,arm):
    r=get(f'suffix_credit_{seed}_{arm}.json');assert r['sll']==len(r['updates']);assert len(r['free'])==6
    for q in r['free']:check_free(q)
@pytest.mark.parametrize('seed',[187,189])
def test_actual_stable_cue_and_noninvariance(seed):
    r=get(f'cue_{seed}.json');n=[x for c in r['comparisons'] if c['arm']=='native' for x in c['references']];assert any(not x['same'] for x in n)
    for arm in ('canonical_last','ordered_byte'):
        c=[x for z in r['comparisons'] if z['arm']==arm for x in z['references']];assert len(c)==len(n) and all(z['same'] for z in c)
        assert any(not x['logits_equal'] for z in r['comparisons'] if z['arm']==arm for x in z['common'] if x['offset']>0)
@pytest.mark.parametrize('seed',[182,184])
def test_qualified_retention_and_context_transfer(seed):
    r=get(f'retention_{seed}.json');assert all(q['correct'] for q in r['queries'])
    t=get(f'cue_transfer_{seed}_{"standard" if seed==182 else "early"}.json');assert t['train']['projector_before']==t['train']['projector_after']
    for k in ('stock','canonical_last','ordered_byte'):
        q=[q for q in t['queries'] if q['kind']==k and q['expected'] is not None];assert len(q)==6
    for q in t['queries']:
        if q['expected_owner'] is None:assert q['lease_owner'] is None
@pytest.mark.parametrize('seed',[193,194])
def test_actual_frequency_transfer_native_owner_and_no_new_learning(seed):
    r=get(f'frequency_transfer_{seed}.json');assert r['projector_before']==r['projector_after'] and all(x['sll']==0 for x in r['owners']) and all(q['complete'] for q in r['controls'])
    for q in r['queries']:
        dec=q['decoder'];eos=bool(dec and dec[-1]==EOS);b=raw(VOCAB,dec[:-1] if eos else dec);assert q['produced_bytes_hex']==b.hex() and q['observed_eos']==eos
        if q['kind']=='known':assert q['byte_complete']==(b==raw(VOCAB,q['expected'][:-1]) and eos)
        if q['arm']=='position_lease':
            assert q['lease_owner']==q['expected_owner']
            if q['kind']=='negative':assert all(not e['votes'] and not e['head'] for d in q['distributions'] for e in d['evidence'])
def test_native_committed_trace_raw_byte_exact():
    r=get('trace_193_scaled.json');assert len(r['queries'])==6
    for q in r['queries']:
        check_free(q);z=q['verified_completion'];assert z['complete'] and z['eventless']==0 and z['physical_ticks']==q['ticks'] and z['committed_tokens']==len(q['decisions'])

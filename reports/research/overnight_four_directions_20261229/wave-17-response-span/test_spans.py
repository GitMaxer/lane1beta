"""Tests on real GPT2 vocab plus archived actual native receipts, not mock time."""
import copy,json,hashlib
from pathlib import Path
import pytest
from ziwago.app.tokenizer import _init_bpe_worker,_GPT2_BYTE_ENCODER
from ziwago.app.data import TokenizedDialogPair
from layout import raw,exact
from span_receipt import boundaries,joint_boundaries,relation,role_boundaries,verify_positions,canonicalize,prepare_complete_pair,observed_role_span,multiplicity
ROOT=Path(__file__).parent
ASSETS=ROOT.parent/'lane-web-r2-assets/data/gpt2'
EOS=50256
@pytest.fixture(scope='module')
def vocab():
    _init_bpe_worker(str(ASSETS/'vocab.json'),str(ASSETS/'merges.txt'))
    return {i:t for t,i in json.loads((ASSETS/'vocab.json').read_text()).items()}
@pytest.fixture(scope='module')
def inv(vocab):return {raw(vocab,[i]):i for i in vocab if i!=EOS}
@pytest.mark.parametrize('text',[' abc',' notebook',' friendship',' café',' 世界',' café\u0301',' е́ж',' مرحبا',' 日本語',' 한국어',' हिंदी',' 🌻',' A\tB\nC ','\r\n  indented ',' e\ufffd',' สวัสดี',' 🧑‍🔬','  👨‍👩‍👧‍👦 '])
def test_exact_byte_canonical_preparation(vocab,inv,text):
    b=text.encode();alt=[inv[bytes([x])] for x in b];c=canonicalize(vocab,alt,EOS);assert c==exact(text);assert raw(vocab,c)==b
    p=TokenizedDialogPair('native-new',exact(' source'),alt,quality_reward_hint=.75,split='valid');q,r=prepare_complete_pair(vocab,p,EOS,b,fresh_dataset=True)
    assert p.response_ids==alt and p.stimulus_ids==q.stimulus_ids and q.stimulus_ids is not p.stimulus_ids and q.response_ids==c and q.quality_reward_hint==.75 and q.split=='valid'
    assert r['byte_sha256']==hashlib.sha256(b).hexdigest() and r['old_content_tokens']==len(alt) and r['new_content_tokens']==len(c)
@pytest.mark.parametrize('field,value',[('is_continuation',True),('is_final',False),('event_address',{'source':'addressed'})])
def test_partial_or_addressed_rejected(vocab,field,value):
    p=TokenizedDialogPair('native-new',exact(' source'),exact(' abc'),**{field:value})
    with pytest.raises(ValueError):prepare_complete_pair(vocab,p,EOS,b' abc',fresh_dataset=True)
def test_opt_in_and_source_independent_bytes(vocab):
    p=TokenizedDialogPair('native-new',exact(' source'),exact(' abc'))
    for flag,b in [(False,b' abc'),(True,b' abx'),(True,' abc'),(True,b'')]:
        with pytest.raises(ValueError):prepare_complete_pair(vocab,p,EOS,b,fresh_dataset=flag)
def test_incomplete_utf8_not_reencoded(vocab,inv):
    with pytest.raises(UnicodeDecodeError):canonicalize(vocab,[inv[b'\xc3']],EOS)
    p=TokenizedDialogPair('native-new',exact(' source'),[inv[b'\xc3']])
    with pytest.raises(UnicodeDecodeError):prepare_complete_pair(vocab,p,EOS,b'\xc3',fresh_dataset=True)
def test_crossing_boundary(vocab):
    a=[450,66,EOS];b=[257,15630,EOS];assert raw(vocab,a[:-1])==raw(vocab,b[:-1])==b' abc'
    assert joint_boundaries(vocab,a,b,EOS)==[(0,0,0),(4,2,2)]
    assert role_boundaries(boundaries(vocab,a,EOS),3)==dict(observed=True,crossing=[])
    assert role_boundaries(boundaries(vocab,b,EOS),3)==dict(observed=False,crossing=[1])
    assert relation(vocab,a,b[:1],EOS)['status']=='interior_unobserved_boundary'
    assert relation(vocab,a,b[:-1],EOS)['status']=='literal_boundary_different_segmentation'
    assert relation(vocab,a,a[:-1],EOS)['status']=='exact_native_prefix'
@pytest.mark.parametrize('ids',[[],[450],[EOS,450,EOS],[450,EOS,EOS]])
def test_eos_must_be_observed_single_end(vocab,ids):
    with pytest.raises(ValueError):boundaries(vocab,ids,EOS)
def test_literal_prefix_does_not_authorize_termination(vocab,inv):
    short=[450,66,EOS];long=[450,66,inv[b'd'],EOS]
    a=relation(vocab,short,short[:-1],EOS);b=relation(vocab,long,short[:-1],EOS)
    assert a['native_exact'] and a['at_end'] and b['native_exact'] and not b['at_end']
    assert relation(vocab,long,[450,66,EOS],EOS)['status']=='already_terminal'
    assert relation(vocab,short,[inv[b'z']],EOS)['status']=='different_bytes'
@pytest.mark.parametrize('seed,arm',[(187,'ref'),(187,'alt'),(188,'ref'),(188,'alt'),(189,'ref'),(189,'alt'),(187,'canonical'),(187,'canonicalized_alt')])
def test_actual_native_joint_receipts(vocab,seed,arm):
    r=json.loads((ROOT/f'actual_{seed}_{arm}.json').read_text())['result']
    for x in r['train']:
        c=verify_positions(vocab,x['targets'],EOS,x['rows']);assert c==x['cert']
        assert raw(vocab,x['targets'][:-1]).hex()==x['bytes_hex']
        assert sum(y['after']-y['before'] for y in c)<=x['after']-x['before']
        if x['accepted']:assert hashlib.sha256(json.dumps(c[-1]['receipt'],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==x['fingerprint'][-1]
        if x['source']!='emit neutral anchor':
            spec=next(s for s in r['specs'] if s['source']==x['source']);cut=spec['cut'];length=len(bytes.fromhex(x['bytes_hex']))
            if 0<cut<length:
                left=observed_role_span(vocab,x['targets'],EOS,x['rows'],0,cut);right=observed_role_span(vocab,x['targets'],EOS,x['rows'],cut,length)
                if 'crosses' in left['status']:assert left['intervals']==right['intervals']==[]
                else:assert [i['pos'] for i in left['intervals']+right['intervals']]==list(range(len(x['targets'])-1))
@pytest.mark.parametrize('seed',[190,191])
def test_actual_context_owner_and_native_guards(vocab,seed):
    r=json.loads((ROOT/f'contexts_{seed}.json').read_text())['result'];assert multiplicity(r['train'])[('resolve same literal',r['spec']['bytes_hex'])]==2
    assert [x['accepted'] for x in r['train']]==[True,True,True,False,True,True,True,False]
    assert r['projector_before']==r['projector_after']
    for x in r['train']:
        verify_positions(vocab,x['targets'],EOS,x['rows'])
    for q in r['queries']:
        if q['guard']:
            if q['kind'] in ('same_bytes_ambiguous','deduped_new_context','unseen_context','free_ambiguous','free_unknown'):assert q['first_admission'][0] is None
            for row in q['rows']:
                e=row['evidence'];assert all(t in e['raw_votes'] and value<=e['raw_votes'][t]+1e-8 for t,value in e['used_votes'].items())
                if e['certificate']['status']!='exact_native_prefix':assert not e['used_votes']
@pytest.mark.parametrize('mutation',['target','prefix','clock','state','pair_id','terminal','early_accept','missing'])
def test_actual_receipt_tampering(vocab,mutation):
    r=json.loads((ROOT/'contexts_190.json').read_text())['result']['train'][1];rows=copy.deepcopy(r['rows'])
    if mutation=='target':rows[0]['receipt']['target_token_id']=123
    elif mutation=='prefix':rows[1]['prefix']=[123]
    elif mutation=='clock':rows[1]['before']+=1
    elif mutation=='state':rows[1]['state']['tick']+=1
    elif mutation=='pair_id':rows[1]['receipt']['pair_id']='other'
    elif mutation=='terminal':rows[0]['terminal']=True
    elif mutation=='early_accept':rows[0]['accepted']=True
    else:rows=rows[:-1]
    with pytest.raises(ValueError):verify_positions(vocab,r['targets'],EOS,rows)
def test_actual_canonicalized_exact_reproduction():
    a=json.loads((ROOT/'actual_187_canonical.json').read_text())['result'];b=json.loads((ROOT/'actual_187_canonicalized_alt.json').read_text())['result'];a.pop('arm');b.pop('arm');assert a==b

def _decision_fixture(ids,eos=EOS,finish='learned_eos'):
    return dict(selected_decoder_decision_token_ids=list(ids),selected_surface_token_ids=[x for x in ids if x!=eos],generation_finish_reason=finish,token_evidence_trace=[dict(mesh_event_available=True,argmax_token_id=t,decision=dict(committed=True,selected_token_id=t)) for t in ids])
def test_exact_byte_metric_under_alternate_ids(vocab):
    from span_receipt import completion_receipt
    a=completion_receipt(vocab,b' abc',_decision_fixture([450,66,EOS]),EOS,14,3);b=completion_receipt(vocab,b' abc',_decision_fixture([257,15630,EOS]),EOS,14,3)
    assert a==b and a['complete']
    r=completion_receipt(vocab,b' abc',_decision_fixture([257,15630],finish='max_tokens'),EOS,10,3);assert r['literal_equal'] and not r['observed_eos'] and not r['complete']
    r=completion_receipt(vocab,b'abc',_decision_fixture([257,15630,EOS]),EOS,14,3);assert not r['literal_equal'] and not r['complete']
@pytest.mark.parametrize('bad',['finish','surface','decision','argmax','event','post_eos','no_trace'])
def test_byte_metric_rejects_bad_native_trace(vocab,bad):
    from span_receipt import completion_receipt
    r=_decision_fixture([450,66,EOS])
    if bad=='finish':r['generation_finish_reason']='no_mesh_event'
    elif bad=='surface':r['selected_surface_token_ids']=[257,15630]
    elif bad=='decision':r['token_evidence_trace'][0]['decision']['selected_token_id']=257
    elif bad=='argmax':r['token_evidence_trace'][0]['argmax_token_id']=257
    elif bad=='event':r['token_evidence_trace'][0]['mesh_event_available']=False
    elif bad=='post_eos':r=_decision_fixture([450,EOS,66])
    else:r['token_evidence_trace']=[]
    with pytest.raises(ValueError):completion_receipt(vocab,b' abc',r,EOS,14,3)

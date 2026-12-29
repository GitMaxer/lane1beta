"""Actual matched donor metadata, frozen receivers and native full-vocab free receipts."""
import collections,json,os
from pathlib import Path
import pytest,torch
from probe import sha
ROOT=Path(__file__).parent
FILES=[(s,a) for s in (193,194) for a in ('off','factor','both_freeze')]
if os.environ.get('WAVE22_SINGLE')=='1':FILES += [(194,'rep_freeze'),(194,'mesh_freeze'),(194,'projector_freeze'),(194,'temporal_freeze'),(194,'mesh_encoder_freeze')]
@pytest.fixture(scope='module',params=FILES)
def archive(request):
 s,a=request.param;d=json.loads((ROOT/f'drift_{s}_{a}.json').read_text());assert d['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b';r=d['result'];assert r['seed']==s and r['arm']==a;return r

def test_exact_donor_identity_and_owner_namespace(archive):
 r=archive;st=r['post_state'];p=r['pre_state'];assert st['owners_sha']==p['owners_sha'] and st['vocab_sha']==p['vocab_sha'];assert st['sll']==r['sll'] and st['tick']==r['training_ticks']
 own=next(z for z in r['panels'] if z['donor']==r['arm']);assert own['donor_sha']==st['W']==r['training']['projector_after'];assert not r['missing_donors']
 for q in r['panels']:
  d=json.loads((ROOT/f'donor_{r["seed"]}_{q["donor"]}.json').read_text());assert d['W']==q['donor_sha'] and d['owners_sha']==st['owners_sha'] and d['vocab_sha']==st['vocab_sha'] and d['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b'
 # Directly hash the locally generated raw donor, never untrusted external weights.
 p=ROOT/f'donor_{r["seed"]}_{r["arm"]}.pt';W=torch.load(p,map_location='cpu',weights_only=True);assert sha(W)==st['W'] and W.shape[-1]==50257

def test_native_scope_receipts(archive):
 t=archive['training'];rec=t['native_learning'];score=[z for z in rec if z['loss_status']=='scored'];assert len(score)==sum(z['sll'] for z in t['lessons']);assert len(t['updates'])==(len(score) if t['flags']['projector_updates_enabled'] else 0);assert len(rec)==24 and all(z['module_updates'].get('hippocampus',0)==0 for z in t['lessons']);assert all(z['task_modulation']>=0 and z['mesh_credit_ticks']>=0 for z in score)
 if not t['flags']['representation_updates_enabled']:
  assert all(z['router_rows']==0 and z['temporal_delta']==0 and z['mesh_encoder_delta']==0 for z in score)
 if not t['flags']['mesh_synapse_updates_enabled']:assert all(z['mesh_delta']==0 for z in score)
 if t.get('single_encoder_freeze')=='temporal_freeze':assert all(z['temporal_delta']==0 for z in score) and archive['pre_state']['temporal_encoder']==archive['post_state']['temporal_encoder']
 if t.get('single_encoder_freeze')=='mesh_encoder_freeze':assert all(z['mesh_encoder_delta']==0 for z in score) and archive['pre_state']['mesh_vector_encoder']==archive['post_state']['mesh_vector_encoder']
 if not t['flags']['projector_updates_enabled']:assert t['projector_before']==t['projector_after'] and all(z['projector_delta']==0 for z in score)
 assert any(any(float(v)>0 for v in (z['apical_error'] or {}).values()) for z in score)

def filt(q):return [z for z in q['events'] if z['phase']=='source']

def test_matched_actual_W_only_and_no_memory_authority(archive):
 r=archive;own=next(z for z in r['panels'] if z['donor']==r['arm']);by={(q['i'],q['source_mode']):q for q in own['queries']}
 for p in r['panels']:
  assert len(p['queries'])==22 and len(p['controls'])==6
  for q in p['queries']:
   x=by[(q['i'],q['source_mode'])];s=filt(x);t=filt(q);assert q['lease_owner']==x['lease_owner'] and q['prep_stats']==x['prep_stats'] and q['history']==x['history'] and len(s)==len(t)==2 and all(all(a[k]==b[k] for k in ('input','ec','dg','ca3','context','mesh')) for a,b in zip(s,t))
   # The first current physical read must precede the output projection; this is a falsifiable actual check.
   assert q['distributions'][0]['read']==x['distributions'][0]['read'] and q['distributions'][0]['input']==x['distributions'][0]['input']
   for d in q['distributions']:assert d['vocab_size']==50257 and d['input']==d['transmissions'][-1]['post_sha']
   if q['kind']=='negative':assert q['lease_owner'] is None and not q['provenance']['all_positions_supported'] and all(not e['head'] for d in q['distributions'] for e in d['evidence'])
   elif q['kind']=='known':assert q['lease_owner']==q['expected_owner']

def test_exact_prior_full_donors(archive):
 r=archive;s=r['seed'];a=r['arm']
 if a not in ('off','factor'):return
 old=json.loads((ROOT.parent/'overnight-wave21-role-lane'/f'lane_{s}_{a}.json').read_text())['result'];assert old['training']['projector_after']==r['post_state']['W'] and old['training_ticks']==r['training_ticks'];same=r['panels'][0];assert same['donor']==a
 for q in same['queries']:
  p=next(x for x in old['after'] if x['i']==q['i'] and x['source_mode']==q['source_mode']);assert q['decoder']==p['decoder'] and [d['full_logit_sha'] for d in q['distributions']]==[d['full_logit_sha'] for d in p['distributions']]

"""Independent actual native FIT/held, physical coordinate and matched control
receipt audit; no raw projector tensors needed for routine tests."""
from hashlib import sha256
from pathlib import Path
import argparse,json
import numpy as np

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def audit(doc):
 assert doc['status'] in ('complete','old_fit_refused');out=dict(seed=doc['seed'],training_ticks=sum(t['ticks'] for t in doc['training']),ca3_poles=[t['ca3_poles'] for t in doc['training']],fit={},held={},source_pair={},target_status=doc.get('target_status'),direct_status=doc.get('direct_status'),inference_ticks=0)
 reads=[('A_native',doc['A_native']),('B_fit',doc['B_fit'])]+list(doc.get('fit',{}).items())+list(doc.get('arms',{}).items())
 for name,r in reads:
  assert r['rollback_exact'] and r['report']['registered_vocab_count']==50257 and r['report']['observed_rollout_receipts_verified'];out['inference_ticks']+=r['report']['physical_ticks']
  p,q=r['preparation_span'];assert q>=p and all(v['mode']=='consistent' for v in doc['preparation'][p:q]);c,d=r['cleanup_span'];assert d>=c
  decisions=[(x,z) for x in r['report']['rows'] for z in x['raw_decisions']];assert len(decisions)==len(r['rows'])
  for x,(rr,z) in zip(r['rows'],decisions,strict=True):
   assert unpack(x['x']).shape==(516,) and x['id']==rr['case_id'] and x['position']==z['position'] and x['native_eventful']==z['eventful'] and x['selected']==z['selected']
   if z['eventful']:assert x['winner']==z['argmax']
  row=[dict(id=v['case_id'],output=v['observed_output'],correct=v['completed_correct'],eos=v['learned_eos'],immediate_eos=v['immediate_eos']) for v in r['report']['rows']]
  if r['fit']:out['fit'][name]=row
  else:out['held'][name]=row
 if doc['status']=='old_fit_refused':return out
 assert doc['seal']['fit_only'] and doc['seal']['held_candidates_not_tuned'] and doc['old_fit_rank']>0
 fp=doc['fit_protection'];assert fp['old_winners']==fp['new_winners'] and fp['max_logit_drift']<=doc['old_logit_tolerance']
 P=doc['arms']['protected'];assert P['set']['projector_sha']==doc['seal']['protected_sha']
 for k in ('random_rank','scalar_norm'):assert abs(doc['arms'][k]['update_norm']-P['update_norm'])<1e-5
 same_complement={r['set']['complement'] for r in doc['arms'].values()};same_clock={tuple(r['set']['clock']) for r in doc['arms'].values()};same_rng={r['set']['rng'] for r in doc['arms'].values()};assert len(same_complement)==len(same_clock)==len(same_rng)==1
 if 'target_local' in doc['arms']:
  T=doc['arms']['target_local'];assert T['set']['projector_sha']==doc['seal']['target_sha'] and T['update_norm']<=doc['stock_update_norm']*(1+1e-7)
  if 'target_sham' in doc['arms']:assert abs(T['update_norm']-doc['arms']['target_sham']['update_norm'])<1e-5
 if 'direct_margin' in doc['arms']:
  D=doc['arms']['direct_margin'];assert D['set']['projector_sha']==doc['seal']['direct_sha'] and D['update_norm']<=doc['stock_update_norm']*(1+1e-7) and D['fit_logits']['max_logit_drift']<=doc['old_logit_tolerance']
  if 'direct_sham' in doc['arms']:assert abs(D['update_norm']-doc['arms']['direct_sham']['update_norm'])<1e-5
 for group in ('target_steps','direct_steps'):
  for r in doc.get(group,[]):
   if r['status']=='admitted_fit_candidate':assert r['after']>=doc['target_margin'] and r['after_winner']==r['target'] and r['old_max_logit_drift']<=doc['old_logit_tolerance'] and r['old_winners_unchanged'] and r['displacement_from_A']<=r['cap']*(1+1e-8)
   if r['status']=='budget_refused':assert r['displacement_from_A']>r['cap']
   if 'score_delta' in r:assert len(r['active_columns'])==len(r['score_delta']) and r['target'] in r['active_columns'] and len(set(r['active_columns']))==len(r['active_columns']) and abs(sum(r['score_delta']))<1e-8
 for name,r in doc['arms'].items():
  a,b=[next((z for z in r['rows'] if z['id']==c['id'] and z['position']==0),None) for c in doc['cases']]
  if a is not None and b is not None:
   x,y=unpack(a['x']),unpack(b['x']);out['source_pair'][name]=dict(distinct=not np.array_equal(x,y),l2=float(np.linalg.norm(x.astype(float)-y.astype(float))),both_eventful=bool(a['native_eventful'] and b['native_eventful']))
 fit=doc['fit'].get('direct_A',doc['fit']['protected']);held=doc['arms']['A_projector' if 'direct_A' in doc['fit'] else 'protected'];out['fit_held_geometry']={}
 for c in doc['cases']:
  a=next((r for r in fit['rows'] if r['id']==c['id'] and r['position']==0),None);b=next((r for r in held['rows'] if r['id']==c['id'] and r['position']==0),None)
  if a is not None and b is not None:
   x,y=unpack(a['x']).astype(float),unpack(b['x']).astype(float);norm=np.linalg.norm(x)*np.linalg.norm(y);out['fit_held_geometry'][c['phase']]=dict(l2=float(np.linalg.norm(x-y)),cosine=float(x@y/norm) if norm else None,both_eventful=bool(a['native_eventful'] and b['native_eventful']))
 out['target_steps']=doc.get('target_steps',[]);out['direct_steps']=doc.get('direct_steps',[]);out['same_nonselected_complement']=True
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps([audit(json.loads(x.read_text())) for x in a.inputs],indent=2,allow_nan=False)+'\n')

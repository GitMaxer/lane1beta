"""Independent actual capture/evaluation, chart source proof, native frame &
full vocabulary receipt, cap/sham and source geometry checks. No held fitting.
"""
from hashlib import sha256
from pathlib import Path
import argparse,json
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def _rows(r):
 assert r['rollback_exact'] and r['report']['registered_vocab_count']==50257 and r['report']['observed_rollout_receipts_verified']
 decisions=[(x,z) for x in r['report']['rows'] for z in x['raw_decisions']];assert len(decisions)==len(r['rows'])
 for x,(rr,d) in zip(r['rows'],decisions,strict=True):
  assert unpack(x['x']).shape==(516,) and x['id']==rr['case_id'] and x['position']==d['position'] and x['native_eventful']==d['eventful'] and x['selected']==d['selected']
  if d['eventful']:assert x['winner']==d['argmax']
 return [dict(id=v['case_id'],output=v['observed_output'],correct=v['completed_correct'],eos=v['learned_eos'],immediate_eos=v['immediate_eos']) for v in r['report']['rows']]

def _route(doc,pins):
 ok=ref=0
 for r in doc['transport']:
  if r['status']!='source_chart':ref+=1;continue
  ok+=1;assert r['source'] in pins and r['source_pin']==pins[r['source']] and r['map_sha']==doc['chart_sha'] and r['source_index']==r['code_index'] and not r['neutral'] and abs(r['alpha']-2**-.5)<1e-12
  c=np.asarray(r['source_coords']);expected=np.zeros_like(c);expected[r['source_index']]=r['alpha'];assert np.max(abs(c-expected))<1e-6 and r['source_span_ids'];unpack(r['stock_pole']);unpack(r['mixed'])
 if doc['arm']=='consistent':assert ok==ref==0
 return dict(admitted=ok,refused=ref)

def geometry(read,cases):
 ids={c['id']:c['source'] for c in cases};src={}
 for r in read['rows']:
  if r['position']==0 and r['event'] and r['native_eventful']:src.setdefault(ids[r['id']],[]).append(unpack(r['x']).astype(float))
 if len(src)!=2 or any(len(v)!=2 for v in src.values()):return dict(all_eventful=False)
 a,b=list(src.values());within=max(np.linalg.norm(a[0]-a[1]),np.linalg.norm(b[0]-b[1]));cross=min(np.linalg.norm(x-y) for x in a for y in b)
 return dict(all_eventful=True,max_within=float(within),min_cross=float(cross),ratio=None if cross==0 else float(within/cross))

def audit(c,e):
 assert c['seed']==e['seed'] and c['arm']==e['arm'] and e['status']=='complete' and e['reload_exact'] and e['capture_sha']==data_sha256(c) and e['B_rest_sha']==c['B_rest_sha'] and e['chart_sha']==c['chart_sha'] and e['memory_generation']==c['memory_generation']
 assert e['seal']['fit_only'] and e['seal']['held_candidates_not_tuned']
 out=dict(seed=c['seed'],arm=c['arm'],train_ticks=sum(r['ticks'] for r in c['training']),inference_ticks=0,fit_gate=c['fit_gate'],capture_route=_route(c,c['source_pins']),evaluation_route=_route(e,c['source_pins']),capture_fit={},evaluation_fit={},held={},solves=[],direct_status=e['direct_status'])
 out['A_native']=_rows(c['A_native']);out['inference_ticks']+=c['A_native']['report']['physical_ticks']
 for n,r in c['fit'].items():assert r['fit'];out['capture_fit'][n]=_rows(r);out['inference_ticks']+=r['report']['physical_ticks']
 for n,r in e['fit'].items():assert r['fit'];out['evaluation_fit'][n]=_rows(r);out['inference_ticks']+=r['report']['physical_ticks']
 for n,r in e['arms'].items():assert not r['fit'];out['held'][n]=_rows(r);out['inference_ticks']+=r['report']['physical_ticks']
 sets=[v['set'] for v in e['arms'].values()];assert len({r['complement'] for r in sets})==len({tuple(r['clock']) for r in sets})==len({r['rng'] for r in sets})==1
 assert e['arms']['B_native']['set']['projector_sha']==c['B_sha'] and e['arms']['A_projector']['set']['projector_sha']==c['A_sha']
 if 'protected_P' in e['arms']:assert e['arms']['protected_P']['set']['projector_sha']==c['P_sha'] and e['arms']['protected_P']['fit_logits']['max_logit_drift']<=2e-6
 for i,s in enumerate(e['solves']):
  if s['native_materialization']=='admitted_fit_candidate' if 'native_materialization' in s else False:assert s['status']=='fit_only_candidate' and s['actual_norm']<=s['exact_cap']+1e-7 and min(s['actual_fit_margins'])>=.02-1e-6 and s['actual_old_fit_logits']['max_logit_drift']<=2e-6 and s['actual_old_fit_logits']['old_winners']==s['actual_old_fit_logits']['new_winners']
  if i==0:assert [r['position'] for r in s['rows']]==[0,0] and all(not r['earned_eos'] for r in s['rows'])
  else:assert [r['position'] for r in s['rows']]==[0,0,1,1] and all(r['earned_eos'] and r['actual_prefix'] in c['new_first_teacher_tokens'] for r in s['rows'][2:])
  out['solves'].append({k:s.get(k) for k in ('status','reason','lower_norm','actual_norm','exact_cap','actual_fit_margins','actual_fit_winners','native_materialization','old_drift','columns','protected_rank','projected_rank')})
 if 'direct_margin' in e['arms']:
  r=e['arms']['direct_margin'];assert r['set']['projector_sha']==e['seal']['direct_sha'] and r['fit_logits']['max_logit_drift']<=2e-6
  if 'direct_sham' in e['arms']:
   s=e['arms']['direct_sham'];assert s['set']['projector_sha']==e['seal']['sham_sha'] and abs(s['update_norm']-r['update_norm'])<=1e-6 and s['fit_logits']['max_logit_drift']<=2e-6
 out['B_held_geometry']=geometry(e['arms']['B_native'],c['held']);out['geometry']={n:geometry(v,c['held']) for n,v in e['arms'].items()};out['held_counts']={n:dict(old=sum(r['correct'] for r,case in zip(rows,c['held'],strict=True) if case['phase']=='A'),new=sum(r['correct'] for r,case in zip(rows,c['held'],strict=True) if case['phase']=='B')) for n,rows in out['held'].items()}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pairs',nargs='+',type=Path,required=True,help='capture eval capture eval ...');p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert len(a.pairs)%2==0;a.out.write_text(json.dumps([audit(json.loads(c.read_text()),json.loads(e.read_text())) for c,e in zip(a.pairs[::2],a.pairs[1::2],strict=True)],indent=2,allow_nan=False)+'\n')

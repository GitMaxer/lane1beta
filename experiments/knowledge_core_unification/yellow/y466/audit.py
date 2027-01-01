"""Independent actual capture/evaluation, chart source proof, native frame &
full vocabulary receipt, cap/sham and source geometry checks. No held fitting.
"""
from hashlib import sha256
from pathlib import Path
import argparse,json
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record
from .capture import fixture,key
from experiments.knowledge_core_unification.yellow.y464.append_chart import _fact_sha

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def _rows(r):
 assert r['rollback_exact'] and r['report']['registered_vocab_count']==50257 and r['report']['observed_rollout_receipts_verified']
 decisions=[(x,z) for x in r['report']['rows'] for z in x['raw_decisions']];assert len(decisions)==len(r['rows'])
 for x,(rr,d) in zip(r['rows'],decisions,strict=True):
  assert unpack(x['x']).shape==(516,) and x['id']==rr['case_id'] and x['position']==d['position'] and x['native_eventful']==d['eventful'] and x['selected']==d['selected']
  if d['eventful']:assert x['winner']==d['argmax']
 return [dict(id=v['case_id'],output=v['observed_output'],correct=v['completed_correct'],eos=v['learned_eos'],immediate_eos=v['immediate_eos']) for v in r['report']['rows']]

def _route(doc,pins,extension,initial=False):
 ok=ref=0;A=doc['sources'][0]['id'];B=doc['sources'][1]['id']
 for r in doc['transport']:
  if r['status']!='source_chart':ref+=1;continue
  ok+=1;name=r['address'][5];assert name in pins and r['source_pin']==pins[name] and r['partition_sha']==extension['partition_sha'] and abs(r['alpha']-2**-.5)<1e-12 and r['source_span_ids']
  if r['map_sha']==extension['before_chart_sha']:
   assert initial and name==A and r['generation']==extension['before_generation']
  else:assert r['map_sha']==extension['after_chart_sha'] and r['generation']==extension['after_generation']
  unpack(r['stock_pole']);unpack(r['mixed'])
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
 ext=c['extension'];A=c['sources'][0]['id'];B=c['sources'][1]['id'];assert len(c['initial_entries'])==1 and c['initial_entries'][0][5]==A
 assert ext['before_epoch']+ext['actual_B_record_count']==ext['after_epoch'] and ext['actual_B_record_count']==2
 assert ext['before_generation']==c['initial_generation'] and ext['after_generation']==c['memory_generation'] and ext['before_generation']!=ext['after_generation']
 assert ext['before_chart_sha']==c['initial_chart_sha'] and ext['after_chart_sha']==c['chart_sha'] and ext['encoder_pin']==c['initial_encoder_pin']
 assert ext['old_code_exact'] and ext['old_latent_exact'] and ext['fixed_context_bytes_exact'] and ext['same_actual_A_pole_mixed_bytes_exact'] and ext['old_code_sha']!=ext['new_code_sha'] and abs(ext['cross_mixed_l2']-1)<1e-6 and 0<=ext['old_recovered_drift']<=2.1e-8
 assert ext['old_source_pin']==c['source_pins'][A] and ext['new_source_pin']==c['source_pins'][B];assert all(t['encoder_pin']==c['initial_encoder_pin'] for t in c['training'])
 body,m,states,src,_,_=fixture(c['seed']);assert m.generation==ext['before_generation'] and m.epoch==ext['before_epoch'];oldq=QualifiedPacket.issue(m,key(A));oldfact=_fact_sha(m,key(A),oldq)
 try:QualifiedPacket.issue(m,key(B));raise AssertionError('B already observed')
 except ValueError:pass
 assert len(record(body,'obs-'+B,B,states[B]))==2 and not m.current();m2=m.refresh();assert m2.generation==ext['after_generation'] and m2.epoch==ext['after_epoch'];newa=QualifiedPacket.issue(m2,key(A));newb=QualifiedPacket.issue(m2,key(B));assert oldfact==_fact_sha(m2,key(A),newa)==ext['old_factual_sha'] and oldq.packet.source_pin==newa.packet.source_pin==ext['old_source_pin'] and newb.packet.source_pin==ext['new_source_pin'];assert abs(float(np.max(abs(oldq.packet.h()-newa.packet.h())))-ext['old_recovered_drift'])<1e-13
 refusals=[c['unknown_before_B']]+ext['refusals'];assert len(refusals)==8 and all(r['refused'] and r['zero_physical_ticks'] and r['owner_rollback_exact'] for r in refusals)

 out=dict(seed=c['seed'],arm=c['arm'],train_ticks=sum(r['ticks'] for r in c['training']),inference_ticks=0,fit_gate=c['fit_gate'],capture_route=_route(c,c['source_pins'],ext,initial=True),evaluation_route=_route(e,c['source_pins'],ext),identity_extension=dict(old_code_exact=True,context_exact=True,same_pole_mixed_exact=True,refusals=len(refusals),before_epoch=ext['before_epoch'],after_epoch=ext['after_epoch'],old_recovered_drift=ext['old_recovered_drift']),capture_fit={},evaluation_fit={},held={},solves=[],direct_status=e['direct_status'])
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

"""Portable actual typed current source, exact carrier receipts, historical append audit.
No new physical tick. Full native field inverse independently rechecked in runner."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .fixture import fixture,swap_values,validate
from experiments.knowledge_core_unification.yellow.y466.capture import key
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y475.joint_dose import verify_base,mass,rational

def qual(rc):return rc and rc['status'] in ('qualified_support_assisted','qualified_observation')
def carrier(q,doc,lg,horizon,mode):
 if lg['status']!='complete':return dict(status=lg['status'],ticks=lg['physical_ticks'])
 run=lg['run'];assert lg['physical_ticks']==horizon and lg['end']==[x+horizon for x in lg['start']] and run['source']==q.packet.source_pin and run['field_sha']==q.packet.h_sha and len(run['frames'])==horizon
 p=q.packet.h().ravel();n=int((p>0).sum());ms=[]
 for z,rows in enumerate(run['rows']):
  assert len(rows)==horizon
  for i,r in enumerate(rows):
   d=unpack(r['delivered']).reshape(-1);e=unpack(r['realized']).reshape(-1);assert np.array_equal(d,e) and r['index']==i and r['tick']==[run['frames'][i]['tick']]*2
   if mode in ('anchor','extra_lexical'):assert not np.any(d)
   elif np.any(d):verify_base(unpack(r['raw_input']),d,doc['joint_plan']['slots'][z][i]['meta'],1 if mode=='sham' else 0)
   ms.append(rational(mass(e)))
 rc=lg['receipt'];obs=None;err=None
 if rc is not None:
  assert rc['source_pin']==q.packet.source_pin and rc['generation']==q.generation
  obs=rc.get('observed',rc.get('observed_positive'));err=rc['max_error']
  if horizon==8:
   assert rc['field_sha']==q.packet.h_sha and rc['declared_zero_count']==256-n
  else:assert rc['packet_sha']==q.packet.h_sha
  if qual(rc):
   v=np.frombuffer(bytes.fromhex(rc['values']),'<f8');assert np.max(abs(v-p))<=1e-4 and obs==n and abs(float(np.max(abs(v-p)))-err)<=1e-12
   if horizon==8:assert np.all(v[p==0]==0) and rc['assigned']==n
   else:assert rc['observed_slots']==rc['assigned_slots']
 return dict(status='complete',ticks=horizon,receipt_status=None if rc is None else rc['status'],observed_positive=obs,required_positive=n,field_error=err,physical_mass=ms,end_sha=lg['carrier_end_sha'],rng=lg['carrier_rng'])

def audit_refusal(x):
 assert x['status'] in ('physical_bridge_append_refused','exact_FIT_gate_refused','budget_refused','actual_FIT_prefix_gate_refused','earned_EOS_budget_refused','actual_joint_FIT_completion_refused','actual_FIT_completion_refused') and not x['cases'] and 'seal' not in x
 h=x.get('horizon',8);body,m,states,sources,fits,held=fixture(x['seed']);ticks=sum(a['ticks'] for a in x['training']);attempts=score_rows=0
 q=QualifiedPacket.issue(m,key(sources[0]['id']));hist=x['historical_A'];o=dict(status=hist['status'],reason=hist.get('reason'))
 if 'anchor' in hist:ticks+=carrier(q,hist,hist['anchor'],h,'anchor')['ticks']
 if 'carrier' in hist:
  c=carrier(q,hist,hist['carrier'][0],h,'measured');ticks+=c['ticks'];o['carrier']=c
 for r in [x['A_original_baseline'],*x['fit'].values()]:
  _rows(r);ticks+=r['report']['physical_ticks'];score_rows+=len(r['rows']);attempts+=len(r['report']['rows'])
 if x.get('protected_history_admitted'):assert x['historical_A_numeric_drift']<=1e-8 and x['stale_historical_read_refusal']['refused']
 return dict(seed=x['seed'],status=x['status'],horizon=h,physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows,history=o,protected_history_admitted=x.get('protected_history_admitted',False),historical_numeric_drift=x.get('historical_A_numeric_drift'),same_support=x.get('same_support'),same_schedule=False,cross_source_latents=[],arms=[],planned_held_cases=4,actual_held_attempts=0)

def audit(x):
 if x['status']!='complete':return audit_refusal(x)
 assert x['status']=='complete' and x['B_restored_exact'] and x['seal']['fit_only'] and x['seal']['held_candidates_not_tuned']
 h=x.get('horizon',8);body,m,states,sources,fits,held=fixture(x['seed']);ticks=sum(a['ticks'] for a in x['training']);score_rows=0;attempts=0
 # Historical A physical check before actual B observation.
 qA=QualifiedPacket.issue(m,key(sources[0]['id']));hist=x['historical_A'];o=dict(status=hist['status'],reason=hist.get('reason'))
 if 'anchor' in hist:
  a=carrier(qA,hist,hist['anchor'],h,'anchor');ticks+=a['ticks']
 if 'carrier' in hist:
  c=carrier(qA,hist,hist['carrier'][0],h,'measured');ticks+=c['ticks'];o['carrier']=c
 if x['protected_history_admitted']:
  assert hist['status']=='qualified_historical_numeric' and x['historical_A_numeric_drift']<=1e-8 and x['stale_historical_read_refusal']['refused'] and x['stale_historical_read_refusal']['zero_physical_ticks']
  rc=hist['carrier'][0]['receipt'];v=bytes.fromhex(rc['values']);assert sha256(v).hexdigest()==hist['protected_vector_sha']
 else:assert hist['status']!='qualified_historical_numeric'
 assert x['B_bridge']['old_factor_bytes_exact'] and x['B_bridge']['old_output_max_drift']<=1e-8
 assert all(v['path'].startswith('bpe_cache.') or v['path'].startswith('core._apical_episode_cache.memory_stamp.') or (v['path'].startswith('core.language_memory_records.') and v['path'].endswith('.observed_at')) for v in x.get('B_rest_diff',[]))
 ext=x['extension'];assert ext['old_code_exact'] and ext['same_actual_A_pole_mixed_bytes_exact'] and ext['fixed_context_bytes_exact'] and ext['before_generation']==m.generation
 try:QualifiedPacket.issue(m,key(sources[1]['id']))
 except ValueError:pass
 else:raise AssertionError('B already observed')
 record(body,'obs-'+sources[1]['id'],sources[1]['id'],states[sources[1]['id']]);m=m.refresh();assert ext['after_generation']==m.generation
 qA=QualifiedPacket.issue(m,key(sources[0]['id']));qB=QualifiedPacket.issue(m,key(sources[1]['id']));u=qA.packet.h().ravel();v=qB.packet.h().ravel();assert np.array_equal(u>0,v>0) and np.max(abs(swap_values(u)-v))<1e-12 and np.max(abs(swap_values(v)-u))<1e-12;assert x['fresh_no_held_before_seal'];ticks+=carrier(qA,x,x['B_anchor'],h,'anchor')['ticks']
 for r in [x['A_original_baseline'],*x['fit'].values()]:
  _rows(r);ticks+=r['report']['physical_ticks'];score_rows+=len(r['rows']);attempts+=len(r['report']['rows'])
 out=[]
 finalfit=x['fit'].get('D_joint',x['fit']['D_committed']);teacher={}
 for c,r in zip(fits,finalfit['report']['rows'],strict=True):
  assert r['completed_correct'] and r['decision_ids'];token=r['decision_ids'][0]
  if c['phase'] in teacher:assert teacher[c['phase']]==token
  teacher[c['phase']]=token
 for p,c in zip(x['cases'],held,strict=True):
  assert p['case']==json.loads(json.dumps(c));q=QualifiedPacket.issue(m,key(c['source']));assert p['source_pin']==q.packet.source_pin and p['field_sha']==q.packet.h_sha
  r=p['original_lexical']['read'];_rows(r);ticks+=r['report']['physical_ticks'];score_rows+=len(r['rows']);attempts+=1;res=dict(id=c['id'],phase=c['phase'],baseline_correct=r['report']['rows'][0]['completed_correct'],refused=p.get('refused'),arms={})
  state={};masses={}
  for a in p['arms']:
   mode=a['mode'];cr=carrier(q,p,a['carrier'][0],h,mode)
   if a['status']!='complete':ticks+=cr['ticks'];res['arms'][mode]=cr;continue
   rd=a['read'];_rows(rd);ticks+=rd['report']['physical_ticks'];score_rows+=len(rd['rows']);attempts+=1
   tl=a['transport'][0];z=rd['report']['rows'][0];meta=tl['meta'];first=z['decision_ids'][0] if z['decision_ids'] else None;other='B' if c['phase']=='A' else 'A';cr.update(first_token=first,first_target=first==teacher[c['phase']],first_opposite=first==teacher[other],first_eventful=bool(z['raw_decisions'][0]['eventful']),correct=z['completed_correct'],eos=z['learned_eos'],output=z['observed_output'],field_transport=bool(meta is not None and meta.get('status')=='typed_physical_bridge'),counterfactual=bool(meta is not None and meta.get('status')=='counterfactual_amplitude_swap'),opposite_answer=bool(z['observed_output']==next(s['answer'] for s in sources if s['id']!=c['source']) and z['learned_eos']),source_latent=None if meta is None else meta.get('actual_source_latent'))
   if cr['field_transport']:assert mode in ('measured','mask_only','neutral') and meta['source_pin']==q.packet.source_pin and meta['field_sha']==q.packet.h_sha and meta['chart_sha']==ext['after_chart_sha'] and meta['bridge_sha']==x['B_bridge_sha'] and qual(a['carrier'][0]['receipt'])
   if cr['counterfactual']:assert mode=='amplitude_swap' and meta['source_pin']==q.packet.source_pin and meta['field_sha']==q.packet.h_sha and meta['receipt_sha']==a['carrier'][0]['receipt']['native_sha'] and qual(a['carrier'][0]['receipt'])
   state[mode]=(cr['end_sha'],cr['rng']);masses[mode]=cr['physical_mass'];res['arms'][mode]=cr
  ms=('carrier_lexical','measured','mask_only','amplitude_swap','neutral','sham');res['strict_physical']=bool(all(k in state for k in ms) and all(masses[k]==masses[ms[0]] for k in ms) and len({state[k] for k in ms[:-1]})==1 and all(res['arms'][k]['receipt_status'] in ('qualified_support_assisted','qualified_observation') for k in ms[:-1]) and res['arms']['sham']['receipt_status']=='refused')
  out.append(res)
 plans=[p.get('support_plan') for p in x['cases'] if p.get('support_plan') is not None];same_schedule=bool(len(plans)==4 and all(p['assignments']==plans[0]['assignments'] and p['opportunities']==plans[0]['opportunities'] for p in plans))
 groups={ph:[c for c in out if c['phase']==ph] for ph in ('A','B')};cross=[]
 for aa,bb in zip(groups['A'],groups['B']):
  if not all('measured' in c['arms'] and 'mask_only' in c['arms'] and 'amplitude_swap' in c['arms'] for c in (aa,bb)):continue
  def l(c,m):return c['arms'][m].get('source_latent')
  if any(l(c,m) is None for c in (aa,bb) for m in ('measured','mask_only','amplitude_swap')):continue
  cross.append(dict(mask_source_l2=float(np.linalg.norm(np.asarray(l(aa,'mask_only'))-l(bb,'mask_only'))),measured_source_l2=float(np.linalg.norm(np.asarray(l(aa,'measured'))-l(bb,'measured'))),swap_A_to_B_l2=float(np.linalg.norm(np.asarray(l(aa,'amplitude_swap'))-l(bb,'measured'))),swap_B_to_A_l2=float(np.linalg.norm(np.asarray(l(bb,'amplitude_swap'))-l(aa,'measured')))))
 return dict(seed=x['seed'],status=x['status'],horizon=h,physical_ticks=ticks,native_attempts=attempts,score_rows=score_rows,history=o,protected_history_admitted=x['protected_history_admitted'],historical_numeric_drift=x.get('historical_A_numeric_drift'),exact_original_scores=x.get('exact_y466_projector_and_score_replay',False),bookkeeping_diff=len(x.get('B_rest_diff',[])),same_support=x['same_support'],same_schedule=same_schedule,cross_source_latents=cross,arms=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[audit(json.loads(f.read_text())) for f in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False))

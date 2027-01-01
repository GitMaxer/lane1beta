"""Independent actual fresh source/current carrier and full-vocabulary replay audit."""
import argparse,json,collections
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575.run import fixture
from experiments.knowledge_core_unification.yellow.y575.prefix import qualified
from experiments.knowledge_core_unification.yellow.y466.capture import key,norm_delta
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y511.audit import carrier
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,digest
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y488.carrier import serialize
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y539.audit import audit_arm,CarrierPolicy,strict_compare
from experiments.knowledge_core_unification.yellow.y539.bridge import receipt
from experiments.knowledge_core_unification.yellow.y540.native import physical_digest

def summarize(path):
 raw=path.read_bytes();x=json.loads(raw);seed=x['seed'];body,m,states,src,fits,held=fixture(seed);local=path.with_suffix('.weights_local.pt');p=torch.load(local,weights_only=False,map_location='cpu') if local.exists() else {};A=p.get('A');B=p.get('B');D=p.get('D');Df=p.get('D_first');W0=p.get('W0');Aorig=p.get('Aorig');ticks=sum(v['ticks'] for v in x['training']);routes=spec=attempts=0;scores=[];unaudited=0;events=set();h=x.get('historical_A',{});qA=QualifiedPacket.issue(m,key(src[0]['id']))
 if 'anchor' in h:ticks+=carrier(qA,h,h['anchor'],8,'anchor')['ticks']
 if h.get('carrier'):ticks+=carrier(qA,h,h['carrier'][0],8,'measured')['ticks']
 targets={s['phase']:tuple(t) for s,t in zip(src,x['target_token_ids'],strict=True)} if 'target_token_ids' in x else {};case_phase={c['id']:c['phase'] for c in fits+held};teacher={ident:targets[phase] for ident,phase in case_phase.items() if phase in targets}
 def register(r,scope):
  if not scope:return
  for ident in {z['id'] for z in r['rows']}:
   if ident not in teacher:continue
   rr=[z for z in r['rows'] if z['id']==ident];q=qualified(rr,teacher[ident]);
   for v in q['observations']:events.add((scope,ident,v['position'],v['x']['sha'],v['target'],v['scores_sha'],v['actual_selected'],tuple(v['actual_prefix'])))
 def read(r,W,label,scope=None):
  nonlocal ticks,attempts,unaudited
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows']);rr=[];register(r,scope)
  for z in r['rows']:
   if W is None:unaudited+=1
   else:
    sc=torch.from_numpy(unpack(z['x']).copy())@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner'];scores.append(dict(label=label,case=z['id'],position=z['position'],sha=z['scores_sha']))
  for z in r['report']['rows']:
   phase=case_phase[z['case_id']];want=targets[phase];other=targets['B' if phase=='A' else 'A'];dec=tuple(z['decision_ids']);rr.append(dict(id=z['case_id'],output=z['observed_output'],complete=z['completed_correct'],eos=z['learned_eos'],first=z['decision_ids'][0] if z['decision_ids'] else None,first_eventful=bool(next((v['event'] and v['native_eventful'] for v in r['rows'] if v['id']==z['case_id'] and v['position']==0),False)),decision_ids=list(dec),shared_first_correct=len(dec)>0 and dec[0]==want[0],intended_suffix_correct=len(dec)>1 and dec[:2]==want,opposite_complete=bool(dec==other+(50256,) and z['learned_eos'])))
  return rr
 repair_rows=[];before_A=[];B_counts={}
 if 'A_pre_repair' in x:before_A=read(x['A_pre_repair'],Aorig,'A_before_repair','original_A_FIT')
 ar=x.get('A_repair',{})
 if ar:
  assert data_sha256(W0)==ar['W0_sha'] and data_sha256(Aorig)==ar['original_A_sha'] and norm_delta(Aorig,W0)==ar['original_stock_cap'];assert ar['original_A_score_parity']
  for z in ar['rounds']:
   t={k:v for k,v in z.items() if k not in ('candidate_columns_bytes','read')};repair_rows.append(t)
   if 'candidate_columns_bytes' not in z:continue
   w=W0.clone();cols=list(z['columns'])
   if cols:w[:,cols]=torch.from_numpy(unpack(z['candidate_columns_bytes']).copy())
   assert data_sha256(w)==z['candidate_sha'] and norm_delta(w,W0)<=ar['original_stock_cap']+1e-8
   if 'read' in z:t['read']=read(z['read'],w,'A_repair_'+str(z['round']),'A_repair_'+str(z['round']))
  for e in ar.get('evidence',[]):assert (e['scope'],e['id'],e['position'],e['x']['sha'],e['target'],e['scores_sha'],e['actual_selected'],tuple(e['actual_prefix'])) in events
  if 'seal' in ar:
   assert data_sha256(A)==ar['seal']['C_sha'] and ar['seal']['prior_C_exact']
   mm=[]
   for e in ar['evidence']:
    sc=torch.from_numpy(unpack(e['x']).copy())@A;y=e['target'];own=float(sc[y]);sc[y]=-torch.inf;mm.append(own-float(sc.max()))
   assert min(mm)>=.02
 if 'A_original_baseline' in x:register(x['A_original_baseline'],'historical_A_FIT');register(x['A_original_baseline'],'historical_A_lexical_base')
 fitdocs=x.get('fit',{})
 for name,w in [('B_stock',B),('B_prior',A)]:
  if name in fitdocs:
   vv=read(fitdocs[name],w,name,'current_B_rest_lexical_base' if name=='B_prior' else None);B_counts[name]={phase:dict(attempts=sum(case_phase[z['id']]==phase for z in vv),complete=sum(z['complete'] for z in vv if case_phase[z['id']]==phase),shared_first=sum(z['shared_first_correct'] for z in vv if case_phase[z['id']]==phase),natural_eos=sum(z['eos'] for z in vv if case_phase[z['id']]==phase)) for phase in ('A','B')}
 lexical_rounds=[]
 for r in x.get('lexical_base_rounds',[]):
  t={k:v for k,v in r.items() if k not in ('candidate_columns_bytes','read')};lexical_rounds.append(t)
  if 'candidate_columns_bytes' not in r:continue
  w=A.clone();cols=list(r['columns'])
  if cols:w[:,cols]=torch.from_numpy(unpack(r['candidate_columns_bytes']).copy())
  assert data_sha256(w)==r['candidate_sha']
  if 'read' in r:t['read']=read(r['read'],w,'lexical_base_round'+str(r['round']),'current_B_rest_lexical_base')
 for e in x.get('lexical_base_evidence',[]):assert (e['scope'],e['case_id'],e['position'],e['x']['sha'],e['target'],e['acquired_score_sha'],e['actual_selected'],tuple(e['actual_prefix'])) in events
 if 'D_committed' in fitdocs:register(fitdocs['D_committed'],'current_lexical0')
 if 'extension' in x:
  record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();ext=x['extension'];assert ext['after_generation']==m.generation and all(ext[k] for k in ('old_code_exact','old_latent_exact','fixed_context_bytes_exact','same_actual_A_pole_mixed_bytes_exact'))
  if 'B_bridge' in x:assert x['B_bridge']['old_factor_bytes_exact']
  if x.get('protected_history_admitted'):assert x['historical_A_numeric_drift']<=1e-8 and x['stale_historical_read_refusal']['refused'] and x['stale_historical_read_refusal']['zero_physical_ticks']
 result=dict(seed=seed,status=x['status'],raw_sha=sha256(raw).hexdigest(),history=h.get('status'),same_support=x.get('same_support'),protected_history_admitted=x.get('protected_history_admitted',False),base_D_sha=x.get('base_D_sha'),refusal=x.get('robust_refused',x.get('reason',x.get('error'))),B_restored_exact=x.get('B_restored_exact'),old_chart_exact=bool('extension' in x and x['extension']['old_code_exact']),historical_numeric_drift=x.get('historical_A_numeric_drift'),stale_historical_read_refused=bool(x.get('stale_historical_read_refusal',{}).get('refused')),shared_first=x.get('shared_first'),target_length=x.get('target_length'),lexical_base_rounds=lexical_rounds,lexical_base_seal=x.get('lexical_base_seal'),base_refused=x.get('base_refused'),lexical_base_evidence_count=len(x.get('lexical_base_evidence',[])),lexical_base_corrective_content=sum(z['corrective'] and not z['corrective_eos'] for z in x.get('lexical_base_evidence',[])),initial_A_complete=x.get('A_original_baseline',{}).get('report',{}).get('completed_correct',0),initial_A_attempts=len(x.get('A_original_baseline',{}).get('report',{}).get('rows',[])),initial_unrepaired_A_complete=sum(z['complete'] for z in before_A),initial_unrepaired_A_attempts=len(before_A),B_source_counts=B_counts,repaired_A_rounds=repair_rows,repaired_A_seal=ar.get('seal'),original_W0_to_A_cap=ar.get('original_stock_cap'),corrected_A_to_B_stock_cap=x.get('corrected_A_to_B_stock_cap'),source_fit=[],rounds=[],held=[],fit_gate=x.get('fit_gate',False),potential_full_held=84,actual_held=0)
 if 'robust_protocol' not in x:
  result.update(native_committed_ticks=ticks,carrier_committed_ticks=0,speculative_ticks=0,speech_attempts=attempts,full_vocab_score_rows=len(scores),unverified_score_rows=unaudited,scores=scores);return result
 protocol=x['robust_protocol'];result['protocol']=protocol;result['positive_capacity']=[len(v) for v in x['positive_native_branches']];cs=tuple(SimpleNamespace(**c) for c in x.get('codecs',[]));trees=x.get('trees',[]);pol=CarrierPolicy();plans={};selected={}
 def phys(a,q,bp,W,label,prior=None,expected=None,fit=False):
  nonlocal routes,spec
  r=a['physical'];au=audit_arm(r,q,m,cs,trees,bp,r['replay_weight_sha'],r['baseline'],protocol['D_clock']);assert digest({k:v for k,v in au.items() if k!='values'})==digest(r['audit']) and serialize(receipt(q,m,bp,au))==r['typed_receipt'];assert physical_digest(r)==r['physical_digest'] and data_sha256(W)==r['projector_sha'];routes+=au['committed'];spec+=au['preview'];pr=prior is None or physical_digest(prior)==r['physical_digest'];co=expected is None or (r['post_complement_sha']==expected['post_complement_sha'] and r['post_rng_sha']==expected['post_rng_sha'] and r['post_clock']==expected['post_clock']);assert pr==r['physical_replay_exact'] and co==r['complement_exact'];o=dict(status=a['status'],reason=a['reason'],physical={k:v for k,v in au.items() if k!='values'},branch_mass=r['spent'],physical_digest=r['physical_digest'],post_complement_sha=r['post_complement_sha'],physical_replay_exact=pr,complement_exact=co,panel=[])
  if a['panel'] is not None:
   for z in a['panel']['rows']:
    u=dict(case=z['case']['id'],phase=z['case']['phase'],modes={});o['panel'].append(u)
    for mode,c in z['arms'].items():u['modes'][mode]=read(c['read'],W,label+'_'+mode,'current_measured_variable' if fit and mode=='measured' else None)[0]
  return o
 for a in x['sources_fit']:
  q=QualifiedPacket.issue(m,key(a['source']));assert q.packet.source_pin==a['source_pin'] and q.packet.h_sha==a['field_sha'];bp=make_plan(q.packet.h().reshape(2,128),cs,packet_pin=q.packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert digest(asdict_plan(bp))==digest(a['plan']);plans[a['source']]=(q,bp);r=dict(source=a['source'],support_per_zone=[sum(float(v)>0 for v in u) for u in q.packet.h().reshape(2,128)],nominal_batches=[len(u) for u in bp.batches],attempts={});result['source_fit'].append(r)
  for mode,z in a['attempts'].items():r['attempts'][mode]=phys(z,q,bp,D,'D_fit',fit=True)
  if 'selected' in a:r['selected']=a['selected'];selected[a['source']]=a['attempts'][a['selected']]['physical'];assert selected[a['source']]['typed_receipt']['status']=='qualified_online_support'
 C=None;cs_by_round={}
 for r in x['rounds']:
  out={k:v for k,v in r.items() if k not in ('candidate_columns_bytes','original','replays')};result['rounds'].append(out)
  if 'candidate_columns_bytes' not in r:continue
  c=D.clone();cols=list(r['columns'])
  if cols:c[:,cols]=torch.from_numpy(unpack(r['candidate_columns_bytes']).copy())
  assert data_sha256(c)==r['candidate_sha'];cs_by_round[r['round']]=c
  if 'original' in r:out['original']=read(r['original']['read'],c,'round'+str(r['round'])+'_lexical0','current_lexical0');out['replays']={}
  for ident,z in r.get('replays',{}).items():q,bp=plans[ident];out['replays'][ident]=phys(z,q,bp,c,'round'+str(r['round']),selected[ident],selected[ident],True)
 for e in x.get('robust_evidence',[]):assert (e['scope'],e['case_id'],e['position'],e['x']['sha'],e['target'],e['acquired_score_sha'],e['actual_selected'],tuple(e['actual_prefix'])) in events
 result['evidence_count']=len(x.get('robust_evidence',[]));result['corrective_eos_count']=sum(e['corrective_eos'] for e in x.get('robust_evidence',[]));result['corrective_content_count']=sum(e['corrective'] and not e['corrective_eos'] for e in x.get('robust_evidence',[]));result['corrective_suffix_count']=sum(e['corrective'] and e['position']==1 for e in x.get('robust_evidence',[]));result['earned_eos_count']=sum(e['earned_eos'] for e in x.get('robust_evidence',[]));result['evidence_raw_sha']=digest(x.get('robust_evidence',[]))
 W={'D':D}
 if 'candidate_FIT_seal' in x:
  seal=x['candidate_FIT_seal'];C=cs_by_round[seal['round']];assert data_sha256(C)==seal['candidate_sha'] and seal['old_and_current_min_margin']>=.02 and norm_delta(C,A)<=protocol['stock_cap']+1e-8;result['candidate_FIT_seal']=seal
  if seal['increment']>0 and path.with_suffix('.candidate_local.pt').exists():
   W['C']=C;loc=torch.load(path.with_suffix('.candidate_local.pt'),weights_only=False,map_location='cpu');S=D.clone();S[:,loc['columns']]=loc['S'];assert data_sha256(S)==loc['S_sha'];W['S']=S
   if 'sham_fit' in x:
    result['sham_fit']=dict(original=read(x['sham_fit']['original']['read'],S,'S_lexical0'),replays={})
    for ident,z in x['sham_fit']['replays'].items():q,bp=plans[ident];result['sham_fit']['replays'][ident]=phys(z,q,bp,S,'S_fit',selected[ident],selected[ident])
 if x.get('fit_gate'):
  assert x['fit_seal']['no_held_tuning'] and x['fit_seal']['matched_physical_controls'];result['fit_seal']=x['fit_seal'];result['sealed_projectors']=x['sealed_projectors'];result['original_held']={};h0=attempts
  for k,o in x['original_held'].items():result['original_held'][k]=read(o['read'],W[k],k+'_original_held')
  for a in x['held']:
   ident=a['source'];q,bp=plans[ident];r=dict(source=ident,replays={},reverse={});result['held'].append(r);reverse0=None
   for k,z in a['replays'].items():r['replays'][k]=phys(z,q,bp,W[k],k+'_held',selected[ident],selected[ident])
   for k,z in a['reverse'].items():r['reverse'][k]=phys(z,q,bp,W[k],k+'_held_sham',reverse0,reverse0);reverse0=z['physical'] if reverse0 is None else reverse0
   if 'strict_reverse' in a:r['strict_reverse']={k:strict_compare(a['replays'][k]['physical'],a['reverse'][k]['physical']) for k in a['strict_reverse']};assert digest(r['strict_reverse'])==digest(a['strict_reverse'])
  result['actual_held']=attempts-h0
 result.update(native_committed_ticks=ticks+routes,carrier_committed_ticks=routes,speculative_ticks=spec,speech_attempts=attempts,full_vocab_score_rows=len(scores),unverified_score_rows=unaudited,scores=scores);return result

def asdict_plan(bp):
 from dataclasses import asdict
 return asdict(bp)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[summarize(path) for path in a.inputs];a.out.write_text(json.dumps(r,indent=2,allow_nan=False))

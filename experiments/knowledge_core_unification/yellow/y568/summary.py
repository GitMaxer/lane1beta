"""Independent actual fresh source/current carrier and full-vocabulary replay audit."""
import argparse,json,collections
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y511.fixture import fixture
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
 raw=path.read_bytes();x=json.loads(raw);seed=x['seed'];body,m,states,src,fits,held=fixture(seed);local=path.with_suffix('.weights_local.pt');p=torch.load(local,weights_only=False,map_location='cpu') if local.exists() else {};A=p.get('A');B=p.get('B');D=p.get('D');Df=p.get('D_first');ticks=sum(v['ticks'] for v in x['training']);routes=spec=attempts=0;scores=[];unaudited=0;events=set();h=x.get('historical_A',{});qA=QualifiedPacket.issue(m,key(src[0]['id']))
 if 'anchor' in h:ticks+=carrier(qA,h,h['anchor'],8,'anchor')['ticks']
 if h.get('carrier'):ticks+=carrier(qA,h,h['carrier'][0],8,'measured')['ticks']
 teacher={}
 if 'D_committed' in x.get('fit',{}):teacher={r['case_id']:r['decision_ids'][0] for r in x['fit'].get('D_joint',x['fit']['D_committed'])['report']['rows'] if r['completed_correct']}
 def read(r,W,label,scope=None):
  nonlocal ticks,attempts,unaudited
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows']);rr=[]
  for z in r['rows']:
   if W is None:unaudited+=1
   else:
    sc=torch.from_numpy(unpack(z['x']).copy())@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner'];scores.append(dict(label=label,case=z['id'],position=z['position'],sha=z['scores_sha']))
   if scope and z['event'] and z['native_eventful'] and z['id'] in teacher:
    first=next(v for v in r['rows'] if v['id']==z['id'] and v['position']==0);t=teacher[z['id']]
    if z['position']==0:y=t
    elif z['position']==1 and first['event'] and first['native_eventful'] and first['selected']==t:y=50256
    else:continue
    events.add((scope,z['id'],z['position'],z['x']['sha'],y,z['scores_sha'],z['selected'],first['selected'] if z['position']==1 else None))
  for z in r['report']['rows']:
   rr.append(dict(id=z['case_id'],output=z['observed_output'],complete=z['completed_correct'],eos=z['learned_eos'],first=z['decision_ids'][0] if z['decision_ids'] else None,first_eventful=bool(next((v['event'] and v['native_eventful'] for v in r['rows'] if v['id']==z['case_id'] and v['position']==0),False))))
  return rr
 if 'A_original_baseline' in x:read(x['A_original_baseline'],A,'A_original','historical_A_FIT')
 fitdocs=x.get('fit',{})
 for name,w in [('B_stock',B),('B_prior',A),('D_committed',Df),('D_joint',D)]:
  if name in fitdocs:read(fitdocs[name],w,name,'current_lexical0' if name==('D_joint' if 'D_joint' in fitdocs else 'D_committed') else None)
 if 'extension' in x:
  record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m=m.refresh();ext=x['extension'];assert ext['after_generation']==m.generation and all(ext[k] for k in ('old_code_exact','old_latent_exact','fixed_context_bytes_exact','same_actual_A_pole_mixed_bytes_exact'))
  if 'B_bridge' in x:assert x['B_bridge']['old_factor_bytes_exact']
  if x.get('protected_history_admitted'):assert x['historical_A_numeric_drift']<=1e-8 and x['stale_historical_read_refusal']['refused'] and x['stale_historical_read_refusal']['zero_physical_ticks']
 result=dict(seed=seed,status=x['status'],raw_sha=sha256(raw).hexdigest(),history=h.get('status'),same_support=x.get('same_support'),protected_history_admitted=x.get('protected_history_admitted',False),base_D_sha=x.get('base_D_sha'),refusal=x.get('robust_refused',x.get('reason',x.get('error'))),B_restored_exact=x.get('B_restored_exact'),old_chart_exact=bool('extension' in x and x['extension']['old_code_exact']),historical_numeric_drift=x.get('historical_A_numeric_drift'),stale_historical_read_refused=bool(x.get('stale_historical_read_refusal',{}).get('refused')),source_fit=[],rounds=[],held=[],fit_gate=x.get('fit_gate',False),potential_full_held=84,actual_held=0)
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
 for e in x.get('robust_evidence',[]):assert (e['scope'],e['case_id'],e['position'],e['x']['sha'],e['target'],e['acquired_score_sha'],e['actual_selected'],e['actual_prefix']) in events
 result['evidence_count']=len(x.get('robust_evidence',[]));result['corrective_eos_count']=sum(e['corrective_eos'] for e in x.get('robust_evidence',[]));result['evidence_raw_sha']=digest(x.get('robust_evidence',[]))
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

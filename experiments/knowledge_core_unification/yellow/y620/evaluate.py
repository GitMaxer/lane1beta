"""Fresh source-owned amplitude carrier; sealed native FIT recovery, then held."""
from dataclasses import asdict
import json
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from experiments.knowledge_core_unification.yellow.y450.run import set_projector
from experiments.knowledge_core_unification.yellow.y466.capture import key,observe,route,norm_delta
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair,valid
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,digest
from experiments.knowledge_core_unification.yellow.y488.carrier import serialize
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y620.carrier import carrier,build_carrier,tree_rows,phys_digest
from experiments.knowledge_core_unification.yellow.y540.native import speech
from experiments.knowledge_core_unification.yellow.y523.fit_stage import gather,arrays,margins
MARGIN=.02;MAX_ROUNDS=3

def study(core,lex,session,bridge,A,B,D,fits,held,result,save,seed,out):
 m=session['memory'];rest=state_hash(core);rp=rng_pin();clock=clocks(core);weight=learned(core);stock=norm_delta(B,A);used=norm_delta(D,A);cap=stock-used
 result['robust_protocol']=dict(stock_cap=stock,base_D_used=used,increment_cap=cap,margin=MARGIN,max_rounds=MAX_ROUNDS,source_priority=['preview_stock_only_four_zone'],D_rest_sha=rest,D_rng_sha=rp,D_clock=clock,D_weight_sha=weight)
 trees=[c.dendrite for c in core.moe_cortex.columns];result['positive_native_branches']=[list(valid(t)) for t in trees];result['sources_fit']=[];result['rounds']=[];result['held']=[];result['trees']=tree_rows(core);plan_maps={};save()
 if cap<=0:result['robust_refused']='nonpositive_remaining_stock_cap';return False
 def original(W,cases,fit):
  set_projector(core,W);pin=state_hash(core);lg=[]
  try:
   with route(core,lex,session,lg):r=observe(core,cases,fit)
   assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock
  finally:set_projector(core,D);assert state_hash(core)==rest
  return dict(read=r,route=lg)
 def replay(q,bp,mode,W,cases,fit,modes,prior=None,expected=None):
  set_projector(core,W);pre=state_hash(core);preweight=learned(core);co={'preview':0,'committed':0};panel=None;failure=None
  attempt=dict(source_pin=q.packet.source_pin,mode=mode,projector_sha=data_sha256(W),pre_sha=pre,counts=co);result.setdefault('carrier_attempt_journal',[]).append(attempt);save()
  local_log=out.with_suffix('.carrier_attempts_local.jsonl')
  def checkpoint(row):
   with local_log.open('a') as f:f.write(json.dumps(dict(attempt=len(result['carrier_attempt_journal'])-1,row=row),separators=(',',':'),allow_nan=False)+'\n')
   save()
  def cb(r,rec):
   nonlocal panel,failure
   r['physical_replay_exact']=prior is None or r['physical_digest']==prior['physical_digest'];snap=core.export_runtime_state(reuse_tensors=True,versions={});r['post_complement_sha']=data_sha256(_masked(snap,[('spiking_language_loop','w_projector')]));r['projector_sha']=data_sha256(core.spiking_language_loop.w_projector)
   r['complement_exact']=expected is None or (r['post_complement_sha']==expected['post_complement_sha'] and r['post_rng']==expected['post_rng'] and list(r['post_clock'])==list(expected['post_clock']))
   if not r['physical_replay_exact'] or not r['complement_exact']:failure='physical_or_post_complement_mismatch';return
   if rec.status!='qualified_online_support' and modes!=('sham',):failure='physical_support_refused';return
   try:panel=speech(core,lex,session,q,bridge,rec,cases,fit,modes)
   except ValueError as ex:failure='native_transport_refused:'+str(ex)
  try:
   with core.evaluation_context():
    g,cs,p=plan_maps[bp.identity];r=carrier(core,q,m,g,cs,p,'sham' if mode=='preview_reverse' else 'correct',co,cb,checkpoint)
   assert state_hash(core)==pre and rng_pin()==rp and clocks(core)==clock and learned(core)==preweight
  except BaseException as ex:attempt.update(status='engineering_partial',error=type(ex).__name__+': '+str(ex));save();raise
  finally:set_projector(core,D);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==clock and learned(core)==weight
  attempt['status']='complete_native_carrier';save()
  return dict(physical=r,panel=panel,status='complete' if failure is None else 'refused',reason=failure)
 def all_complete(panel):return panel is not None and all(z['arms'][m]['read']['report']['completed_correct']==1 for z in panel['rows'] for m in ('carrier_lexical','measured'))
 def add_measured(pan,ev):
  if pan is None:return False
  docs=[]
  for z in pan['rows']:
   a=z['arms']['measured'];meta=a['route']['meta']
   if meta is None or meta['status']!='typed_physical_bridge':return False
   docs.append((z['case'],a['read'],meta))
  return gather(core,docs,ev,'current_measured_variable')
 def add_original(rd,ev,scope,cases):
  return gather(core,[(z,dict(rows=[r for r in rd['rows'] if r['id']==z['id']]),dict(source_pin=QualifiedPacket.issue(m,key(z['source'])).packet.source_pin)) for z in cases],ev,scope)
 ev={};base=result['fit'].get('D_joint',result['fit']['D_committed']);assert base['report']['completed_correct']==4
 if not add_original(result['A_original_baseline'],ev,'historical_A_FIT',fits[:2]) or not add_original(base,ev,'current_lexical0',fits):result['robust_refused']='historical_or_current_lexical_first_event';return False
 plans={};all_phys=True
 for src in result['sources']:
  ident=src['id'];q=QualifiedPacket.issue(m,key(ident));pk=q.validate(m);g,cs,bp=build_carrier(core,q,m);plan_maps[bp.identity]=(g,cs,bp);r=dict(source=ident,source_pin=pk.source_pin,field_sha=pk.h_sha,plan=asdict(bp),attempts={});result['sources_fit'].append(r);fc=[z for z in fits if z['source']==ident]
  for mode in ('preview_stock',):
   a=replay(q,bp,mode,D,fc,True,('carrier_lexical','measured'));r['attempts'][mode]=a;save();print(seed,ident,mode,a['status'],a['physical']['physical_ticks'],a['physical']['preview_ticks'],flush=True)
   if a['physical']['typed_receipt']['status']=='qualified_online_support':
    r['selected']=mode;plans[ident]=(q,bp,mode,a);break
  if ident not in plans:all_phys=False
 if not all_phys:result['robust_refused']='one_or_more_source_physical_support_refused';return False
 ok=True
 for q,bp,mode,a in plans.values():ok=add_measured(a['panel'],ev) and ok
 result['robust_evidence']=list(ev.values());save()
 if not ok:result['robust_refused']='initial_measured_FIT_first_event_or_transport_refused';return False
 C=None;final_round=None;all_base=all(all_complete(a['panel']) for q,bp,mode,a in plans.values())
 for i in range(MAX_ROUNDS):
  X,Y=arrays(ev);sol=solve(D.numpy(),X,Y,cap=cap,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed);r={k:v for k,v in vars(sol).items() if k!='candidate'};r.update(round=i,evidence_count=len(ev));result['rounds'].append(r);save()
  if sol.status!='fit_only_candidate':result['robust_refused']=sol.reason;return False
  c=D.clone();cols=list(sol.columns)
  if cols:c[:,cols]=torch.from_numpy(sol.candidate.copy())
  nn=norm_delta(c,D);total=norm_delta(c,A);mm=margins(c,ev);r.update(candidate_sha=data_sha256(c),actual_increment=nn,total_A_norm=total,min_margin=min(mm),candidate_columns_bytes=packed(c[:,cols].contiguous()))
  if nn>cap+1e-8 or total>stock+1e-8 or min(mm)<MARGIN:result['robust_refused']='represented_budget_or_margin';return False
  if nn==0:
   if all_base:C=c;final_round=i;r['zero_candidate_baseline_complete']=True;r['all_complete']=True;break
   result['robust_refused']='zero_candidate_without_native_FIT_complete';return False
  o=original(c,fits,True);r['original']=o;r['replays']={};n0=len(ev);ok=add_original(o['read'],ev,'current_lexical0',fits);complete=o['read']['report']['completed_correct']==4
  for ident,(q,bp,mode,a) in plans.items():
   y=replay(q,bp,mode,c,[z for z in fits if z['source']==ident],True,('carrier_lexical','measured'),a['physical'],a['physical']);r['replays'][ident]=y;save();ok=(y['status']=='complete' and add_measured(y['panel'],ev)) and ok;complete=all_complete(y['panel']) and complete
  r['all_complete']=complete;r['new_evidence']=len(ev)-n0;r['post_min_margin']=min(margins(c,ev));result['robust_evidence']=list(ev.values());save();print(seed,'round',i,complete,ok,r['new_evidence'],r['post_min_margin'],flush=True)
  if ok and complete and r['post_min_margin']>=MARGIN:C=c;final_round=i;break
  if not ok:result['robust_refused']='candidate_matched_physical_or_first_event_refused';return False
  if len(ev)==n0:result['robust_refused']='no_new_actual_FIT_evidence';return False
 if C is None:result['robust_refused']='bounded_actual_FIT_rounds_exhausted';return False
 r=result['rounds'][final_round];cols=list(r['columns']);delta=norm_delta(C,D);result['candidate_FIT_seal']=dict(round=final_round,candidate_sha=data_sha256(C),fit_only=True,full_native_fit_complete=True,increment=delta,baseline_complete=all_base,columns=cols,old_and_current_min_margin=min(margins(C,ev)));save()
 W={'D':D};S=None
 if delta>0:
  u=np.random.default_rng(seed+56817).normal(size=tuple(C[:,cols].shape));u*=delta/np.linalg.norm(u);S=D.clone();S[:,cols]=(D[:,cols].double()+torch.from_numpy(u.copy())).float();sham=norm_delta(S,D)
  if abs(sham-delta)>1e-6 or norm_delta(S,A)>stock:result['robust_refused']='norm_sham_representation_or_cap';return False
  W.update(C=C,S=S);result['sham_fit']={'original':original(S,fits,True),'replays':{}};result['sealed_projectors']=dict(D=data_sha256(D),C=data_sha256(C),S=data_sha256(S),columns=cols,delta=delta,sham_delta=sham,stock_cap=stock,C_total=norm_delta(C,A),S_total=norm_delta(S,A),seed=seed+56817);torch.save(dict(columns=cols,C=C[:,cols],S=S[:,cols],D_sha=data_sha256(D),C_sha=data_sha256(C),S_sha=data_sha256(S)),out.with_suffix('.candidate_local.pt'))
  for ident,(q,bp,mode,a) in plans.items():
   y=replay(q,bp,mode,S,[z for z in fits if z['source']==ident],True,('carrier_lexical','measured'),a['physical'],a['physical']);result['sham_fit']['replays'][ident]=y;save()
   if y['status']!='complete':result['robust_refused']='sham_matched_physical_replay_refusal';return False
 else:result['sealed_projectors']=dict(D=data_sha256(D),C=data_sha256(D),delta=0,degenerate_no_sham=True,stock_cap=stock,C_total=used)
 result['fit_gate']=True;result['fit_seal']=dict(candidate_sha=data_sha256(C),no_held_tuning=True,matched_physical_controls=True,baseline_complete=all_base);result['original_held']={k:original(w,held,False) for k,w in W.items()};save()
 for ident,(q,bp,mode,a) in plans.items():
  r=dict(source=ident,replays={},reverse={});result['held'].append(r);hc=[z for z in held if z['source']==ident];first_reverse=None
  for k,w in W.items():
   y=replay(q,bp,mode,w,hc,False,('carrier_lexical','measured','mask_only','amplitude_swap','neutral'),a['physical'],a['physical']);r['replays'][k]=y;save()
   if y['status']!='complete':result['robust_refused']='held_matched_physical_replay_refused';return False
   z=replay(q,bp,'preview_reverse',w,hc,False,('sham',),first_reverse,first_reverse);r['reverse'][k]=z;save()
   if z['status']!='complete':result['robust_refused']='held_reverse_replay_refused';return False
   if first_reverse is None:first_reverse=z['physical']
  r['strict_reverse']={k:strict_reverse(r['replays'][k]['physical'],r['reverse'][k]['physical']) for k in W};save()
 return True

def strict_reverse(a,b):
 A=a['segment']['records'];B=b['segment']['records']
 same_time=len(A)==len(B)
 same_mass=a['segment']['spent']==b['segment']['spent']
 same_schedule=same_time and all(x['receipt']['decision']['batches']==y['receipt']['decision']['batches'] and x['receipt']['frame']['active']==y['receipt']['frame']['active'] for x,y in zip(A,B))
 same_base=same_time and all([x['base']['sha'] if x else None for x in u['receipt']['deliveries']]==[y['base']['sha'] if y else None for y in v['receipt']['deliveries']] for u,v in zip(A,B))
 same_zone_mass=same_time and all([x['mass'] if x else None for x in u['receipt']['deliveries']]==[y['mass'] if y else None for y in v['receipt']['deliveries']] for u,v in zip(A,B))
 return dict(strict=bool(same_time and same_mass and same_schedule and same_base and same_zone_mass),same_time=same_time,same_mass=same_mass,same_schedule=same_schedule,same_base=same_base,same_zone_mass=same_zone_mass,tonic_zero_both=True)

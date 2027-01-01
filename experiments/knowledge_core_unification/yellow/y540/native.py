"""Sealed detached candidate vs exact D and sparse norm-matched sham.
Independently guarded native carrier under each already sealed projector;
require actual physical equality and full projector-only complement.
No FIT update after candidate seal."""
from dataclasses import asdict
import json
from pathlib import Path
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
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,digest
from experiments.knowledge_core_unification.yellow.y488.carrier import serialize
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y539.preview import CarrierPolicy,trial,compare
from experiments.knowledge_core_unification.yellow.y539.audit import audit_arm
from experiments.knowledge_core_unification.yellow.y539.bridge import receipt,speech_route

def physical_digest(r):
 return digest([r['chain'],r['start'],r['final_clocks'],[{k:z[k] for k in ('selected','receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')} for z in r['records']]])

def speech(core,lex,session,q,bridge,rec,cases,fit,modes):
 st=state_hash(core);rp=rng_pin();t=clocks(core);rows=[]
 for c in cases:
  ref=None;rr=dict(case=c,arms={});rows.append(rr)
  for mode in modes:
   lg=[]
   with speech_route(core,lex,session,q,bridge,rec,mode,lg,ref):r=observe(core,[c],fit)
   assert state_hash(core)==st and rng_pin()==rp and clocks(core)==t and len(lg)==1
   if mode=='carrier_lexical':ref=unpack(lg[0]['stock_pole'])
   rr['arms'][mode]=dict(read=r,route=lg[0]);print(c['id'],mode,r['report']['rows'][0]['observed_output'],r['report']['completed_correct'],flush=True)
 return dict(state=st,rng=rp,clock=t,rows=rows)

def evaluate(core,lex,session,bridge,A,B,D,fits,held,result,save,prior,candidate,sealed):
 assert data_sha256(D)==prior['base_D_sha']==sealed['D_sha']==candidate['D_sha'];assert prior['seed']==result['seed']==28233 and prior['status']=='physical_or_native_FIT_refused' and sealed['status']=='fit_only_candidate';assert result['same_support']==prior['same_support'];cols=candidate['columns'];C=D.clone();C[:,cols]=candidate['candidate_columns'];assert data_sha256(C)==candidate['candidate_sha']==sealed['candidate_sha'];stock=norm_delta(B,A);delta=norm_delta(C,D);assert abs(stock-sealed['stock_cap'])<1e-10 and abs(delta-sealed['actual_increment'])<1e-10
 rng=np.random.default_rng(28233+54017);u=rng.normal(size=tuple(C[:,cols].shape));u*=delta/np.linalg.norm(u);S=D.clone();S[:,cols]=(D[:,cols].double()+torch.from_numpy(u.copy())).float();sham=norm_delta(S,D);assert abs(sham-delta)<=1e-6 and norm_delta(S,A)<=stock and norm_delta(C,A)<=stock
 result['sealed_projectors']=dict(scope='sealed FIT-only prospective C; same sparse target/competitor columns Gaussian fixed norm sham',D=data_sha256(D),C=data_sha256(C),S=data_sha256(S),columns=cols,delta=delta,sham_delta=sham,stock_cap=stock,C_total=norm_delta(C,A),S_total=norm_delta(S,A),seed=28233+54017)
 result['D_rest_sha']=state_hash(core);result['D_clock']=clocks(core);result['D_rng_sha']=rng_pin();result['frozen_weight_sha']=learned(core);rest=result['D_rest_sha'];clock=result['D_clock'];rp=result['D_rng_sha'];weight=result['frozen_weight_sha'];m=session['memory'];pol=CarrierPolicy();trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,pos);tt=[dict(w_syn=packed(x.w_syn),mask=packed(x.mask),cascade=packed(x.w_branch_cascade),d=x.d,k=x.k,enable_deep_7level=bool(x.enable_deep_7level),tree_sha=c.tree_sha) for x,c in zip(trees,cs)];result['codecs']=[asdict(c) for c in cs];result['trees']=tt;assert digest(result['codecs'])==digest(prior['codecs']) and digest(tt)==digest(prior['trees'])
 W={'D':D,'C':C,'S':S};result['original_fit']={};result['route_fit']=[];result['held']=[];save()
 def originals(cases,fit):
  out={}
  for name,w in W.items():
   set_projector(core,w);lg=[]
   with route(core,lex,session,lg):o=observe(core,cases,fit)
   out[name]=dict(read=o,route=lg);set_projector(core,D);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==clock
  return out
 result['original_fit']=originals(fits,True);save()
 def replay(q,bp,mode,old,name,cases,fit,modes):
  # Install candidate before the native read-only evaluation. No mutation of
  # aliased learned tensor is performed inside the guarded context.
  set_projector(core,W[name]);pre=state_hash(core);preweight=learned(core);co={'preview':0,'committed':0};panel=None
  def cb(r):
   nonlocal panel
   au=audit_arm(r,q,m,cs,tt,bp,innerwt,innerpin,innert);rec=receipt(q,m,bp,au);r['audit']={k:v for k,v in au.items() if k!='values'};r['typed_receipt']=serialize(rec);r['physical_digest']=physical_digest(r);r['prior_physical_digest']=physical_digest(old);r['prior_native_sha']=old['audit']['native_sha'];r['physical_replay_exact']=r['physical_digest']==r['prior_physical_digest'];assert r['physical_replay_exact'],'current source physical replay differs from preregistered Y539'
   snap=core.export_runtime_state(reuse_tensors=True,versions={});r['post_complement_sha']=data_sha256(_masked(snap,[('spiking_language_loop','w_projector')]));r['post_rng_sha']=rng_pin();r['post_clock']=clocks(core);r['replay_weight_sha']=innerwt;r['projector_sha']=data_sha256(core.spiking_language_loop.w_projector)
   panel=speech(core,lex,session,q,bridge,rec,cases,fit,modes)
  try:
   with core.evaluation_context():
    innerpin=state_hash(core);innerwt=learned(core);innert=clocks(core);r=trial(core,q,m,cs,pol,bp,mode,[],co,lambda *a:None,after_carrier=cb)
   assert state_hash(core)==pre and rng_pin()==rp and clocks(core)==clock and learned(core)==preweight
  finally:
   set_projector(core,D);assert state_hash(core)==rest and rng_pin()==rp and clocks(core)==clock and learned(core)==weight
  return r,panel
 def match(r):
  assert len({v['physical']['post_complement_sha'] for v in r.values()})==1 and len({v['physical']['post_rng_sha'] for v in r.values()})==1 and len({tuple(v['physical']['post_clock']) for v in r.values()})==1 and len({v['physical']['physical_digest'] for v in r.values()})==1,'projector-only physical matched replay failed'
  return True
 plans={}
 for a in prior['physical_attempts']:
  src=a['source'];q=QualifiedPacket.issue(m,key(src));packet=q.validate(m);bp=make_plan(packet.h().reshape(2,128),cs,packet_pin=packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);assert digest(asdict(bp))==digest(a['plan']);plans[src]=(q,bp,a);r=dict(source=src,source_pin=packet.source_pin,plan=asdict(bp),replays={});result['route_fit'].append(r)
  for name in W:
   z,panel=replay(q,bp,a['selected'],a['arms'][a['selected']],name,[c for c in fits if c['source']==src],True,('carrier_lexical','measured'));assert z['typed_receipt']['status']=='qualified_online_support';r['replays'][name]=dict(physical=z,panel=panel);save()
  r['strict_complement']=match(r['replays']);save()
 eligible=result['original_fit']['C']['read']['report']['completed_correct']==4 and all(z['arms'][mode]['read']['report']['completed_correct']==1 for r in result['route_fit'] for z in r['replays']['C']['panel']['rows'] for mode in ('carrier_lexical','measured'));result['fit_gate']=eligible;save()
 if not eligible:return False
 result['fit_seal']=dict(fixed_candidate=data_sha256(C),no_held_tuning=True,full_native_fit_complete=True);result['original_held']=originals(held,False);save()
 for src,(q,bp,a) in plans.items():
  cases=[c for c in held if c['source']==src];r=dict(source=src,replays={},reverse={});result['held'].append(r)
  for name in W:
   z,panel=replay(q,bp,a['selected'],a['arms'][a['selected']],name,cases,False,('carrier_lexical','measured','mask_only','amplitude_swap','neutral'));r['replays'][name]=dict(physical=z,panel=panel);save()
   z,panel=replay(q,bp,'preview_reverse',a['arms']['preview_reverse'],name,cases,False,('sham',));r['reverse'][name]=dict(physical=z,panel=panel);save()
  r['strict_complement']=match(r['replays']);r['strict_reverse_complement']=match(r['reverse']);r['strict_reverse']={name:compare(r['replays'][name]['physical'],r['reverse'][name]['physical']) for name in W};save()
 return True

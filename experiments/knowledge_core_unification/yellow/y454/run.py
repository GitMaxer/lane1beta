"""Consistent native A/B training + protected actual FIT projector coordinates.
All projector choices are fixed using only training wording before held reads.
No teacher/label in inference, no forced prefix or EOS, complete vocabulary.
"""
import argparse,json,random,gc
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash
from experiments.knowledge_core_unification.yellow.y450.run import read,arr,set_projector
from experiments.knowledge_core_unification.yellow.y450.protect import basis,project,errors
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from .target import target_step,sham_steps,full_margin_step,full_sham,norm_delta,scaled,MARGIN,OLD_TOL

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--retain-local',action='store_true');p.add_argument('--direct-margin',action='store_true');a=p.parse_args();seed=a.seed
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for name,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin
 rng=np.random.default_rng(seed+123);names=rng.permutation([f'held-{i}' for i in range(12)])[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();cases=[dict(id=n,phase='A' if i==0 else 'B',train=f'Record the measurement of source {n}.',test=f'Report the measurement of source {n}.',answer=ans) for i,(n,ans) in enumerate(zip(names,answers))]
 result=dict(seed=seed,cases=cases,training=[],arms={},fit={},cleanup=[],preparation=[],status='running',scope='consistent stock-trained CA3 query preparation plus FIT-only projector geometry; known FIT teaching target, held wording never informs candidate; no full CAL claim',target_margin=MARGIN,old_logit_tolerance=OLD_TOL)
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);C=type(core);R=type(core.dendritic_plateau_readout);ro=core.dendritic_plateau_readout;generate=C.pure_neural_generate_response;clean=R.clean_up_stimulus_in_ca3_attractor;prep=C._prepare_language_query
 @wraps(generate)
 def gw(self,*args,**kw):
  if self is core:kw=dict(kw,query_preparation_mode='consistent')
  return generate(self,*args,**kw)
 @wraps(clean)
 def cw(self,q,*args,**kw):
  v,info=clean(self,q,*args,**kw)
  if self is ro:result['cleanup'].append(dict(raw=packed(q),selected=packed(v),idx=int(ro.last_top_pole_idx),scores=[float(z[0]) for z in info]))
  return v,info
 @wraps(prep)
 def pw(self,prompt,q,*args,**kw):
  v,poles,first=prep(self,prompt,q,*args,**kw)
  if self is core:result['preparation'].append(dict(prompt=prompt,mode=kw.get('query_preparation_mode','native'),raw=packed(q),query=packed(v),poles=[packed(t) for t in poles]))
  return v,poles,first
 def observe(label,which,fit=False):
  c0=len(result['cleanup']);p0=len(result['preparation']);r=read(core,which,fit=fit);r.update(cleanup_span=[c0,len(result['cleanup'])],preparation_span=[p0,len(result['preparation'])]);assert all(t['mode']=='consistent' for t in result['preparation'][p0:]);return r
 def first(r,caseid,pos=0):
  rr=[x for x in r['rows'] if x['id']==caseid and x['position']==pos and x['event'] and x['native_eventful']]
  return rr[0] if len(rr)==1 else None
 def fullfit(r,caseid):
  rr=[o for o in r['report']['rows'] if o['case_id']==caseid];assert len(rr)==1;return rr[0]['completed_correct']
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with ExitStack() as st:
   for T,n,f in ((C,'pure_neural_generate_response',gw),(R,'clean_up_stimulus_in_ca3_attractor',cw),(C,'_prepare_language_query',pw)):st.enter_context(scoped(T,n,f))
   # Training / inference use exactly same supported consistent coordinate route.
   for i,c in enumerate(cases):
    assert len(core.encode_text(c['answer']))==1 and not set(core.encode_text(c['answer']))&set(core.encode_text(c['test']))
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2
    t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode='consistent');result['training'].append(dict(phase=c['phase'],ticks=int(core.chemistry.tick)-t,ca3_poles=int(ro.w_ca3_attractors.shape[0]),pole_sha=packed(ro.w_ca3_attractors)['sha']))
    if i==0:A=loop.w_projector.detach().clone();result['A_native']=observe('A_native',cases);save()
    else:B=loop.w_projector.detach().clone();result['B_fit']=observe('B_fit',cases,True);save()
   bpin=state_hash(core);raw_cap=norm_delta(B,A);result['stock_update_norm']=raw_cap;result['A_sha']=data_sha256(A);result['B_sha']=data_sha256(B)
   if a.retain_local:torch.save(dict(A=A,B=B,token_ids=list(loop.token_ids),architecture=loop.architecture_id,A_sha=result['A_sha'],B_sha=result['B_sha']),a.out.with_suffix('.AB_local.pt'))
   set_projector(core,A);fit=observe('A_projector_old_fit',[cases[0]],True);result['fit']['A_projector_old']=fit;save()
   X=np.stack([arr(r['x']) for r in fit['rows'] if r['event'] and r['native_eventful']]) if any(r['event'] and r['native_eventful'] for r in fit['rows']) else np.empty((0,A.shape[0]),dtype=np.float32)
   if not fullfit(fit,cases[0]['id']) or not len(X):
    result['status']='old_fit_refused';result['arms']['A_projector']=observe('A_projector',cases);set_projector(core,B);result['arms']['B_native']=observe('B_native',cases);assert state_hash(core)==bpin;save();return
   U,s=basis(X);result['old_fit_rank']=U.shape[1];result['old_fit_singular_values']=s.tolist();P,stats=project(A,B,U);result['projection']=stats;result['fit_protection']=errors(X,A,P)
   if a.retain_local:torch.save(dict(P=P,sha=data_sha256(P),protected_rows=torch.as_tensor(X)),a.out.with_suffix('.P_local.pt'))
   set_projector(core,P);pf=observe('protected_fit',cases,True);result['fit']['protected']=pf;save()
   target=core.encode_text(cases[1]['answer'])[0];row=first(pf,cases[1]['id']);steps=[];T=None;result['target_steps']=[]
   # First new FIT decision only: observed physical row, teacher from actual B training.
   if row is None:result['target_status']='no_eventful_new_fit_first_row'
   elif fullfit(pf,cases[1]['id']):result['target_status']='protected_already_new_fit_correct'
   else:
    T,rec,step=target_step(P,arr(row['x']),X,target,A,raw_cap);rec['fit_row_sha']=row['x']['sha'];rec['teacher_token']=target;result['target_steps'].append(rec);save()
    if T is None:result['target_status']='content_margin_refused'
    else:
     if step is not None:steps.append(step)
     set_projector(core,T);nf=observe('new_content_candidate_fit',cases,True);result['fit']['target_content']=nf;save()
     row0=first(nf,cases[1]['id']);row1=first(nf,cases[1]['id'],1)
     if fullfit(nf,cases[1]['id']):result['target_status']='new_fit_complete'
     elif row0 is not None and row0['selected']==target and row1 is not None:
      # Only after actual nonempty intended content token on FIT; never force prefix.
      X2=np.concatenate([X,arr(row0['x']).reshape(1,-1)],axis=0);E,rr,e=target_step(T,arr(row1['x']),X2,core.eos_token_id,A,raw_cap);rr['fit_row_sha']=row1['x']['sha'];rr['actual_prefix_token']=target;result['target_steps'].append(rr);save()
      if E is None:result['target_status']='eos_margin_refused_after_actual_new_content'
      else:
       if e is not None:steps.append(e)
       T=E;set_projector(core,T);ef=observe('target_eos_candidate_fit',cases,True);result['fit']['target_eos']=ef;result['target_status']='new_fit_complete' if fullfit(ef,cases[1]['id']) else 'target_eos_fit_failed';save()
     else:result['target_status']='new_fit_failed_no_observed_intended_prefix'
   if T is not None:
    cumulative=errors(X,A,T);result['target_cumulative_old_fit']=cumulative
    if cumulative['max_logit_drift']>OLD_TOL or cumulative['old_winners']!=cumulative['new_winners']:
     result['target_status']='cumulative_old_fit_drift_refused';T=None;steps=[]
    elif a.retain_local:torch.save(dict(T=T,sha=data_sha256(T)),a.out.with_suffix('.T_local.pt'))
   D=None;dsteps=[]
   if a.direct_margin:
    # Separate direct-A global minimum fixed-row arm, declared before held reads.
    set_projector(core,A);af=observe('direct_A_fit',cases,True);result['fit']['direct_A']=af;result['direct_steps']=[];dr=first(af,cases[1]['id']);save()
    if dr is None:result['direct_status']='no_eventful_new_fit_first_row'
    elif fullfit(af,cases[1]['id']):result['direct_status']='A_already_new_fit_correct'
    else:
     D,rd,ds=full_margin_step(A,arr(dr['x']),X,target,A,raw_cap);rd['fit_row_sha']=dr['x']['sha'];rd['teacher_token']=target;result['direct_steps'].append(rd);save()
     if D is None:result['direct_status']='content_margin_refused'
     else:
      if ds is not None:dsteps.append(ds)
      set_projector(core,D);df=observe('direct_content_fit',cases,True);result['fit']['direct_content']=df;save();d0=first(df,cases[1]['id']);d1=first(df,cases[1]['id'],1)
      if fullfit(df,cases[1]['id']):result['direct_status']='new_fit_complete'
      elif d0 is not None and d0['selected']==target and d1 is not None:
       DX=np.concatenate([X,arr(d0['x']).reshape(1,-1)]);DE,re,es=full_margin_step(D,arr(d1['x']),DX,core.eos_token_id,A,raw_cap);re['fit_row_sha']=d1['x']['sha'];re['actual_prefix_token']=target;result['direct_steps'].append(re);save()
       if DE is None:result['direct_status']='eos_margin_refused_after_actual_new_content'
       else:
        if es is not None:dsteps.append(es)
        D=DE;set_projector(core,D);ef=observe('direct_eos_fit',cases,True);result['fit']['direct_eos']=ef;result['direct_status']='new_fit_complete' if fullfit(ef,cases[1]['id']) else 'target_eos_fit_failed';save()
      else:result['direct_status']='new_fit_failed_no_observed_intended_prefix'
   if D is not None:
    ce=errors(X,A,D);result['direct_cumulative_old_fit']=ce
    if ce['max_logit_drift']>OLD_TOL or ce['old_winners']!=ce['new_winners']:D=None;dsteps=[];result['direct_status']='cumulative_old_fit_drift_refused'
    elif a.retain_local:torch.save(dict(D=D,sha=data_sha256(D)),a.out.with_suffix('.D_local.pt'))
   # Candidates fixed before post-B held read. Rank and norm controls independent of held answers.
   result['seal']=dict(protected_sha=data_sha256(P),target_sha=None if T is None else data_sha256(T),direct_sha=None if D is None else data_sha256(D),fit_only=True,held_candidates_not_tuned=True);save()
   rg=np.random.default_rng(seed+741);q,_=np.linalg.qr(rg.normal(size=U.shape));Q=torch.from_numpy(q.copy());S,ss=project(A,B,Q);factor=stats['represented_norm']/ss['projected_norm'] if ss['projected_norm'] else 0.;del S;S,ss=project(A,B,Q,scale=factor);result['sham_projection']=ss
   L=scaled(A,B,min(1.,stats['represented_norm']/raw_cap) if raw_cap else 0.)
   for name,w in [('B_native',B),('A_projector',A),('protected',P),('random_rank',S),('scalar_norm',L)]:
    r=set_projector(core,w);result['arms'][name]=dict(set=r,fit_logits=errors(X,A,w),update_norm=norm_delta(w,A),**observe(name,cases));save();print(seed,name,[(t['observed_output'],t['completed_correct']) for t in result['arms'][name]['report']['rows']],flush=True)
   del S,L;gc.collect()
   if T is not None:
    r=set_projector(core,T);result['arms']['target_local']=dict(set=r,fit_logits=errors(X,A,T),update_norm=norm_delta(T,A),**observe('target_local',cases));save();print(seed,'target_local',[(t['observed_output'],t['completed_correct']) for t in result['arms']['target_local']['report']['rows']],flush=True)
    if steps:
     sham,sr=sham_steps(P,steps,A,T,seed+947);result['target_sham']=sr;r=set_projector(core,sham);result['arms']['target_sham']=dict(set=r,fit_logits=errors(X,A,sham),update_norm=norm_delta(sham,A),**observe('target_sham',cases));save();print(seed,'target_sham',[(t['observed_output'],t['completed_correct']) for t in result['arms']['target_sham']['report']['rows']],flush=True)
   if D is not None:
    r=set_projector(core,D);result['arms']['direct_margin']=dict(set=r,fit_logits=errors(X,A,D),update_norm=norm_delta(D,A),**observe('direct_margin',cases));save();print(seed,'direct_margin',[(t['observed_output'],t['completed_correct']) for t in result['arms']['direct_margin']['report']['rows']],flush=True)
    if dsteps:
     ds,sr=full_sham(A,dsteps,A,D,seed+971);result['direct_sham']=sr;r=set_projector(core,ds);result['arms']['direct_sham']=dict(set=r,fit_logits=errors(X,A,ds),update_norm=norm_delta(ds,A),**observe('direct_sham',cases));save();print(seed,'direct_sham',[(t['observed_output'],t['completed_correct']) for t in result['arms']['direct_sham']['report']['rows']],flush=True)
   set_projector(core,B);assert state_hash(core)==bpin;result['status']='complete';save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':main()

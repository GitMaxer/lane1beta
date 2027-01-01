"""Y553 fresh fixed cohort prospective duration FIT + corrective EOS and finite strict matched controls."""
import argparse,json,gc
from pathlib import Path
from contextlib import contextmanager,nullcontext
from functools import wraps
from dataclasses import asdict
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
from experiments.knowledge_core_unification.yellow.y547.search import orientation,search,OFFSETS,DRIFT,NORM_TOL,FP64_NULL_TOL,GRAM_TOL
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y467.adapter import frame
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y482.run import PROMPT
DURS=(0,8,24);MAX_ROUNDS=3;MARGIN=.02

def norm(A,B):return float(sum(float(((A[:,i:i+2048].double()-B[:,i:i+2048].double())**2).sum()) for i in range(0,A.shape[1],2048))**.5)
@contextmanager
def carrier(core,n,log):
 C=type(core);generate=C.pure_neural_generate_response
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  s=clocks(core);pin=state_hash(core);rp=rng_pin()
  for _ in range(n//8):
   t=clocks(core);h=core.compute_stimulus_vec64(core.encode_text(PROMPT));core._prepare_language_query(PROMPT,h,fast=False,hippocampal_learning_override=False);assert clocks(core)==(t[0]+8,t[1]+8)
  log.append(dict(start=s,end=clocks(core),physical_ticks=n,before=pin,after=state_hash(core),rng_before=rp,rng_after=rng_pin()));return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield

def gather(core,docs,evidence,*,corrective=False):
 """All first observations must be current physical events. EOS only after correct first and actual earned EOS."""
 for v in docs:
  c=v['case'];target=core.encode_text(c['answer']);assert len(target)==1;target=target[0];rr=v['read']['rows'];assert rr and rr[0]['position']==0 and rr[0]['id']==c['id']
  for row in rr:
   pos=row['position'];event=row['event'] and row['native_eventful']
   if pos==0:
    if not event:return False
    y=target
   elif pos==1 and rr[0]['event'] and rr[0]['native_eventful'] and rr[0]['selected']==target and event and (row['selected']==core.eos_token_id or corrective):y=core.eos_token_id
   else:continue
   key=(v['duration'],c['id'],pos,row['x']['sha'],y)
   if key not in evidence:evidence[key]=dict(duration=v['duration'],case_id=c['id'],phase=c['phase'],position=pos,source_pin=v['transport'][0]['source_pin'],target=y,x=row['x'],acquired_score_sha=row['scores_sha'],earned_eos=pos==1 and row['selected']==core.eos_token_id,corrective_eos_teacher=pos==1 and row['selected']!=core.eos_token_id,actual_selected=row['selected'],actual_prefix=rr[0]['selected'] if pos==1 else None)
 return True

def arrays(evidence):
 rows=list(evidence.values());return np.stack([unpack(z['x']).reshape(-1) for z in rows]),np.asarray([z['target'] for z in rows],dtype='i8')

def materialize(D,r):
 C=D.clone()
 if r.columns:C[:,list(r.columns)]=torch.from_numpy(r.candidate.copy())
 return C

def panel_margins(W,X,y):
 scores=torch.stack([torch.from_numpy(row).to(W)@W for row in X]);own=scores[torch.arange(len(X)),torch.tensor(y)].clone();scores[torch.arange(len(X)),torch.tensor(y)]=-torch.inf;return [float(z) for z in own-scores.max(1).values]

@contextmanager
def observed_ticks(core,log):
 tick=core.life.tick
 @wraps(tick)
 def observed(*a,**kw):
  x=a[1] if len(a)>1 else kw['x'];start=clocks(core);p=packed(x);o=tick(*a,**kw);fs=[frame(f) for f in o.zone_event_frames];assert len(fs)==1 and fs[0]['tick']==start[0]+1 and clocks(core)==(start[0]+1,start[1]+1)
  log.append(dict(start=start,end=clocks(core),input=p,frame=fs[0]));return o
 with scoped(core.life,'tick',observed):yield


def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True,choices=(28331,28333,28337));a=p.parse_args();seed=a.seed
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());
 if not ev.get('seal'):
  a.out.write_text(json.dumps(dict(seed=seed,status='complete',selected=None,refused='initial_D_fit_gate',physical_ticks=0)));return
 w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT only durations0/8/24, exact source-owned chart, conservative incremental triangle bound to original stock A→B budget, actual native earned EOS plus corrective actual intended-prefix next-eventful EOS teacher only after incomplete FIT, no held tuning',durations=DURS,max_rounds=MAX_ROUNDS,fit=fits,initial=[],rounds=[],null_offsets=OFFSETS,null_thresholds=dict(drift=DRIFT,norm_tol=NORM_TOL,fp64_null=FP64_NULL_TOL,gram=GRAM_TOL),status='running')
 def save():a.out.write_text(json.dumps(x,allow_nan=False))
 held_reference={}
 def evaldocs(cases,fit,pin,arm=None):
  out=[]
  for n in DURS:
   for case in cases:
    log=[];tl=[];ticks=[]
    with nullcontext() if fit else observed_ticks(core,ticks):
     with route(core,lex,chart,m,'source_chart',tl):
      with carrier(core,n,log):r=read(core,[case],fit=fit)
    neutral=tl[:-1];actual=tl[-1:]
    checks=dict(owner=state_hash(core)==pin,rng=rng_pin()==drng,clock=clocks(core)==dclock,carrier=len(log)==1 and log[0]['physical_ticks']==n,neutral=len(neutral)==n//8 and all(t['prompt']==PROMPT and t['status']=='refused_source_multiplicity' for t in neutral),transport=len(actual)==1 and actual[0]['status']=='source_chart',source=len(actual)==1 and actual[0]['source']==case['source'],map=len(actual)==1 and actual[0]['map_sha']==chart.map_sha)
    if not all(checks.values()):
     x['engineering_refusal']=dict(case=case,duration=n,checks=checks,transport=tl,carrier=log,observed_read=r);save();raise ValueError('native source/rollback guard '+str(checks))
    assert actual[0]['source_pin']==next(p.qualified.packet.source_pin for k,p in zip(chart.names,chart.pins,strict=True) if k==case['source'])
    row=dict(duration=n,case=case,read=r,transport=actual,neutral_transport=neutral,carrier=log,margins=raw_margins(r,core,case))
    if not fit:
     assert len(ticks)==r['report']['physical_ticks'];t=actual[0];key=(n,case['id']);first=dict(carrier=ticks[:n],preparation=ticks[n:n+2],stock_pole=t['stock_pole']['sha'],mixed_pole=t['mixed']['sha'],first_x=r['rows'][0]['x']['sha'])
     if arm=='baseline':held_reference[key]=first
     comp=held_reference[key];same=dict(carrier=first['carrier']==comp['carrier'],preparation=first['preparation']==comp['preparation'],stock_context=first['stock_pole']==comp['stock_pole'],mixed_context=first['mixed_pole']==comp['mixed_pole'],first_x=first['first_x']==comp['first_x']);row.update(observed_ticks=ticks,matched_initial=same);
     if not all(same.values()):x['held_physical_refusal']=True
    out.append(row)
  return out
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);actual_stock=norm(A,B);historical_stock=float(cap['stock_update_norm']);budget=min(actual_stock,historical_stock);used=norm(A,D);inc=budget-used;assert inc>0; x.update(D_rest_sha=dpin,D_sha=data_sha256(D),D_rng_sha=drng,D_clock=dclock,A_sha=data_sha256(A),B_sha=data_sha256(B),stock_cap=budget,actual_AB_norm=actual_stock,historical_stock_norm=historical_stock,original_used=used,increment_cap=inc);del pair,cand;gc.collect()
  x['initial']=evaldocs(fits,True,dpin);evidence={};qualified=gather(core,x['initial'],evidence);x['evidence']=list(evidence.values());save();print('initial',len(evidence),qualified,flush=True)
  if not qualified:x.update(status='complete',selected=None,refused='missing_actual_first_event');save();return
  chosen=None;chosen_cols=None
  for i in range(MAX_ROUNDS):
   X,y=arrays(evidence);r=solve(D.numpy(),X,y,cap=inc,qualified=True,margin=MARGIN,audit_mode='cached',seed=seed);rr={k:v for k,v in vars(r).items() if k!='candidate'};rr.update(index=i,panel=list(evidence.values()));x['rounds'].append(rr);save();print('solve',i,r.status,r.norm,r.lower,flush=True)
   if r.status!='fit_only_candidate':break
   C=materialize(D,r);cols=list(r.columns);mar=panel_margins(C,X,y);nn=norm(C,D);total=norm(C,A);rr.update(native_margins=mar,actual_increment=nn,total_A_norm=total,candidate_sha=data_sha256(C),candidate_columns=cols)
   if nn>inc+1e-8 or total>budget+1e-8 or min(mar)<MARGIN:rr['native_refused']=True;save();break
   set_projector(core,C);cpin=state_hash(core);rr['fit']=evaldocs(fits,True,cpin);n0=len(evidence);all_complete=all(v['read']['report']['completed_correct']==1 for v in rr['fit']);ok=gather(core,rr['fit'],evidence,corrective=not all_complete);rr['corrective_used']=not all_complete;rr['added_evidence']=len(evidence)-n0;rr['all_complete']=all_complete;nx,ny=arrays(evidence);rr['post_margins']=panel_margins(C,nx,ny);x['evidence']=list(evidence.values());save();print('fit',i,rr['all_complete'],n0,len(evidence),min(rr['post_margins']),flush=True)
   if not ok:break
   if rr['all_complete'] and min(rr['post_margins'])>=MARGIN:chosen=C;chosen_cols=cols;break
   set_projector(core,D);assert state_hash(core)==dpin
  if chosen is None:x.update(status='complete',selected=None,refused='no_sealed_fit_invariance');save();return
  # Freeze candidate before any null search or held. A no-op is a FIT ceiling, not causal contrast.
  X,y=arrays(evidence);X0=np.stack([unpack(z['x']).reshape(-1) for z in evidence.values() if z['duration']==0]);x['selected']=len(x['rounds'])-1;x['seal']=dict(fit_only=True,held_candidates_not_tuned=True,candidate_sha=data_sha256(chosen),total_A_norm=norm(A,chosen),increment=norm(D,chosen),columns=chosen_cols)
  torch.save(dict(candidate_columns=chosen[:,chosen_cols],columns=chosen_cols,D_sha=data_sha256(D),seal=x['seal']),a.out.with_suffix('.candidate_local.pt'));save()
  if not chosen_cols or norm(D,chosen)==0:x.update(status='complete',held_refused='no_nonzero_update',controls={'duration0_null':{'status':'no_nonzero_update'},'all_span_null':{'status':'no_nonzero_update'}},attempts=[]);save();return
  S0,s0=orientation(A,D,chosen,X0,chosen_cols,seed,budget,inc);S,attempts=search(A,D,chosen,X,chosen_cols,seed,budget,inc);x['controls']={'duration0_null':s0,'all_span_null':attempts[-1]};x['attempts']=attempts;save()
  if not s0['admitted'] or S is None:x.update(status='complete',held_refused='strict_control_not_qualified');save();return
  x['control_seal']=dict(fit_only=True,held_candidates_not_tuned=True,offset=attempts[-1]['offset'],candidate_sha=data_sha256(S),original_robust_unchanged=data_sha256(chosen));save()
  x['held']={}
  for arm,W in [('baseline',D),('duration0_null',S0),('all_span_null',S),('robust',chosen)]:
   set_projector(core,W);pin=state_hash(core);x['held'][arm]=dict(projector_sha=data_sha256(W),rows=evaldocs(held,False,pin,arm));save()
  x['status']='complete';save()
 finally:core.close()
if __name__=='__main__':main()

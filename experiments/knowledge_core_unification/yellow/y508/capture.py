"""Actual stock pre/current local reachability capture. No tonic applied and
no branch carrier expenditure; reachability is hypothetical guarded local
comparator only, actual Mesh event independently labelled from stock frame.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
from functools import wraps
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin,predict
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y450.run import read,arr,set_projector
from experiments.knowledge_core_unification.yellow.y387.local import arr as native_arr
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y465.run import candidate
from experiments.knowledge_core_unification.yellow.y483.capture import before,STAT,PYR,DEN
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y501.tonic import Limits,plan,unpack

NEUTRAL=tuple(range(28071,28100,2));TRAINED=tuple(range(28101,28130,2));PROMPTS=('Observe the neutral laboratory reference.','Describe a neutral sensory reference.','Record the background context.','Retrieve the current reference frame.');D_PROMPTS=('Report the recorded observation.','Observe the neutral laboratory reference.','Retrieve the current reference frame.');LIM=Limits()
def chem(core,tick):
 c=core.chemistry;return dict(tick=tick,phase=str(c.phase),atp=[float(v) for v in c.zone_atp[:2]],ado=[float(v) for v in c.zone_ado[:2]],global_ado=float(c.s.ado))
def args_receipt(a,kw):
 def val(v):
  if isinstance(v,torch.Tensor):return packed(v)
  if v is None or isinstance(v,(bool,int,float,str)):return v
  return dict(type=type(v).__name__,sha=data_sha256(v))
 return dict(args=[val(v) for v in a],kwargs={k:val(v) for k,v in kw.items()})
def query(core,prompt):return core._prepare_language_query(prompt,core.compute_stimulus_vec64(core.encode_text(prompt)),fast=False,hippocampal_learning_override=False)
def freeze(core):
 core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False

def warm(core,prompt):
 frames=[];tick=core.life.tick;s=clocks(core)
 def hook(*a,**kw):
  o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
 with scoped(core.life,'tick',hook):query(core,prompt)
 assert len(frames)==8 and clocks(core)==(s[0]+8,s[1]+8);return frames

def sample(core,schedule,hist0,instance_hook=False):
 """schedule list of (context,prompt), each native query exactly8 ticks."""
 pyrs=[c.pyr for c in core.moe_cortex.columns];P=type(pyrs[0]);orig=P.step;zones={id(p):z for z,p in enumerate(pyrs)};hist=[list(v) for v in hist0];rows=[];tick=core.life.tick;start=clocks(core);active=False;local={};current_pre=None;context=0;slot=0
 def local_call(self,z,call,*a,**kw):
  if z is None or not active:return call(*a,**kw)
  assert z not in local;st=clocks(core);assert st[0]==st[1]==current_pre['clock'][0]+1;ch=chem(core,st[0]);pr=native_arr(self.refr);pre_refr=unpack(current_pre['pyr_raw'][z]['refr']).reshape(-1);r=dict(tick=st,inputs=args_receipt(a,kw),current_refr=packed(self.refr),refr_matches_pre=bool(np.array_equal(pr,pre_refr)),chem=ch,plan=None,comparator_valid=False)
  try:
   g,k,e,sp=predict(self,a,kw);tp=plan(g,k,e,sp,chem=ch,tick=st[0],zone=z,limits=LIM,spent_units=0,mode='active');r['plan']=tp;r['eligible_subset_pre_refr']=bool(np.all(~e|(pre_refr<=0)))
  except ValueError as ex:r['refusal']=str(ex)
  # IMPORTANT: actual call always stock, never apply hypothetical tonic.
  o=call(*a,**kw);r.update(actual_s=packed(o.s),actual_v_s_pre_reset=packed(o.v_s_pre_reset),actual_theta_eff=packed(o.theta_eff),actual_tonic=packed(a[3]))
  if r['plan'] is not None:
   ag=native_arr(o.v_s_pre_reset)-native_arr(o.theta_eff);ss=native_arr(o.s)>0;r['comparator_valid']=bool(np.array_equal(ag,g) and np.array_equal(ss,sp));r['reachable']=bool(r['comparator_valid'] and tp['status']=='active_planned' and tp['extra_units']>0) if r['comparator_valid'] else None
  else:r['reachable']=None
  local[z]=r;return o
 @wraps(orig)
 def pyr(self,*a,**kw):return local_call(self,zones.get(id(self)),lambda *a,**kw:orig(self,*a,**kw),*a,**kw)
 def hook(*a,**kw):
  nonlocal active,local,current_pre,slot
  st=clocks(core);x=a[1] if len(a)>1 else kw['x'];current_pre=before(core,x,hist[-8:],context,slot);local={};active=True
  try:
   if instance_hook:
    with ExitStack() as inner:
     for z,col in enumerate(core.moe_cortex.columns):
      pool=col.pyr;call=pool.step
      def inst(*args,_p=pool,_z=z,_call=call,**kwargs):return local_call(_p,_z,_call,*args,**kwargs)
      inner.enter_context(scoped(pool,'step',inst))
     o=tick(*a,**kw)
   else:o=tick(*a,**kw)
  finally:active=False
  end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];ev=opportunities(ff)[0,:,0].tolist();hist.append(ev);reach=[local[z]['reachable'] if z in local else None for z in range(2)];rows.append(dict(pre=current_pre,frame=ff[0],targets=ev,local=[local.get(z) for z in range(2)],reachable=reach));slot+=1;return o
 with ExitStack() as st:
  if not instance_hook:st.enter_context(scoped(P,'step',pyr))
  st.enter_context(scoped(core.life,'tick',hook))
  for context,prompt in schedule:
   slot=0;query(core,prompt);assert slot==8
 assert len(rows)==len(schedule)*8 and clocks(core)==(start[0]+len(rows),start[1]+len(rows));return rows

def neutral(seed,assets,d,save):
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  freeze(core);wt=learned(core);d['frozen_weight_sha']=wt;frames=warm(core,PROMPTS[0]);d['warmup']=frames;d['physical_ticks']+=8;hist=opportunities(frames)[:,:,0].tolist();start=clocks(core);schedule=[((i+seed)%4,PROMPTS[(i+seed)%4]) for i in range(5) for _ in range(3)];rows=sample(core,schedule,hist);assert learned(core)==wt;d['physical_ticks']+=len(rows);d['episodes']=[dict(context='neutral_continuous',start=start,history=hist,rows=rows,rollback_exact=False)];d['admitted']=True;d['status']='complete';save()
 finally:core.close()

def trained(seed,assets,d,save):
 w,m,sources,fits,_unused=fixture(seed);core,lex,chart=make_core(seed,assets,w,m);loop=core.spiking_language_loop;d.update(chart_sha=chart.map_sha,teaching_frames=[],training=[],fit={})
 def teach(i):
  src=sources[i];start=clocks(core);tick=core.life.tick;frames=[]
  def hook(*a,**kw):
   o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
  with scoped(core.life,'tick',hook):
   pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(s),core.encode_text(src['answer'])) for s in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'))
  end=clocks(core);assert end[0]-start[0]==end[1]-start[1]==len(frames);d['physical_ticks']+=len(frames);d['teaching_frames']+=frames;d['training'].append(dict(phase=src['phase'],ticks=len(frames),start=start,end=end));save();return loop.w_projector.detach().clone()
 def fr(name,cases):
  r=read(core,cases,fit=True);d['fit'][name]=r;d['physical_ticks']+=r['report']['physical_ticks'];save();return r
 try:
  loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);routes=[]
  with route(core,lex,chart,m,'source_chart',routes):
   A=teach(0);B=teach(1);set_projector(core,A);prior=fr('prior',fits);oldids={x['id'] for x in fits[:2]};old=[r for r in prior['report']['rows'] if r['case_id'] in oldids]
   if len(old)!=2 or not all(r['completed_correct'] for r in old):d.update(status='old_fit_refused',routes=len(routes));save();return
   X=np.stack([arr(r['x']) for r in prior['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);new=[]
   for c in fits[2:]:
    z=next((r for r in prior['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']),None)
    if z is None:d.update(status='new_event_refused',routes=len(routes));save();return
    new.append(dict(id=c['id'],x=z['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
   D,info=candidate(A,B,X,new);d['solves']=[info];save()
   if D is None:d.update(status='FIT_solver_refused',routes=len(routes));save();return
   set_projector(core,D);fitD=fr('candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):
    earned=[]
    for z in new:
     rr=[r for r in fitD['rows'] if r['id']==z['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
     if r0 is None or r0['selected']!=z['target'] or r0['x']['sha']!=z['x']['sha'] or r1 is None:break
     earned.append(dict(id=z['id'],x=r1['x'],target=core.eos_token_id,earned_eos=True))
    if len(earned)==2:
     v,info=candidate(A,B,X,new+earned);d['solves'].append(info)
     if v is not None:D=v;set_projector(core,D);fitD=fr('joint_candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):d.update(status='FIT_native_refused',routes=len(routes));save();return
  # Scope exact protected D-rest admission; no held speech probe.
  d['routes']=len(routes);d['admitted']=True;pin=state_hash(core);rp=rng_pin();wt=learned(core);rest=clocks(core);d.update(D_rest_sha=pin,D_rng_sha=rp,D_clock=rest,frozen_weight_sha=wt)
  hist=opportunities(d['teaching_frames'][-8:])[:,:,0].tolist();d['rest_history']=hist;q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sources[0]['id'],'patient'));before_h=q.validate(m).payload;d['source_field_sha']=q.packet.h_sha
  for i,prompt in enumerate(D_PROMPTS):
   with core.evaluation_context():rows=sample(core,[(i,prompt)]*8,hist,instance_hook=True)
   assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==rest and learned(core)==wt and q.validate(m).payload==before_h;d['physical_ticks']+=len(rows);d['episodes'].append(dict(context=i,start=rest,history=hist,rows=rows,rollback_exact=True));save()
  d['status']='complete';save()
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;regime='neutral' if seed in NEUTRAL else 'trained';ids=NEUTRAL if regime=='neutral' else TRAINED;assert seed in ids;i=ids.index(seed);cohort='fit' if i<6 else 'cal' if i<9 else 'held';torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 out=a.directory/f'{seed}.json';d=dict(seed=seed,regime=regime,cohort=cohort,trained=(i%2==1 if regime=='neutral' else True),status='running',physical_ticks=0,episodes=[],stat_names=STAT,pyr_names=PYR,dendrite_names=DEN,tonic_limits=dict(min_spikes=1,max_spikes=3,per_cell_cap=6.,per_call_extra=6.,cumulative_extra=24.),scope='actual stock local P step; hypothetical reachability only, no branch injection or tonic applied')
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 try:
  (neutral if regime=='neutral' else trained)(seed,a.assets,d,save)
  print(seed,d['status'],d['physical_ticks'],[sum(r['targets'][z] for ep in d['episodes'] for r in ep['rows']) for z in range(2)],[sum(r['reachable'][z] is True for ep in d['episodes'] for r in ep['rows']) for z in range(2)],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
if __name__=='__main__':main()

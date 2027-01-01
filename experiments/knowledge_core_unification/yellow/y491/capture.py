"""Fresh independent trained-B/D-rest physical domain, no held answer use.
Known-registry A→B actual native lessons and FIT-only protected projector;
only after complete old/new FIT admission capture neutral physical episodes
from the same exact D-rest. Restore baseline between episodes, no hidden reset
inside a physical carrier. Actual last eight teaching events seed history.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import scoped
from ..y434.calibration import state_hash,clocks,rng_pin
from ..y448.run import frame,learned
from ..y450.run import read,arr,set_projector
from ..y451.event import opportunities
from ..y459.capture import fixture,make_core,route
from ..y465.run import candidate
from ..y483.capture import before,STAT,PYR,DEN
from ziwago.app.data import TokenizedDialogPair
FIT=(28001,28003,28005,28007,28009,28011);CAL=(28013,28015,28017);HELD=(28019,28021,28023,28025,28027,28029)
PROMPTS=('Report the recorded observation.','Observe the neutral laboratory reference.','Retrieve the current reference frame.');T=64

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in FIT+CAL+HELD
 w,m,sources,fits,_unused_held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);loop=core.spiking_language_loop;out=a.directory/f'{seed}.json';d=dict(seed=seed,cohort='fit' if seed in FIT else 'cal' if seed in CAL else 'held',trained=True,status='running',sources=sources,chart_sha=chart.map_sha,physical_ticks=0,teaching_frames=[],training=[],fit={},episodes=[],stat_names=STAT,pyr_names=PYR,dendrite_names=DEN)
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 def teach(i):
  src=sources[i];start=clocks(core);tick=core.life.tick;frames=[]
  def hook(*arg,**kw):
   o=tick(*arg,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
  with scoped(core.life,'tick',hook):
   # Y459 fixture stores literal FIT prompt strings.
   pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(s),core.encode_text(src['answer'])) for s in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'))
  end=clocks(core);assert end[0]-start[0]==end[1]-start[1]==len(frames) and [f['tick'] for f in frames]==list(range(start[0]+1,end[0]+1));d['physical_ticks']+=len(frames);d['teaching_frames']+=frames;d['training'].append(dict(phase=src['phase'],ticks=len(frames),start=start,end=end));save();return loop.w_projector.detach().clone()
 def f_read(name,cases):
  r=read(core,cases,fit=True);d['fit'][name]=r;d['physical_ticks']+=r['report']['physical_ticks'];save();return r
 try:
  loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);routes=[]
  with route(core,lex,chart,m,'source_chart',routes):
   A=teach(0);B=teach(1);set_projector(core,A);prior=f_read('prior',fits);oldids={x['id'] for x in fits[:2]};newids={x['id'] for x in fits[2:]};old=[r for r in prior['report']['rows'] if r['case_id'] in oldids]
   if len(old)!=2 or not all(r['completed_correct'] for r in old):d.update(status='old_fit_refused',routes=len(routes));save();return
   X=np.stack([arr(r['x']) for r in prior['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);new=[]
   for c in fits[2:]:
    z=next((r for r in prior['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']),None)
    if z is None:d.update(status='new_event_refused',routes=len(routes));save();return
    new.append(dict(id=c['id'],x=z['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
   D,info=candidate(A,B,X,new);d['solves']=[info];save()
   if D is None:d.update(status='FIT_solver_refused',routes=len(routes));save();return
   set_projector(core,D);fitD=f_read('candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):
    earned=[]
    for z in new:
     rr=[r for r in fitD['rows'] if r['id']==z['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
     if r0 is None or r0['selected']!=z['target'] or r0['x']['sha']!=z['x']['sha'] or r1 is None:break
     earned.append(dict(id=z['id'],x=r1['x'],target=core.eos_token_id,earned_eos=True))
    if len(earned)==2:
     v,info=candidate(A,B,X,new+earned);d['solves'].append(info)
     if v is not None:D=v;set_projector(core,D);fitD=f_read('joint_candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):d.update(status='FIT_native_refused',routes=len(routes));save();return
  # No HELD evaluation or target-based carrier/model choice.
  d['routes']=len(routes);d['admitted']=True;pin=state_hash(core);rp=rng_pin();wt=learned(core);rest=clocks(core);d.update(D_rest_sha=pin,D_rng_sha=rp,D_clock=rest,frozen_weight_sha=wt)
  assert len(d['teaching_frames'])>=8;last8=opportunities(d['teaching_frames'][-8:])[:,:,0].tolist();d['rest_history']=last8
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sources[0]['id'],'patient'));before_h=q.validate(m).payload;d['source_field_sha']=q.packet.h_sha
  for context,prompt in enumerate(PROMPTS):
   ep=dict(context=context,prompt=prompt,start=rest,history=last8,rows=[]);hist=[list(v) for v in last8];tick=core.life.tick;slot=0
   def hook(*arg,**kw):
    nonlocal slot
    x=arg[1] if len(arg)>1 else kw['x'];st=clocks(core);pre=before(core,x,hist[-8:],context,slot);o=tick(*arg,**kw);end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0]==end[1];ev=opportunities(ff)[0,:,0].tolist();ep['rows'].append(dict(pre=pre,frame=ff[0],targets=ev));hist.append(ev);slot+=1;return o
   with core.evaluation_context():
    with scoped(core.life,'tick',hook):
     for _ in range(T//8):slot=0;core._prepare_language_query(prompt,core.compute_stimulus_vec64(core.encode_text(prompt)),fast=False,hippocampal_learning_override=False);assert slot==8
    assert len(ep['rows'])==T and clocks(core)==(rest[0]+T,rest[1]+T)
   assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==rest and learned(core)==wt and q.validate(m).payload==before_h;d['physical_ticks']+=T;ep['rollback_exact']=True;d['episodes'].append(ep);save()
  d['status']='complete';save();print(seed,d['physical_ticks'],[sum(r['targets'][z] for ep in d['episodes'] for r in ep['rows']) for z in range(2)],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()

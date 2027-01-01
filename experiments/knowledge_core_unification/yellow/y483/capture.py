"""Native opportunity learning: same-tick labels paired only with *pre-tick*
actual physiological summaries and previous physical event history.
No sidecar or target-conditioned action, frozen knowledge/learning during capture.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ..y427.native_adapter import scoped,packed
from ..y434.calibration import clocks
from ..y448.run import frame,learned
from ..y451.event import opportunities
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
FIT=(27911,27913,27915,27917,27919,27921);CAL=(27923,27925,27927);HELD=(27929,27931,27933,27935,27937,27939)
PROMPTS=('Observe the neutral laboratory reference.','Describe a neutral sensory reference.','Record the background context.','Retrieve the current reference frame.')
PYR=('v_s','v_d','v_a','refr','ca','energy','ado_i','allo','noise');DEN=('branch_v','plateau');STAT=('mean','std','min','max','q10','median','q90','positive_fraction','zero_fraction');N=5

def stat(a):
 x=a.detach().cpu().double().numpy().ravel();assert len(x)>0 and np.isfinite(x).all();return [float(x.mean()),float(x.std()),float(x.min()),float(x.max()),*map(float,np.quantile(x,[.1,.5,.9])),float(np.mean(x>0)),float(np.mean(x==0))]

def before(core,x,history,context,slot):
 c=core.chemistry;chem=[];phys=[];pyr_raw=[]
 for z,col in enumerate(core.moe_cortex.columns):
  chem.append([float(c.zone_atp[z]),float(c.zone_ado[z]),float(c.zone_load[z]),float(c.s.ado)])
  pp={name:stat(getattr(col.pyr,name)) for name in PYR};dd={name:stat(getattr(col.dendrite,name)) for name in DEN};eligible=col.pyr.refr.detach().cpu().numpy()<=0;phys.append(dict(pyr=pp,dendrite=dd,refr_eligible=float(eligible.mean())))
  # raw only for physical audit of simple somatic/refractory controls (not future).
  pyr_raw.append({name:packed(getattr(col.pyr,name)) for name in ('v_s','v_d','refr')})
 mesh=stat(core.moe_cortex.synaptic_mesh.population_state);return dict(clock=clocks(core),context=context,slot=slot,phase=str(c.phase),chem=chem,phys=phys,mesh=mesh,input=stat(x),history=history,pyr_raw=pyr_raw)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in FIT+CAL+HELD
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);out=a.directory/f'{seed}.json';d=dict(seed=seed,cohort='fit' if seed in FIT else 'cal' if seed in CAL else 'held',trained=(FIT+CAL+HELD).index(seed)%2==1,rows=[],physical_ticks=0,status='running',stat_names=STAT,pyr_names=PYR,dendrite_names=DEN)
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False;weight=learned(core);d['frozen_weight_sha']=weight
  hist=[];tick=core.life.tick;context=0;slot=0;capture=False
  def hook(*arg,**kw):
   nonlocal slot
   x=arg[1] if len(arg)>1 else kw['x'];start=clocks(core);hist0=[list(v) for v in ([[-1,-1]]*max(0,8-len(hist))+hist[-8:])];b=before(core,x,hist0,context,slot) if capture else None
   o=tick(*arg,**kw);end=clocks(core);fr=[frame(f) for f in o.zone_event_frames];assert len(fr)==1 and end==(start[0]+1,start[1]+1) and fr[0]['tick']==end[0]==end[1];ev=opportunities(fr)[0,:,0].tolist();hist.append(ev);d['physical_ticks']+=1
   if capture:d['rows'].append(dict(pre=b,frame=fr[0],targets=ev))
   slot+=1;return o
  with scoped(core.life,'tick',hook):
   core._prepare_language_query(PROMPTS[0],core.compute_stimulus_vec64(core.encode_text(PROMPTS[0])),fast=False,hippocampal_learning_override=False);assert len(hist)==8
   d['warmup_events']=hist.copy();capture=True
   for i in range(N):
    context=(i+seed)%4;prompt=PROMPTS[context]
    for _ in range(3):
     slot=0;start=clocks(core);core._prepare_language_query(prompt,core.compute_stimulus_vec64(core.encode_text(prompt)),fast=False,hippocampal_learning_override=False);assert slot==8 and clocks(core)==(start[0]+8,start[1]+8)
    assert learned(core)==weight;save()
  d['status']='complete';assert len(d['rows'])==N*24;save();print(seed,d['physical_ticks'],[sum(r['targets'][z] for r in d['rows']) for z in range(2)],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()

"""Native controlled sparse route-lock schedule: actual current refractories
before and after native analytic rehydration. No source/branch/tonic."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y485.online import unpack
def event_pair(frame,tick):
 assert frame['tick']==tick;sp=unpack(frame['spikes']);src=unpack(frame['source']);assert sp.shape==(3,1,128);return tuple(bool(z in frame['active'] and np.any(sp[z]>0) and np.any(src==z)) for z in range(3))
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze,PROMPTS
from experiments.knowledge_core_unification.yellow.y536.refractory import predict
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28255,28259,28261)
SCHEDULE=([0,1],[0,1],[0,1],[0,1],[1,2],[1,2],[1,2],[1,2],[1,2],[0,2],[0,1],[0,2])*2
def run(seed,assets,out):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(3,128),speech_representation='coincidence',collect_telemetry=False);d=dict(seed=seed,trained=seed==28259,status='running',physical_ticks=0,rows=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  freeze(core);wt=learned(core);d['frozen_weight_sha']=wt;d['warmup']=warm(core,PROMPTS[0]);d['physical_ticks']+=8
  x=core.compute_stimulus_vec64(core.encode_text(PROMPTS[0]));save()
  for i,locked in enumerate(SCHEDULE):
   st=clocks(core);assert st[0]==st[1];r=dict(index=i,start=st,route_lock_ids=locked,pre=[],local={})
   for z,col in enumerate(core.moe_cortex.columns):
    f=packed(col.pyr.refr);last=int(core.moe_cortex.column_last_active_tick[z]);pred,cert=predict(unpack(f),clock=st[0],next_tick=st[0]+1,last_active=last,dt=float(col.pyr.cfg.dt),zone=z);r['pre'].append(dict(raw=f,predicted=packed(col.pyr.refr.new_tensor(pred)),certificate=cert))
   def local(pool,z,call,*a,**kw):
    assert z not in r['local'];before=packed(pool.refr);o=call(*a,**kw);r['local'][z]=dict(current=before,actual_spikes=packed(o.s));return o
   with ExitStack() as ctx:
    for z,col in enumerate(core.moe_cortex.columns):
     pool=col.pyr;call=pool.step
     def hook(*a,_p=pool,_z=z,_call=call,**kw):return local(_p,_z,_call,*a,**kw)
     ctx.enter_context(scoped(pool,'step',hook))
    o=core.life.tick(core,x,route_lock_ids=locked,hippocampal_learning_override=False)
   end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1);r['frame']=ff[0];r['events']=list(event_pair(ff[0],end[0]));r['end']=end;d['physical_ticks']+=1;d['rows'].append(r);save()
   for z,lr in r['local'].items():
    assert np.array_equal(unpack(lr['current']),unpack(r['pre'][z]['predicted'])),'native comparator refractory rehydration mismatch'
    if r['pre'][z]['certificate']['status']=='impossible_own_spike':assert not np.any(unpack(lr['actual_spikes'])>0) and not r['events'][z]
   assert learned(core)==wt
  d['status']='complete';save();print(seed,d['physical_ticks'],len(d['rows']),flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;run(a.seed,a.assets,a.directory/f'{a.seed}.json')

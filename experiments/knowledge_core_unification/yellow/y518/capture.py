"""Actual prolonged neutral stock load and fixed observation windows.
No chemical state edits or artificial low-energy injection. Separate
sampled current local reachability from actual current Mesh event.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y508.capture import warm,sample,freeze,query,chem,PROMPTS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(28181,28183,28187);WINDOWS=(0,256,512);LENGTH=64

def capture(seed,assets,out):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);d=dict(seed=seed,trained=seed==28183,status='running',physical_ticks=0,windows=[],load_frames=[])
 def save():out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  if d['trained']:
   t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'));d['physical_ticks']+=clocks(core)[0]-t[0]
  freeze(core);wt=learned(core);d['frozen_weight_sha']=wt;frames=warm(core,PROMPTS[0]);d['warmup']=frames;d['physical_ticks']+=8;start=clocks(core);d['start']=start;hist=opportunities(frames)[:,:,0].tolist();elapsed=0
  def load(n):
   nonlocal elapsed
   tick=core.life.tick
   def hook(*a,**kw):
    nonlocal elapsed
    st=clocks(core);pre=chem(core,st[0]);o=tick(*a,**kw);end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];ev=opportunities(ff)[0,:,0].tolist();hist.append(ev);elapsed+=1;d['physical_ticks']+=1;d['load_frames'].append(dict(elapsed=elapsed,pre=pre,frame=ff[0],post=chem(core,end[0])))
    return o
   with scoped(core.life,'tick',hook):
    for _ in range(n//8):query(core,PROMPTS[0])
   assert learned(core)==wt
  for k in WINDOWS:
   assert elapsed<=k and (k-elapsed)%8==0;load(k-elapsed)
   assert elapsed==k and clocks(core)==(start[0]+elapsed,start[1]+elapsed)
   h=hist[-8:];rows=sample(core,[(0,PROMPTS[0])]*(LENGTH//8),h,instance_hook=True);assert len(rows)==LENGTH
   d['windows'].append(dict(offset=k,history=h,rows=rows));hist.extend(r['targets'] for r in rows);elapsed+=LENGTH;d['physical_ticks']+=LENGTH;assert learned(core)==wt;save()
  assert elapsed==WINDOWS[-1]+LENGTH;d['status']='complete';save();print(seed,d['physical_ticks'],[(w['offset'],sum(r['targets'][0]+r['targets'][1] for r in w['rows']),w['rows'][0]['pre']['chem']) for w in d['windows']],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;capture(a.seed,a.assets,a.directory/f'{a.seed}.json')

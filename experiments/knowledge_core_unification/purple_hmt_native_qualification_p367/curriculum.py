"""P383: current HMT3 stock birth vs source-diverse equal-lesson curriculum.
Independent fixed seeds, original old/A/B held apart from augmentation.
24 waves x 4 lessons, same training controls and target dose; actual tick
and token counts reported separately. Candidate knowledge not used to select
owners or train held-out formulations. No new defaults.
"""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .birth import OLD,OLD_HELD,A,B,ASSETS,saved_json
from .hmt3_live import RUNTIME
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(12551,12553)
AUG=tuple((t.format(name),label)for name,label in (('quartz','white'),('obsidian','black'))for t in ('Recall the colour recorded for the lamp labelled {}.','The record identifies a lamp as {}. Which colour?'))
assert not {p for p,t in AUG}&{p for p,t in OLD+OLD_HELD+A+B}
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=('stock','diverse'),required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();runtime=runtime_package_sha256(q.root);assert runtime==RUNTIME and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve()
 for f,h in ASSETS.items():assert sha256((q.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1);core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  initial=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));waves=[];ev=[];physical=0
  for wave in range(1,25):
   source=OLD if q.arm=='stock' or wave%2 else AUG;lessons=[TokenizedDialogPair('p383-'+str(i),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.)for i,(p,t) in enumerate(source)]
   st=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(lessons,wave_idx=wave,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-st;physical+=ticks;waves.append(dict(wave=wave,ticks=ticks,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens'),source_tokens=sum(len(core.encode_text(p))for p,t in source),target_tokens=sum(len(core.encode_text(t))for p,t in source)))
   if wave in (8,16,24):
    g={'old':test_rows(core,OLD+OLD_HELD,torch),'monitor':test_rows(core,A,torch)};physical+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for rows in g.values()for x in rows);scores={k:sum(r['free_correct']for r in v)for k,v in g.items()};ev.append(dict(wave=wave,groups=g,scores=scores));print(seed,q.arm,wave,scores,flush=True)
  pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));qualified=ev[-1]['scores']=={'old':6,'monitor':6};confirm=test_rows(core,B,torch);bticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in confirm);physical+=bticks;assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  bpath=q.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,state=pin,rows=confirm,ticks=bticks))
  if qualified:torch.save(dict(seed=seed,state=core.export_runtime_state(),pin=pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),q.out.with_suffix('.pt'))
  saved_json(q.out,dict(scope='P383 current HMT3 matched curriculum',seed=seed,arm=q.arm,runtime=runtime,assets=ASSETS,qualified=qualified,initial=initial,final_pin=pin,waves=waves,evaluations=ev,physical_ticks=physical,confirmation_sha=sha256(bpath.read_bytes()).hexdigest(),result=dict(final_pin=pin)))
 finally:core.close()
if __name__=='__main__':main()

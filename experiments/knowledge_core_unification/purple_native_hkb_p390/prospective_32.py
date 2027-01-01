"""Fresh preregistered fixed 32-wave native old/monitor qualification."""
import argparse,hashlib,random,json,os
from pathlib import Path
import numpy as np
from .birth import CURRENT_COMMON
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

SEEDS=(12623,12629,12637)
RUNTIMES={'start-common':CURRENT_COMMON,'hmt12-fallback':SOURCE}

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('assets','root','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--arm',choices=RUNTIMES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
 runtime=runtime_package_sha256(a.root);assert runtime==RUNTIMES[a.arm] and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  initial=pin();waves=[];panels=[];training_ticks=0;evaluation_ticks=0;Bpanels=[]
  for i in range(1,33):
   pairs=[TokenizedDialogPair('p289-'+str(j),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for j,(q,t) in enumerate(OLD)]
   t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-t
   assert len(loop.token_ids)==50257
   training_ticks+=ticks;waves.append(dict(wave=i,ticks=ticks,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')))
   print(a.arm,seed,'wave',i,'ticks',ticks,flush=True)
   if i in (16,32):
    post=pin();w=data_sha256(loop.w_projector)
    groups={}
    for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
     rows=test_rows(core,cases,torch)
     assert pin()==post and data_sha256(loop.w_projector)==w
     groups[name]=rows;evaluation_ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks'] for x in rows)
    # No interim scores or B feedback: preserve complete panels but never
    # condition a training wave or decision on A/B results.
    Bpanels.append(dict(wave=i,pin=post,rows=groups.pop('confirmation')))
    scores={g:sum(x['free_correct'] for x in rs)for g,rs in groups.items()}
    panels.append(dict(wave=i,pin=post,projector_sha=w,groups=groups,scores=scores))
  qualified=panels[-1]['scores']=={'old':6,'monitor':6};assert pin()==panels[-1]['pin']
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,arm=a.arm,panels=Bpanels))
  if qualified:
   cp=a.out.with_suffix('.pt');assert not cp.exists()
   tmp=cp.with_suffix('.tmp');torch.save(dict(seed=seed,state=core.export_runtime_state(),pin=pin(),torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),tmp);os.replace(tmp,cp)
  saved_json(a.out,dict(scope='prospective source-paired fixed 32-wave native birth, no A/B fit',seed=seed,arm=a.arm,runtime=runtime,assets=ASSETS,initial_pin=initial,final_pin=pin(),qualified=qualified,training_ticks=training_ticks,evaluation_ticks=evaluation_ticks,physical_ticks=training_ticks+evaluation_ticks,confirmation_sha=sha(bpath),panels=panels,waves=waves))
  # Post-seal private diagnostic retention only, not a qualification change.
  if not qualified:
   cp=a.out.with_suffix('.diagnostic.pt');assert not cp.exists()
   owner_pin=pin();state=core.export_runtime_state();assert data_sha256(state)==owner_pin
   tmp=cp.with_suffix('.tmp');torch.save(dict(seed=seed,state=state,pin=owner_pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),tmp);os.replace(tmp,cp);del state
   saved_json(a.out.with_suffix('.diagnostic-private.json'),dict(scope='private post-seal unqualified diagnostic only',qualified=False,seed=seed,arm=a.arm,runtime=runtime,owner_pin=owner_pin,outcome_sha=sha(a.out),confirmation_sha=sha(bpath),script_sha=sha(Path(__file__)),snapshot_bytes=cp.stat().st_size,snapshot_sha=sha(cp)))
  print(a.arm,seed,'sealed',qualified,[x['scores']for x in panels],flush=True)
 finally:core.close()
if __name__=='__main__':main()

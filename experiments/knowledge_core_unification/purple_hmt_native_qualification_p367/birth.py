"""P367: stock pathway comparison on exact independently identified runtime packages.
Run in separate processes with the specified source in PYTHONPATH. Historical
source is a control, never relabelled as evidence for another package.
"""
import argparse, hashlib, random, json
from pathlib import Path
import numpy as np
from ..purple_vsa2_prospective_owner_p348.birth import OLD,OLD_HELD,A,B,ASSETS,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
RUNTIMES={'historical':('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233),'hmt2':('c1e83049bd8bb8ff829faabb6f62a18740c5a48074648e86148f0d41c6f72f37',235),'staged':('d5d96f18117c2fa3e8c2ea1429678f17524f4942b21771f17a0416639a8ef075',235)}
RUNTIMES.update({'hmt3':('abc047160cde5e8359cbe133b9ccefdf2c22734dc95d3bbfc942066aa66366ef',237),'hmt3-staged':('668e8ab70093e1a8ca67f927e30e5d7707268112d75b7d3d43abb8c5f0ec825c',237)})
HISTORICAL=(11867,12109)
FRESH=(12401,12409,12413,12421,12433,12437)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=RUNTIMES,required=True);p.add_argument('--seed',type=int,choices=HISTORICAL+FRESH,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 runtime=runtime_package_sha256(a.root);assert runtime==RUNTIMES[a.mode] and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert hashlib.sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
  for q,t in OLD+OLD_HELD+A+B:core.encode_text(q);core.encode_text(t)
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  start=pin();waves=[];evals=[];ticks=0
  for i in range(1,17):
   pairs=[TokenizedDialogPair('p348-'+str(j),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.) for j,(q,t) in enumerate(OLD)]
   st=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-st;ticks+=n
   waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')))
   if i in (4,8,16):
    groups={'old':test_rows(core,OLD+OLD_HELD,torch)}
    if i==16:groups['monitor']=test_rows(core,A,torch)
    ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks'] for rows in groups.values() for x in rows)
    scores={g:sum(x['free_correct'] for x in rows) for g,rows in groups.items()};evals.append(dict(wave=i,groups=groups,scores=scores));print(seed,i,scores,flush=True)
  qualified=evals[-1]['scores']=={'old':6,'monitor':6};final=pin();confirmation=test_rows(core,B,torch);bticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks'] for x in confirmation);ticks+=bticks;assert pin()==final
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,state=final,rows=confirmation,ticks=bticks));
  if qualified and a.mode=='hmt2':
   cp=a.out.with_suffix('.pt');torch.save(dict(seed=seed,state=core.export_runtime_state(),pin=final,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),cp)
  saved_json(a.out,dict(scope='P367 independent HMT2 stock gate, not old guard approval',mode=a.mode,seed=seed,runtime=runtime,assets=ASSETS,initial=start,final_pin=final,qualified=qualified,waves=waves,evaluations=evals,physical_ticks=ticks,confirmation_sha=hashlib.sha256(bpath.read_bytes()).hexdigest(),W=data_sha256(loop.w_projector)))
 finally:core.close()
if __name__=='__main__':main()

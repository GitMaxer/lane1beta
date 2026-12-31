"""P379: current HMT3 requalification of exposed old-qualified seed12047 and
three independently preregistered new seeds, P310 stock training schedule.
No historical guard override; actual fresh source package identity checked.
"""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .birth import ASSETS,A,B,OLD,OLD_HELD,saved_json
from .birth import RUNTIMES
RUNTIME=RUNTIMES["hmt3"]
from ziwago.app.data import TokenizedDialogPair
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
RUNTIMES_QUAL={'hmt3':RUNTIME,'p262-historical':('9b7c355e6dd7eecf17926c0991f0cb772e1e8e9815698c9daed3cf1aea39d280',233),'hmt3-fallback':('0fc1b1035f243663fe334e99a60e87d0bbb944a994844c41d59901579d62de2c',237)}
SEEDS=(12047,12531,12533,12541)
def run(core,torch,seed,arm):
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 initial=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));waves=[];evals=[];ticks=0
 for i in range(1,17):
  pairs=[TokenizedDialogPair('p289-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.)for j,(p,t) in enumerate(OLD)];st=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');n=int(core.chemistry.tick)-st;ticks+=n;waves.append(dict(wave=i,ticks=n,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens')));assert len(loop.token_ids)==50257
  if i in (2,4,8,16):
   g=dict(old=test_rows(core,OLD,torch),held=test_rows(core,OLD_HELD,torch));ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for x in g.values()for r in x);scores={k:sum(r['free_correct']for r in v)for k,v in g.items()};evals.append(dict(wave=i,groups=g,scores=scores));print(seed,i,scores,flush=True)
 pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));return dict(seed=seed,arm=arm,initial=initial,qualified=evals[-1]['scores']=={'old':4,'held':2},final_pin=pin,physical_ticks=ticks,waves=waves,evaluations=evals)

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=RUNTIMES_QUAL,default='hmt3');p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.root);assert runtime==RUNTIMES_QUAL[a.mode] and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  r=run(core,torch,seed,'native');pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));assert pin==r['final_pin']
  monitor=test_rows(core,A,torch);aticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in monitor);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  count=sum(x['free_correct']for x in monitor);qualified=r['qualified'] and count==6
  confirm=test_rows(core,B,torch);bticks=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for x in confirm);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  bpath=a.out.with_suffix('.B-sealed.json');saved_json(bpath,dict(seed=seed,state=pin,rows=confirm,ticks=bticks))
  if qualified:
   cp=a.out.with_suffix('.pt');torch.save(dict(seed=seed,state=core.export_runtime_state(),pin=pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),cp)
  saved_json(a.out,dict(scope='P379/P384 exact stock/fallback requalification',mode=a.mode,seed=seed,runtime=runtime,assets=ASSETS,exposed=(seed==12047),qualified=qualified,old_qualified=r['qualified'],monitor=monitor,monitor_count=count,confirmation_sha=sha256(bpath.read_bytes()).hexdigest(),physical_ticks=r['physical_ticks']+aticks+bticks,result=r))
 finally:core.close()
if __name__=='__main__':main()

"""Matched physical native rehearsal with distinct ordered-residual cues.
No external readout, no projector intervention, no held-teacher training.
"""
import argparse,json,random
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ..y427.native_adapter import scoped
from ..y450.run import read
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(27541,27543,27547)
ARMS=('consistent_B_only','consistent_A_B','consistent_B_A','native_A_B')
def panel(seed,arm,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 rng=np.random.default_rng(seed+123);names=rng.permutation([f'held-{i}' for i in range(12)])[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();sources=[];cases=[]
 for i,(n,ans) in enumerate(zip(names,answers)):
  phase='A' if i==0 else 'B';fit=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hold=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fit,answer=ans))
  for j,p in enumerate(hold):cases.append(dict(id=n+f'-test{j}',phase=phase,train=fit[0],test=p,answer=ans))
 mode='native' if arm.startswith('native') else 'consistent';result=dict(seed=seed,arm=arm,mode=mode,sources=sources,cases=cases,train=[],read={},scope='equal 4-pair second phase native training; source-fit wording disjoint held wording; no projector intervention')
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);C=type(core);generate=C.pure_neural_generate_response
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:kw=dict(kw,query_preparation_mode=mode)
  return generate(self,*a,**kw)
 def teach(phase,order):
  pairs=[]
  for i,j in order:
   s=sources[i];ids=core.encode_text(s['fit'][j]);ans=core.encode_text(s['answer']);assert len(ans)==1 and not set(ans)&set(ids)
   pairs.append(TokenizedDialogPair('source-owned-zap-fit',ids,ans))
  start=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if phase=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode=mode);result['train'].append(dict(phase=phase,ticks=int(core.chemistry.tick)-start,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),order=order))
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with scoped(C,'pure_neural_generate_response',gw):
   teach('A',((0,0),(0,1)));result['read']['A']=read(core,cases);print(seed,arm,'A',result['train'][-1],[(r['observed_output'],r['completed_correct']) for r in result['read']['A']['report']['rows']],flush=True)
   order=((1,0),(1,1),(1,0),(1,1)) if arm.endswith('B_only') else ((1,0),(0,0),(1,1),(0,1)) if arm.endswith('B_A') else ((0,0),(1,0),(0,1),(1,1))
   teach('B',order);result['read']['B']=read(core,cases);print(seed,arm,'B',result['train'][-1],[(r['observed_output'],r['completed_correct']) for r in result['read']['B']['report']['rows']],flush=True)
  result['status']='complete'
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));raise
 finally:outpath.write_text(json.dumps(result,allow_nan=False));core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS
 for arm in ARMS:panel(a.seed,arm,a.assets,a.directory/f'{a.seed}-{arm}.json')
if __name__=='__main__':main()

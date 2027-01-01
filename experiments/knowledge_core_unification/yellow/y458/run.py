"""Source-stable independent lexical identity lane: ordinary native A→B.
Stock contextual CA3 cleanup remains observed; no answer or field value is
consumed by the source chart. Local training and native decoder unchanged.
"""
import argparse,json,random
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.native_adapter import packed,scoped
from ..y450.run import read
from .chart import fit,transmit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(27551,27553,27557);ARMS=('stock','consistent','source_chart','source_neutral')
def panel(seed,arm,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();sources=[];cases=[]
 for i,(n,ans) in enumerate(zip(names,answers)):
  phase='A' if i==0 else 'B';fit_prompts=(f'Record the measurement of source {n}.',f'Store the measurement of source {n}.');hold=(f'Report the measurement of source {n}.',f'What measurement was recorded for source {n}?');sources.append(dict(id=n,phase=phase,fit=fit_prompts,answer=ans))
  for j,p in enumerate(hold):cases.append(dict(id=n+'-test'+str(j),phase=phase,train=fit_prompts[0],test=p,answer=ans))
 result=dict(seed=seed,arm=arm,sources=sources,cases=cases,train=[],read={},transport=[],scope='qualified lexical identity only after stock CA3; no target/fact read; all source codes frozen before training')
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);C=type(core);poles=C.compute_clause_attractor_poles;generate=C.pure_neural_generate_response;mode='consistent' if arm=='consistent' else 'native'
 # Fit all same chart before every arm, including stock, to match embedding cache.
 asset_sha=(ASSETS['vocab.json'],ASSETS['merges.txt']);lex,chart=fit(core,m,tuple(w.states),asset_sha);result['chart_sha']=chart.map_sha
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
  p=poles(self,prompt,*a,**kw)
  if self is not core or arm not in ('source_chart','source_neutral'):return p
  if len(p)!=1:result['transport'].append(dict(prompt=prompt,status='refused_multipole'));return p
  q,meta=transmit(core,lex,chart,m,prompt,p[0],neutral=arm=='source_neutral');result['transport'].append(dict(prompt=prompt,stock_pole=packed(p[0]),mixed=packed(q),native_poles=list(core.last_selected_ca3_pole_indices),**meta));return [q]
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:kw=dict(kw,query_preparation_mode=mode)
  return generate(self,*a,**kw)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with ExitStack() as st:
   st.enter_context(scoped(C,'compute_clause_attractor_poles',pw));st.enter_context(scoped(C,'pure_neural_generate_response',gw))
   for s in sources:
    pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(s['answer'])) for p in s['fit']];t=int(core.chemistry.tick)
    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1 if s['phase']=='A' else 2,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode=mode);result['train'].append(dict(phase=s['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0])))
    result['read'][s['phase']]=read(core,cases);print(seed,arm,s['phase'],result['train'][-1],[(r['observed_output'],r['completed_correct']) for r in result['read'][s['phase']]['report']['rows']],flush=True)
  result['status']='complete'
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));raise
 finally:outpath.write_text(json.dumps(result,allow_nan=False));core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS
 for arm in ARMS:panel(a.seed,arm,a.assets,a.directory/f'{a.seed}-{arm}.json')
if __name__=='__main__':main()

"""Matched fresh native query-preparation ablation on numeric-source cases.
Four arms: stock, numeric-only, supported consistent ordered residual, both.
No labels in sensory transport, no altered native decoding, no forced EOS.
"""
import argparse,json,random
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ..y427.native_adapter import packed,scoped
from ..y450.run import read
from .content import ids
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(27533,27537,27539);ARMS=('stock','numeric','consistent','numeric_consistent')

def panel(seed,arm,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 rng=np.random.default_rng(seed+123);names=rng.permutation([f'held-{i}' for i in range(12)])[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();cases=[dict(id=n,phase='A' if i==0 else 'B',train=f'Record the measurement of source {n}.',test=f'Report the measurement of source {n}.',answer=ans) for i,(n,ans) in enumerate(zip(names,answers))]
 result=dict(seed=seed,arm=arm,cases=cases,train=[],read={},cleanup=[],preparation=[],content=[],scope='native nonempty EOS causal diagnostic; sensory-only supported query mode, numeric rule narrow opt-in; inline training SDR filter unchanged')
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);C=type(core);ro=core.dendritic_plateau_readout;R=type(ro);content=C.clause_content_ids;clean=R.clean_up_stimulus_in_ca3_attractor;prep=C._prepare_language_query;generate=C.pure_neural_generate_response
 numeric='numeric' in arm;mode='consistent' if 'consistent' in arm else 'native'
 @wraps(content)
 def cw(self,tokens):
  if self is not core:return content(self,tokens)
  base=content(self,tokens);out=ids(self,tokens,lambda x:content(self,x)) if numeric else base
  result['content'].append(dict(tokens=list(tokens),stock=list(base),selected=list(out)));return out
 @wraps(clean)
 def rw(self,q,*a,**kw):
  v,info=clean(self,q,*a,**kw)
  if self is ro:result['cleanup'].append(dict(raw=packed(q),selected=packed(v),idx=int(ro.last_top_pole_idx),scores=[float(z[0]) for z in info]))
  return v,info
 @wraps(prep)
 def pw(self,prompt,q,*a,**kw):
  v,poles,first=prep(self,prompt,q,*a,**kw)
  if self is core:result['preparation'].append(dict(prompt=prompt,mode=kw.get('query_preparation_mode','native'),raw=packed(q),query=packed(v),poles=[packed(t) for t in poles]))
  return v,poles,first
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is core:kw=dict(kw,query_preparation_mode=mode)
  return generate(self,*a,**kw)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with ExitStack() as st:
   st.enter_context(scoped(C,'clause_content_ids',cw));st.enter_context(scoped(R,'clean_up_stimulus_in_ca3_attractor',rw));st.enter_context(scoped(C,'_prepare_language_query',pw));st.enter_context(scoped(C,'pure_neural_generate_response',gw))
   for i,c in enumerate(cases):
    assert len(core.encode_text(c['answer']))==1 and not set(core.encode_text(c['answer']))&set(core.encode_text(c['test']))
    start=int(core.chemistry.tick);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2
    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'),query_preparation_mode=mode)
    result['train'].append(dict(phase=c['phase'],ticks=int(core.chemistry.tick)-start,poles=int(ro.w_ca3_attractors.shape[0]),pole_sha=packed(ro.w_ca3_attractors)['sha']))
    result['read'][c['phase']]=read(core,cases);print(seed,arm,c['phase'],result['train'][-1]['poles'],[(x['observed_output'],x['completed_correct']) for x in result['read'][c['phase']]['report']['rows']],flush=True)
  result['status']='complete'
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));raise
 finally:outpath.write_text(json.dumps(result,allow_nan=False));core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS
 for arm in ARMS:panel(a.seed,arm,a.assets,a.directory/f'{a.seed}-{arm}.json')
if __name__=='__main__':main()

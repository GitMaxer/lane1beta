"""Matched physical B→C failure localization; no production state rewinding.
All interventions use a later C owner with the exact same prior accepted SLL
projector, and narrow instantaneous physiological fields only (Y443).
"""
import argparse,json,random
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.native_adapter import scoped
from ..y434.calibration import state_hash,clocks,rng_pin
from ..y443.state import capture,apply,Phys
from ..y450.run import read,arr,set_projector
from ..y458.chart import fit,transmit
from ..y465.run import candidate
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(27591,27593,27597)
ARMS=('same','pyramidal','dendrite','chemistry','all')

def selected(p,arm):
 return arm=='all' or (arm=='pyramidal' and 'pyr' in p) or (arm=='dendrite' and 'dendrite' in p) or (arm=='chemistry' and p[0]=='chemistry')

def mixed(pre,post,arm):
 assert pre.paths==post.paths and arm in ARMS
 vals=tuple(a if selected(p,arm) else b for p,a,b in zip(pre.paths,pre.values,post.values,strict=True));return Phys(post.paths,vals,data_sha256((post.paths,vals)),pre.source_clock if arm!='same' else post.source_clock)

def panel(seed,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:4].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:4].tolist();sources=[];fits=[];held=[]
 for i,(name,answer) in enumerate(zip(names[:3],answers[:3])):
  phase='ABC'[i];src=dict(id=name,phase=phase,answer=answer,fit=(f'Record the measurement of source {name}.',f'Store the measurement of source {name}.'),held=(f'Report the measurement of source {name}.',f'What measurement was recorded for source {name}?'));sources.append(src)
  for j,p in enumerate(src['fit']):fits.append(dict(id=name+f'-fit{j}',phase=phase,train=p,test=p,answer=answer))
  for j,p in enumerate(src['held']):held.append(dict(id=name+f'-held{j}',phase=phase,train=src['fit'][j],test=p,answer=answer))
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);lex,chart=fit(core,m,tuple(w.states),(ASSETS['vocab.json'],ASSETS['merges.txt']));C=type(core);poles=C.compute_clause_attractor_poles;result=dict(seed=seed,scope='matched original Y465 seed, B/C physiology-only diagnostic; no held selection; no claim that C learned',sources=sources,chart_sha=chart.map_sha,training=[],arms={},status='running',transport_count=0)
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
  p=poles(self,prompt,*a,**kw)
  if self is not core or len(p)!=1:return p
  q,meta=transmit(core,lex,chart,m,prompt,p[0]);result['transport_count']+=1;return [q]
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 def learn(i):
  src=sources[i];t=int(core.chemistry.tick);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(src['answer'])) for p in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));result['training'].append(dict(phase=src['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),phys_sha=capture(core).digest));return loop.w_projector.detach().clone()
 def read_arm(name,obs=6):
  result['arms'][name]={'fit':read(core,fits[:obs],fit=True),'held':read(core,held[:obs])};save();print(seed,name,[(r['observed_output'],r['completed_correct']) for r in result['arms'][name]['held']['report']['rows']],flush=True)
 def restore(s,pin):
  core.load_runtime_state(s,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  with scoped(C,'compute_clause_attractor_poles',pw):
   A=learn(0);B=learn(1);set_projector(core,A);fit_read=read(core,fits[:4],fit=True);result['B_fit_prior']=fit_read
   oldids={c['id'] for c in fits[:2]};newids={c['id'] for c in fits[2:4]};assert all(r['completed_correct'] for r in fit_read['report']['rows'] if r['case_id'] in oldids)
   X=np.stack([arr(r['x']) for r in fit_read['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);newrows=[]
   for c in fits[2:4]:
    z=next(r for r in fit_read['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']);newrows.append(dict(id=c['id'],x=z['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
   D,info=candidate(A,B,X,newrows);result['B_solve']=info;assert D is not None;set_projector(core,D);Bfit=read(core,fits[:4],fit=True);result['B_fit_admission']=Bfit
   if not all(r['completed_correct'] for r in Bfit['report']['rows']):result['status']='B_refused';save();return
   pre=capture(core);bstate=core.export_runtime_state();bpin=state_hash(core);result['B_state']=bpin;read_arm('B_prior',4)
   CW=learn(2);result['C_stock_update_cap']=float(sum(float(((CW[:,i:i+1024].double()-D[:,i:i+1024].double())**2).sum()) for i in range(0,D.shape[1],1024))**.5);read_arm('C_stock')
   set_projector(core,D);post=capture(core);cstate=core.export_runtime_state();cpin=state_hash(core);result['C_state']=cpin;result['prior_projector_sha']=data_sha256(D);read_arm('C_prior')
   for arm in ARMS:
    restore(cstate,cpin);r=apply(core,mixed(pre,post,arm));assert data_sha256(loop.w_projector)==result['prior_projector_sha'];result['arms'][arm]={'swap':r};readout={'fit':read(core,fits,fit=True),'held':read(core,held)};result['arms'][arm].update(readout);save();print(seed,arm,[(z['observed_output'],z['completed_correct']) for z in readout['held']['report']['rows']],flush=True)
   restore(cstate,cpin);restore(bstate,bpin);read_arm('B_full_restore',4);restore(cstate,cpin);result['final_C_rollback_exact']=state_hash(core)==cpin;result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS;panel(a.seed,a.assets,a.directory/f'{a.seed}.json')
if __name__=='__main__':main()

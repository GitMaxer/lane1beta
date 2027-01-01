"""Fresh native post-B projector-protection panel. No inference-time teacher.
Only A-old training prompt rows from actual B-rest/A-projector fit; held wording
never informs projector selection. All candidates restored to same B rest.
"""
import argparse,json,random
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from .protect import basis,project,errors
SEEDS=(27527,27529,27531)
def read(core,cases,*,fit=False,recovery=0):
 loop=core.spiking_language_loop;L=type(loop);predict=L.predict;rows=[];pin=state_hash(core);rp=rng_pin();clock=clocks(core)
 @wraps(predict)
 def pw(self,out,ids,*a,**kw):
    score=predict(self,out,ids,*a,**kw)
    if self is loop:
      if list(ids)!=list(range(50257)):raise RuntimeError('not full registered vocabulary')
      x=self.decoder_input(self.last_features.detach().clone()).detach().clone();raw=(x.to(self.w_projector)@self.w_projector).to(score)
      if not torch.equal(raw,score):raise ValueError('physical decoder coordinate mismatch')
      rows.append(dict(x=packed(x),event=bool(self.last_spike_nonzero),winner=int(raw.argmax()),eos=float(raw[core.eos_token_id]),winner_score=float(raw.max()),scores_sha=data_sha256(raw),mesh_events=int(self.last_mesh_winner_count)))
    return score
 with scoped(L,'predict',pw):
  report=run_native_generation_probe(core,[GenerationCase(c['id'],c['phase'],c['train'] if fit else c['test'],(c['answer'],)) for c in cases],max_tokens=3,max_physical_ticks=500,max_seconds=180.,release_adaptation=False,mesh_recovery_extra_windows=recovery)
 assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and report['registered_vocab_count']==50257
 ds=[(r,d) for r in report['rows'] for d in r['raw_decisions']];assert len(ds)==len(rows)
 for row,(r,d) in zip(rows,ds):
  assert (not d['eventful']) or row['winner']==d['argmax'];row.update(id=r['case_id'],position=d['position'],native_eventful=d['eventful'],selected=d['selected'])
 return dict(report=report,rows=rows,rollback_exact=True,fit=fit,owner_sha=pin)

def arr(x):return np.frombuffer(bytes.fromhex(x['data']),dtype=x['dtype']).copy().reshape(x['shape'])

def set_projector(core,w):
 loop=core.spiking_language_loop;require_quiescent_prediction_credit(loop,'disposable Y450 projector control');p=loop.w_projector
 old=p.detach().clone();snap=core.export_runtime_state(reuse_tensors=True,versions={});path=[('spiking_language_loop','w_projector')];assert data_sha256(snap['spiking_language_loop']['w_projector'])==data_sha256(old)
 comp=data_sha256(_masked(snap,path));clock=clocks(core);rp=rng_pin()
 try:
  assert p.shape==w.shape and p.dtype==w.dtype and torch.isfinite(w).all();p.copy_(w);assert data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),path))==comp and clocks(core)==clock and rng_pin()==rp and torch.equal(p,w)
 except BaseException:p.copy_(old);raise
 return dict(complement=comp,projector_sha=data_sha256(w),clock=clock,rng=rp)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for name,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin
 rng=np.random.default_rng(seed+123);names=rng.permutation([f'held-{i}' for i in range(12)])[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();cases=[dict(id=n,phase='A' if i==0 else 'B',train=f'Record the measurement of source {n}.',test=f'Report the measurement of source {n}.',answer=ans) for i,(n,ans) in enumerate(zip(names,answers))]
 result=dict(seed=seed,cases=cases,training=[],arms={},status='running',scope='actual B-rest projector-only protected old fit logits; held old/new test prompts untouched')
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  for i,c in enumerate(cases):
   assert len(core.encode_text(c['answer']))==1 and not set(core.encode_text(c['answer']))&set(core.encode_text(c['test']))
   pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2
   t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));result['training'].append(dict(phase=c['phase'],ticks=int(core.chemistry.tick)-t,ca3_poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0])))
   if i==0:
    A=loop.w_projector.detach().clone();result['A_native']=read(core,cases);save()
   else:B=loop.w_projector.detach().clone();result['arms']['B_native']=read(core,cases);save()
  bpin=state_hash(core);r=set_projector(core,A);result['arms']['A_projector']=dict(set=r,**read(core,cases));fit=read(core,[cases[0]],fit=True);result['old_fit']=fit;save()
  # Anchors = actual eventful old-fit decision rows, no forced EOS or held prompt.
  X=np.stack([arr(r['x']) for r in fit['rows'] if r['event'] and r['native_eventful']])
  if not fit['report']['rows'][0]['completed_correct'] or not len(X):result['status']='old_fit_refused';set_projector(core,B);save();return
  U,s=basis(X);result['fit_rank']=U.shape[1];result['fit_singular_values']=s.tolist();P,stats=project(A,B,U);result['projection']=stats;result['fit_protection']=errors(X,A,P)
  # Source-free random rank matched projection, then scalar norm matched to P.
  rg=np.random.default_rng(seed+741);q,_=np.linalg.qr(rg.normal(size=U.shape));Q=torch.from_numpy(q.copy());S,ss=project(A,B,Q);scale=stats['represented_norm']/ss['projected_norm'] if ss['projected_norm'] else 0.;S,ss=project(A,B,Q,scale=scale)
  # Scalar control uses same update direction and matched norm, no held tuning.
  alpha=min(1.,stats['represented_norm']/stats['raw_norm']) if stats['raw_norm'] else 0.;L=(A.double()+alpha*(B.double()-A.double())).float()
  result['sham_projection']=ss;result['scalar_alpha']=alpha
  for name,w in [('protected',P),('random_rank',S),('scalar_norm',L)]:
   r=set_projector(core,w);result['arms'][name]=dict(set=r,fit_logits=errors(X,A,w),**read(core,cases));save();print(seed,name,[(t['observed_output'],t['completed_correct']) for t in result['arms'][name]['report']['rows']],flush=True)
  set_projector(core,B);assert state_hash(core)==bpin;result['status']='complete';save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:core.close()
if __name__=='__main__':main()

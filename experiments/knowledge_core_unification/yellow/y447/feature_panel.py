"""Fresh independent owners; reciprocal exact SLL learned-coordinate swap only.

No forced EOS, no decoder hook, no state reset during read, no memory writes.
Only disposable snapshots; actual full-vocab native generation.
"""
import argparse,json,random,gc
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,rng_pin,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
from .weights import capture,apply_subset,FIELDS
from functools import wraps
from contextlib import ExitStack
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed

def run(seed,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for name,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/name).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist()
 cases=[];authority={}
 for i,(name,answer) in enumerate(zip(names,answers,strict=True)):
  phase='A' if not i else 'B';key=(*HOME,'sense','agent',name,'patient');authority[name]=QualifiedPacket.issue(m,key)
  cases.append(dict(id=name,phase=phase,train=f'Record the measurement of source {name}.',test=f'Report the measurement of source {name}.',answer=answer))
 out=dict(seed=seed,cases=cases,source_pins={k:v.packet.source_pin for k,v in authority.items()},h_sha={k:v.packet.h_sha for k,v in authority.items()},scope='same-owner exact projector-only reciprocal causal swap; all nonselected state and two SLL encoders exact; local three-matrix snapshots retained',training=[],evaluations={},swaps={})
 def save():outpath.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 save();core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);snap=outpath.with_suffix('.a_snapshot.pt')
 def read(name):
  pin=state_hash(core);rp=rng_pin();clock=clocks(core);cleanup=[];features=[];active=None;loop=core.spiking_language_loop;L=type(loop);predict=L.predict
  C=type(core);R=type(core.dendritic_plateau_readout);ro=core.dendritic_plateau_readout;clauses=C.compute_clause_attractor_poles;clean=R.clean_up_stimulus_in_ca3_attractor
  @wraps(clauses)
  def cw(self,prompt,*a,**kw):
   nonlocal active
   if self is not core:return clauses(self,prompt,*a,**kw)
   active=prompt
   try:return clauses(self,prompt,*a,**kw)
   finally:active=None
  @wraps(clean)
  def rw(self,q,*a,**kw):
   v,info=clean(self,q,*a,**kw)
   if self is ro and active is not None:
    cleanup.append(dict(prompt=active,raw=packed(q),selected=packed(v),idx=int(ro.last_top_pole_idx),scores=[float(z[0]) for z in info],admitted=bool(info)))
   return v,info
  @wraps(predict)
  def pw(self,cortical_out,token_ids,*a,**kw):
   scores=predict(self,cortical_out,token_ids,*a,**kw)
   if self is not loop:return scores
   if list(token_ids)!=list(range(50257)):raise RuntimeError('feature receipt not full ordered vocabulary')
   actual=self.last_features.detach().clone();read=self.decoder_input(actual).detach().clone();recomputed=(read.to(self.w_projector)@self.w_projector).to(actual)
   if not torch.equal(recomputed,scores):raise RuntimeError('frozen decoder input does not reproduce actual prediction')
   row=dict(features=packed(actual),decoder_input=packed(read),projector_sha=data_sha256(self.w_projector),ordered_token_sha=data_sha256(list(token_ids)),raw_scores_sha=data_sha256(scores),raw_argmax=int(torch.argmax(scores)),raw_eos_score=float(scores[core.eos_token_id]),raw_winner_score=float(scores.max()),actual_mesh_events=int(self.last_mesh_winner_count),eventful=bool(self.last_spike_nonzero),exact_projector_scores=True)
   features.append(row);return scores
  with ExitStack() as st:
   st.enter_context(scoped(C,'compute_clause_attractor_poles',cw));st.enter_context(scoped(R,'clean_up_stimulus_in_ca3_attractor',rw));st.enter_context(scoped(L,'predict',pw))
   o=run_native_generation_probe(core,[GenerationCase(c['id'],c['phase'],c['test'],(c['answer'],)) for c in cases],max_tokens=3,max_physical_ticks=500,max_seconds=180.,release_adaptation=False)
  assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==clock and o['registered_vocab_count']==50257
  decisions=[(r,d) for r in o['rows'] for d in r['raw_decisions']]
  if len(decisions)!=len(features):raise RuntimeError('feature-to-native-decision count mismatch')
  for f,(r,d) in zip(features,decisions,strict=True):
   if d['eventful'] and f['raw_argmax']!=d['argmax']:raise RuntimeError('raw projector winner differs from actual verified decision')
   f.update(case_id=r['case_id'],family_id=r['family_id'],position=d['position'],native_selected=d['selected'],native_eventful=d['eventful'],native_observation=d['physical_observation'],native_raw_eos=d['raw_eos'],completed_correct=r['completed_correct'],immediate_eos=r['immediate_eos'],observed_output=r['observed_output'],native_learned_eos=r['learned_eos'])
  out['evaluations'][name]=dict(owner_sha=pin,rng_sha=rp,clock=clock,rollback_exact=True,report=o,cleanup=cleanup,actual_decoder_rows=features);save()
  print(seed,name,[dict(id=r['case_id'],correct=r['completed_correct'],eos=r['learned_eos'],output=r['observed_output']) for r in o['rows']],o['physical_ticks'],flush=True)
 def teach(i):
  c=cases[i];pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2
  t=int(core.chemistry.tick);p=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));n=int(core.chemistry.tick)-t
  out['training'].append(dict(phase=c['phase'],physical_ticks=n,ca3_poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),stats={k:v for k,v in p.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)}));save();print(seed,'TRAIN',c['phase'],n,flush=True)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
  for c in cases:assert len(core.encode_text(c['answer']))==1 and not set(core.encode_text(c['answer']))&set(core.encode_text(c['test']))
  teach(0);read('A_native');A=capture(core);a_pin=state_hash(core);torch.save(core.export_runtime_state(),snap);torch.save(dict(architecture=A.architecture,token_sha=A.token_sha,digest=A.digest,clock=A.source_clock,values=dict(zip(FIELDS,A.values))),outpath.with_suffix('.A_sll_local.pt'));gc.collect()
  teach(1);read('B_native');B=capture(core);b_pin=state_hash(core);torch.save(dict(architecture=B.architecture,token_sha=B.token_sha,digest=B.digest,clock=B.source_clock,values=dict(zip(FIELDS,B.values))),outpath.with_suffix('.B_sll_local.pt'))
  out['matrix_changes']={}
  for k,o,v in zip(FIELDS,A.values,B.values):
   d=v.float()-o.float();q=dict(shape=list(o.shape),delta_norm=float(d.norm()),base_norm=float(o.float().norm()),max_abs_delta=float(d.abs().max()),changed_coordinates=int((v!=o).sum()),coordinates=o.numel())
   if 50257 in d.shape:
    dim=list(d.shape).index(50257);rows=d.movedim(dim,0).reshape(50257,-1);q['changed_token_rows']=int((rows!=0).any(1).sum());q['eos_delta_norm']=float(rows[core.eos_token_id].norm());q['teacher_delta_norms']={c['answer']:float(rows[core.encode_text(c['answer'])[0]].norm()) for c in cases}
   out['matrix_changes'][k]=q
  save()
  out['swaps']['B_rest_A_projector']=apply_subset(core,A,('w_projector',));save();read('B_rest_A_projector');apply_subset(core,B,('w_projector',));assert state_hash(core)==b_pin
  a_state=torch.load(snap,weights_only=False,map_location='cpu');core.load_runtime_state(a_state,remove_missing_attributes=True);del a_state;gc.collect();assert state_hash(core)==a_pin
  out['swaps']['A_rest_B_projector']=apply_subset(core,B,('w_projector',));save();read('A_rest_B_projector');apply_subset(core,A,('w_projector',));assert state_hash(core)==a_pin
  out['status']='complete';save()
 except BaseException as e:out.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
 finally:
  core.close()
  if snap.exists():snap.unlink()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)

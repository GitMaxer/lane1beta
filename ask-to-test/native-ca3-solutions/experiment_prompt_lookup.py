"""Experimental, process-local opt-in factorial over native CA3 writes and transport."""
import sys,runpy,functools,json
from pathlib import Path
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout as Readout
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.trainer_handoff import data_sha256 as sha
arm=sys.argv.pop(1)
assert arm in ('guard','consistent','guard_consistent','stock','guard_prompt_consistent')
guard=arm in ('guard','guard_consistent','guard_prompt_consistent');mode='consistent' if arm in ('consistent','guard_consistent','guard_prompt_consistent') else 'native'
prompt_lookup=arm=='guard_prompt_consistent'
trace=Path(sys.argv.pop(1)); f=trace.open('x');driver=Path(sys.argv.pop(1))
active={'wave':None,'pairs':None,'mapping':None}
keys=[] # separate disposable owner sidecar, source IDs only; immutable during all free evaluation.
source_sd=[];source_usage=None
def sidecar():return sha((keys,source_sd,source_usage))
def emit(stage,**kw):
 print(json.dumps({'stage':stage,'arm':arm,'wave':active['wave'],**kw},allow_nan=False),file=f,flush=True)
def bank(ro):return {'n':int(ro.w_ca3_attractors.shape[0]),'dense_sha':sha(ro.w_ca3_attractors),'sdr_sha':sha(ro.w_ca3_sdr),'trace_sha':sha((ro.w_episode_trace,ro.w_episode_trace_len)),'key_sha':sha(keys),'source_sidecar_sha':sidecar()}
ot=Flat.train_wave_with_neuromodulator_reward
@functools.wraps(ot)
def train(self,pairs,wave_idx=1,*args,**kw):
 assert active['wave'] is None
 active.update(wave=int(wave_idx),pairs=[tuple(p.stimulus_ids) for p in pairs],mapping=None)
 kw['query_preparation_mode']=mode
 emit('train_start',bank=bank(self.dendritic_plateau_readout),clock=int(self.chemistry.tick))
 try:
  result=ot(self,pairs,wave_idx,*args,**kw)
  ro=self.dendritic_plateau_readout
  emit('train_end',bank=bank(ro),clock=int(self.chemistry.tick),trace_statuses=[ro.episode_trace_status(i)for i in range(len(ro.w_ca3_attractors))],source_keys=[list(x)for x in keys])
  return result
 finally:active.update(wave=None,pairs=None,mapping=None)
og=Flat.pure_neural_generate_response
@functools.wraps(og)
def generate(self,*args,**kw):
 assert active['wave'] is None
 before=sidecar(); kw['query_preparation_mode']=mode
 ans=og(self,*args,**kw)
 assert sidecar()==before
 return ans
ob=Readout.imprint_response_batch_vectorized
@functools.wraps(ob)
def batch(self,batch_items,*args,**kw):
 if active['wave'] is None:return ob(self,batch_items,*args,**kw)
 fr=sys._getframe(1); mapping=list(fr.f_locals.get('dend_batch_pair_indices',[]));assert len(mapping)==len(batch_items)
 active['mapping']=mapping
 return ob(self,batch_items,*args,**kw)
oi=ReadoutBanks._imprint_ca3_pole
@functools.wraps(oi)
def imprint(ro,q,stimulus_ids,response_content_ids,f_mod):
 global source_usage
 if active['wave'] is None:raise AssertionError('unexpected CA3 write outside declared training')
 fr=sys._getframe(1);ii=fr.f_locals.get('item_idx');assert type(ii) is int and active['mapping'] is not None
 pi=active['mapping'][ii]; key=active['pairs'][pi]
 n=int(ro.w_ca3_attractors.shape[0]); sims=(ro.w_ca3_attractors@q).detach().cpu().tolist()
 eligible=[i for i in range(n)if keys[i]==key] if guard else list(range(n))
 b=bank(ro)
 if not guard:
  pole=oi(ro,q,stimulus_ids,response_content_ids,f_mod)
 else:
  assert len(keys)==n and n<4096
  # Native input+response SDR and update law unchanged. Only eligibility for creation/merge differs:
  # a dense candidate can merge iff its original ordered full BPE source identity is identical.
  # No response identity, target rank or heldout labels participate in eligibility/selection.
  sa=ro._compute_cortical_sdr2048(stimulus_ids,normalize=False);sb=ro._compute_cortical_sdr2048(response_content_ids,normalize=False)
  bi=torch.clamp(sa+.95*sb,max=1.2)
  if prompt_lookup:
   assert len(source_sd)==n
   if source_usage is None:source_usage=ro.sdr_column_usage.detach().clone()
   source_usage.add_((sa>0).float()*.25)
  ro.sdr_column_usage.add_((bi>0).float()*.25)
  # Native torch.max tie order: lowest native row among equal eligible similarities.
  selected=max(eligible,key=lambda i:(sims[i],-i)) if eligible else None
  if selected is not None and sims[selected]>=.985:
   pole=selected
   if prompt_lookup:source_sd[pole]=torch.max(source_sd[pole],sa)
   ro.w_ca3_sdr[pole]=torch.max(ro.w_ca3_sdr[pole],bi)
   ro.w_ca3_salience[pole]=max(float(ro.w_ca3_salience[pole]),float(f_mod))
  else:
   pole=n
   ro.w_ca3_attractors=torch.cat([ro.w_ca3_attractors,q.unsqueeze(0)],dim=0)
   ro.w_ca3_sdr=torch.cat([ro.w_ca3_sdr,bi.unsqueeze(0)],dim=0)
   ro.w_ca3_salience=torch.cat([ro.w_ca3_salience,torch.tensor([float(f_mod)],dtype=torch.float32)],dim=0)
   keys.append(key)
   if prompt_lookup:source_sd.append(sa.detach().clone())
 assert pole>=0
 emit('imprint',pair_index=pi,source_ids=list(key),stimulus_content_ids=list(stimulus_ids),response_content_ids=list(response_content_ids),q_sha=sha(q),similarities=sims,eligible=eligible,pole=int(pole),created=len(ro.w_ca3_attractors)>n,before=b,after=bank(ro),exact_dense_duplicates=[i for i,row in enumerate(ro.w_ca3_attractors)if i!=pole and torch.equal(row,ro.w_ca3_attractors[pole])])
 return pole
orr=Readout.register_episode_trace
@functools.wraps(orr)
def register(self,pole_idx,token_ids):
 before=self.episode_trace_status(pole_idx)
 status=orr(self,pole_idx,token_ids)
 if active['wave'] is not None:
  emit('trace_register',pole=int(pole_idx),incoming=list(token_ids),before=before,after=status)
 return status
ocleanup=Readout.clean_up_stimulus_in_ca3_attractor
@functools.wraps(ocleanup)
def source_cleanup(self,q,*args,**kw):
 if not prompt_lookup or not source_sd:return ocleanup(self,q,*args,**kw)
 assert len(source_sd)==len(self.w_ca3_attractors) and source_usage is not None
 # Selection only: exactly same native scoring/cutoffs, but source-only row and IDF usage.
 # Original mixed bank and teacher credit remain untouched.
 original_sdr,original_usage=self.w_ca3_sdr,self.sdr_column_usage
 self.w_ca3_sdr=torch.stack(source_sd);self.sdr_column_usage=source_usage
 try:
  result=ocleanup(self,q,*args,**kw)
  emit('source_lookup',source_sidecar_sha=sidecar(),top_idx=int(self.last_top_pole_idx),candidates=[float(x[0]) for x in result[1]])
  return result
 finally:self.w_ca3_sdr=original_sdr;self.sdr_column_usage=original_usage
Flat.train_wave_with_neuromodulator_reward=train;Flat.pure_neural_generate_response=generate
Readout.clean_up_stimulus_in_ca3_attractor=source_cleanup
Readout.imprint_response_batch_vectorized=batch;ReadoutBanks._imprint_ca3_pole=staticmethod(imprint);Readout.register_episode_trace=register
try:runpy.run_path(str(driver),run_name='__main__')
finally:
 f.close()
 Readout.clean_up_stimulus_in_ca3_attractor=ocleanup
 Flat.train_wave_with_neuromodulator_reward=ot;Flat.pure_neural_generate_response=og
 Readout.imprint_response_batch_vectorized=ob;ReadoutBanks._imprint_ca3_pole=staticmethod(oi);Readout.register_episode_trace=orr

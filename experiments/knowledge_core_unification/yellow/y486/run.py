"""Y486 recurrent Mesh population restoration only (+ prespecified Y443 all), FIT gate."""
import argparse,json,gc,random,copy
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import torch,numpy as np
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed,scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y443.state import capture,paths,_get,_set,_serial_path,_masked
from experiments.knowledge_core_unification.yellow.y450.run import read,set_projector
from experiments.knowledge_core_unification.yellow.y470.audit import raw_margins
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y482.run import swap as phys_swap, measured as base_measured,PROMPT
MESH=('moe_cortex','synaptic_mesh','population_state')
MODES=('stock','mesh','mesh_plus_all','current_mesh_placebo','full_rewind_upper')
EXTRA=(('moe_cortex','_last_col_spikes'),('moe_cortex','_last_active_ids'),('moe_cortex','_last_gate_weights'))
def measured(core):
 out=base_measured(core)
 for p in EXTRA:
  v=_get(core,p);val={str(k):packed(x) for k,x in v.items()} if isinstance(v,dict) and all(isinstance(z,torch.Tensor) for z in v.values()) else packed(v) if isinstance(v,torch.Tensor) else copy.deepcopy(v)
  out['.'.join(p)]=dict(sha=data_sha256(v),value=val)
 for z in range(len(core.moe_cortex.columns)):
  p=('moe_cortex','columns',z,'pyr','theta');v=_get(core,p);out['.'.join(map(str,p))]=dict(sha=data_sha256(v),value=packed(v))
 return out

def mesh_swap(core,source,placebo=False):
 original=_get(core,MESH).detach().cpu().clone();start=clocks(core);rng=rng_pin();before=state_hash(core);snap=core.export_runtime_state(reuse_tensors=True,versions={});sp,v=_serial_path(snap,MESH);assert data_sha256(v)==data_sha256(original);comp=data_sha256(_masked(snap,[sp]));src=original if placebo else source
 try:
  _set(core,MESH,src);after=state_hash(core);assert data_sha256(_get(core,MESH))==data_sha256(src) and clocks(core)==start and rng_pin()==rng and data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),[sp]))==comp
  if placebo:assert before==after
 except BaseException:_set(core,MESH,original);assert state_hash(core)==before;raise
 return dict(source=packed(src),source_sha=data_sha256(src),before_value=packed(original),before_value_sha=data_sha256(original),after_value_sha=data_sha256(_get(core,MESH)),before=before,after=after,clock=start,rng=rng,complement_sha=comp,exact=True)

@contextmanager
def intervention(core,mode,log):
 C=type(core);generate=C.pure_neural_generate_response
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  pre=capture(core);mesh=_get(core,MESH).detach().cpu().clone();start=clocks(core);d0=measured(core);pin=state_hash(core);rp=rng_pin();snap=core.export_runtime_state() if mode=='full_rewind_upper' else None
  for _ in range(3):
   t=clocks(core);h=core.compute_stimulus_vec64(core.encode_text(PROMPT));core._prepare_language_query(PROMPT,h,fast=False,hippocampal_learning_override=False);assert clocks(core)==(t[0]+8,t[1]+8)
  end=clocks(core);d1=measured(core);rs=[]
  if mode in ('mesh','mesh_plus_all','current_mesh_placebo'):rs.append(dict(kind='mesh',**mesh_swap(core,mesh,mode=='current_mesh_placebo')))
  if mode=='mesh_plus_all':rs.append(dict(kind='instantaneous',**phys_swap(core,pre,'all')))
  if mode=='full_rewind_upper':
   # Explicit diagnostic whole-state rewind, cannot qualify field or causal equal-time arm.
   core.load_runtime_state(snap,remove_missing_attributes=True);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start;rs.append(dict(kind='full_rewind_upper',exact=True,owner_sha=pin,rng=rp,clock=start))
  d2=measured(core);assert mode=='full_rewind_upper' or all(d1[k]==d2[k] for k in d1 if k!='.'.join(MESH))
  if mode in ('mesh','mesh_plus_all'):assert d2['.'.join(MESH)]==d0['.'.join(MESH)]
  log.append(dict(start=start,carrier_end=end,after=clocks(core),physical_ticks=24,pre_phys_sha=pre.digest,swaps=rs,diagnostic_before=d0,diagnostic_after_carrier=d1,diagnostic_after_swap=d2));return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT only preregistered stock, mesh state only, mesh+Y443, identical current mesh placebo, diagnostic full rewind (excluded from qualification), no held calls if none pass',modes=MODES,fit=fits,baselines=[],results=[],status='running')
 def save():a.out.write_text(json.dumps(x,allow_nan=False))
 def evaluate(case,mode):
  tl=[];lg=[]
  with route(core,lex,chart,m,'source_chart',tl):
   if mode!='lexical':
    with intervention(core,mode,lg):r=read(core,[case],fit=True)
   else:r=read(core,[case],fit=True)
  assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
  raw=raw_margins(r,core,case);return dict(case=case,read=r,transport=tl,physical=lg,margins=raw)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);x.update(D_rest_sha=dpin,D_rng_sha=drng,D_clock=dclock);del A,D,pair,cand;gc.collect()
  for case in fits:x['baselines'].append(evaluate(case,'lexical'))
  assert all(v['read']['report']['completed_correct']==1 for v in x['baselines']);save();selected=None
  for mode in MODES:
   rr=dict(mode=mode,fit_reads=[])
   for case in fits:rr['fit_reads'].append(evaluate(case,mode))
   old=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='A');new=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='B');rr.update(old_correct=old,new_correct=new,admitted=bool(mode in ('mesh','mesh_plus_all') and old==new==2))
   if selected is None and rr['admitted']:selected=mode
   x['results'].append(rr);save();print('FIT',mode,old,new,rr['admitted'],flush=True)
  x['selected']=selected;x['status']='complete';set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];save()
 finally:core.close()
if __name__=='__main__':main()

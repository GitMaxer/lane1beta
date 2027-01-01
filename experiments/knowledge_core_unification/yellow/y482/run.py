"""Y482 trained-owner FIT-only narrow physiological substitution, no autonomous claim."""
import argparse,json,gc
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
MODES=('stock','pyramidal','dendrite','chemistry','all','current_placebo')
# Full 24-slot Y476 carrier is eligible for downstream qualification, 8 only seam diagnosis.
ARMS=tuple((n,k) for n in (24,8) for k in MODES)
PROMPT='Report the recorded observation.'
TEMP=(('moe_cortex','synaptic_mesh','population_state'),('spiking_language_loop','last_features'),('spiking_language_loop','last_mesh_population_ticks'),('spiking_language_loop','last_mesh_population_bins'),('spiking_language_loop','last_mesh_vector_bins'),('spiking_language_loop','last_mesh_vector_tick_ids'),('spiking_language_loop','last_zonal_spike_count'),('spiking_language_loop','last_mesh_winner_count'),('spiking_language_loop','last_spike_nonzero'))
def measured(core):
 out={}
 for p in TEMP:
  v=_get(core,p);out['.'.join(p)]=dict(sha=data_sha256(v),value=packed(v) if isinstance(v,torch.Tensor) else v)
 return out

def selected(p,mode):
 return mode in ('all','current_placebo') or (mode=='chemistry' and p[0]=='chemistry') or (mode=='pyramidal' and 'pyr' in p) or (mode=='dendrite' and 'dendrite' in p)

def swap(core,pre,mode):
 current=capture(core);chosen=[i for i,p in enumerate(pre.paths) if selected(p,mode)]
 if not chosen:return dict(mode=mode,clock=clocks(core),rng=rng_pin(),before=state_hash(core),after=state_hash(core),exact=True,selected=[])
 if pre.paths!=current.paths:raise ValueError('physiology path mismatch')
 src=current if mode=='current_placebo' else pre; start=clocks(core);rng=rng_pin();before=state_hash(core);snap=core.export_runtime_state(reuse_tensors=True,versions={});omissions=[]
 for i in chosen:
  p=pre.paths[i];sp,v=_serial_path(snap,p);assert data_sha256(v)==data_sha256(_get(core,p));omissions.append(sp)
 comp=data_sha256(_masked(snap,omissions));rows=[]
 try:
  for i in chosen:
   p=pre.paths[i];v=src.values[i];c=current.values[i];_set(core,p,v);rows.append(dict(path=list(p),source_sha=data_sha256(v),before_sha=data_sha256(c),after_sha=data_sha256(_get(core,p)),source=packed(v) if isinstance(v,torch.Tensor) else v,before=packed(c) if isinstance(c,torch.Tensor) else c))
  assert all(r['source_sha']==r['after_sha'] for r in rows)
  assert clocks(core)==start and rng_pin()==rng and data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),omissions))==comp
  if mode=='current_placebo':assert before==state_hash(core)
 except BaseException:
  for i in chosen:_set(core,pre.paths[i],current.values[i])
  assert state_hash(core)==before;raise
 return dict(mode=mode,clock=start,rng=rng,before=before,after=state_hash(core),exact=True,selected=rows,complement_sha=comp,source_clock=src.source_clock)

@contextmanager
def intervention(core,n,mode,log):
 C=type(core);generate=C.pure_neural_generate_response
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  pre=capture(core);start=clocks(core);d0=measured(core)
  for _ in range(n//8):
   t=clocks(core);h=core.compute_stimulus_vec64(core.encode_text(PROMPT));core._prepare_language_query(PROMPT,h,fast=False,hippocampal_learning_override=False);assert clocks(core)==(t[0]+8,t[1]+8)
  d1=measured(core);r=swap(core,pre,mode);d2=measured(core);assert d1==d2
  log.append(dict(start=start,end=clocks(core),physical_ticks=n,pre_phys_sha=pre.digest,swap=r,diagnostic_before=d0,diagnostic_after_carrier=d1,diagnostic_after_swap=d2));return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT only, original lexical baseline, 24 and 8 stock neutral ticks, narrow instant physiology restoration/subsets. First fixed qualifying 24-tick arm is eligible for held physical seam; 8 is diagnostic only.',arms=ARMS,fit=fits,baselines=[],results=[],status='running')
 def save():a.out.write_text(json.dumps(x,allow_nan=False))
 def evaluate(case,n,mode,fit):
  tl=[];lg=[]
  with route(core,lex,chart,m,'source_chart',tl):
   if n:
    with intervention(core,n,mode,lg):r=read(core,[case],fit=fit)
   else:r=read(core,[case],fit=fit)
  assert state_hash(core)==dpin and rng_pin()==drng and clocks(core)==dclock
  raw=raw_margins(r,core,case);return dict(case=case,read=r,transport=tl,physical=lg,margins=raw)
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));core.configure_online_learning(enabled=False);snap=torch.load(capfile.with_suffix('.B_rest_local.pt'),weights_only=False,map_location='cpu');core.load_runtime_state(snap,remove_missing_attributes=True);del snap;gc.collect()
  pair=torch.load(capfile.with_suffix('.ABP_local.pt'),weights_only=False,map_location='cpu');A,B=pair['A'],pair['B'];cand=torch.load(a.math_dir/f'candidate_{seed}_local.pt',weights_only=False,map_location='cpu');D=A.clone();D[:,cand['columns']]=cand['candidate_columns'];assert state_hash(core)==cap['B_rest_sha'] and data_sha256(D)==ev['seal']['direct_sha'];set_projector(core,D);dpin=state_hash(core);drng=rng_pin();dclock=clocks(core);x.update(D_rest_sha=dpin,D_rng_sha=drng,D_clock=dclock);del A,D,pair,cand;gc.collect()
  for case in fits:x['baselines'].append(evaluate(case,0,'stock',True))
  assert all(v['read']['report']['completed_correct']==1 for v in x['baselines']);save()
  selected_arm=None
  for n,mode in ARMS:
   rr=dict(ticks=n,mode=mode,fit_reads=[])
   for case in fits:rr['fit_reads'].append(evaluate(case,n,mode,True))
   old=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='A');new=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='B');rr.update(old_correct=old,new_correct=new,admitted=bool(n==24 and mode not in ('stock','current_placebo') and old==new==2))
   if selected_arm is None and rr['admitted']:selected_arm=(n,mode)
   x['results'].append(rr);save();print('FIT',n,mode,old,new,rr['admitted'],flush=True)
  x['selected']=selected_arm;x['status']='complete';set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];save()
 finally:core.close()
if __name__=='__main__':main()

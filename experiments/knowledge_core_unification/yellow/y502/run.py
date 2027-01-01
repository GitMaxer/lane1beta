"""Y502 current hippocampal Laplace/concept state narrow restoration, FIT gate."""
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
from experiments.knowledge_core_unification.yellow.y482.run import swap as phys_swap,PROMPT
from experiments.knowledge_core_unification.yellow.y486.run import mesh_swap,MESH
from experiments.knowledge_core_unification.yellow.y492.run import exact_swap as previous_swap,THETA,FEEDBACK
from experiments.knowledge_core_unification.yellow.y496.run import exact_swap as bio_swap,measured as prev_measured,BIO,RATIO,coupled
MESH=('moe_cortex','synaptic_mesh','population_state')
MODES=('stock','laplace','concept','hippo','all_narrow_hippo','current_placebo')
LAPLACE=(('life','hippo','laplace','state'),)
CONCEPT=(('life','hippo','episodic','narrative_concept_trace'),('life','hippo','episodic','last_concept_vec'))
HIPPO=LAPLACE+CONCEPT
MORE=(CONCEPT[0],('life','hippo','laplace','taus'),('life','hippo','laplace','dt'),('life','hippo','laplace','feature_dim'),('life','hippo','laplace','num_scales'),('life','hippo','laplace','tau_min'),('life','hippo','laplace','tau_max'))
def pack(v):
 return packed(v) if isinstance(v,torch.Tensor) else {str(k):pack(x) for k,x in v.items()} if isinstance(v,dict) else copy.deepcopy(v)
def measured(core):
 out=prev_measured(core)
 for p in MORE:
  try:v=_get(core,p);h=data_sha256(v)
  except (AttributeError,TypeError,ValueError):continue
  # Only simple data leaves are archived, not arbitrary graph objects.
  if isinstance(v,(torch.Tensor,float,int,bool,str,list,tuple)) or v is None or isinstance(v,dict) and not v:out['.'.join(map(str,p))]=dict(sha=h,value=pack(v))
 return out

def clone(v):
 if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
 if isinstance(v,dict):return {k:clone(x) for k,x in v.items()}
 if type(v) is float:return v
 raise TypeError('exact tensor or float only')
def put(core,p,v):
 old=_get(core,p);parent=_get(core,p[:-1])
 # O(1) current state is replaced, not in-place historical event aliases.
 if type(old) is torch.Tensor:
  if type(v) is not torch.Tensor or old.shape!=v.shape or old.dtype!=v.dtype or not torch.isfinite(v).all():raise ValueError('state mismatch')
  setattr(parent,p[-1],v.to(old.device).clone())
 elif type(old) is float and type(v) is float and np.isfinite(v):setattr(parent,p[-1],v)
 else:raise ValueError('unqualified state')
def target_paths(mode):
 if mode=='laplace':return LAPLACE
 if mode=='concept':return CONCEPT
 if mode in ('hippo','all_narrow_hippo','current_placebo'):return HIPPO
 return ()
def laplace_pin(core):
 b=core.life.hippo.laplace
 x=b.state
 if type(x) is not torch.Tensor or x.shape!=(b.num_scales,1,b.feature_dim) or not torch.isfinite(x).all() or not torch.isfinite(b.alphas).all() or not (b.alphas>0).all():raise ValueError('invalid current Laplace state')
 return data_sha256((b.alphas,b.taus,b.dt,b.feature_dim,b.num_scales,b.tau_min,b.tau_max)),data_sha256(x)
def concept_pin(core):
 e=core.life.hippo.episodic;t=e.narrative_concept_trace;v=e.last_concept_vec;g=e.w_semantic_graph
 expected=torch.maximum(t,.75*(g@t).clamp(0,1)).clamp(0,1)
 if not torch.equal(expected,v):raise ValueError('uncoupled current concept trace')
 return data_sha256(g),data_sha256((t,v))
def exact_swap(core,source,mode):
 ps=target_paths(mode);start=clocks(core);rng=rng_pin();before=state_hash(core);snap=core.export_runtime_state(reuse_tensors=True,versions={});omissions=[];original_refs={p:_get(core,p) for p in ps};current={p:clone(_get(core,p)) for p in ps}
 for p in ps:
  sp,v=_serial_path(snap,p);assert data_sha256(v)==data_sha256(current[p]);omissions.append(sp)
 comp=data_sha256(_masked(snap,omissions));rows=[]
 try:
  for p in ps:
   v=current[p] if mode=='current_placebo' else source[p];put(core,p,v);rows.append(dict(path=list(p),source=pack(v),source_sha=data_sha256(v),before_value=pack(current[p]),before_value_sha=data_sha256(current[p]),after_value_sha=data_sha256(_get(core,p))))
  assert all(r['source_sha']==r['after_value_sha'] for r in rows) and clocks(core)==start and rng_pin()==rng and data_sha256(_masked(core.export_runtime_state(reuse_tensors=True,versions={}),omissions))==comp
  if mode=='current_placebo':assert before==state_hash(core)
 except BaseException:
  for p in ps:setattr(_get(core,p[:-1]),p[-1],original_refs[p])
  assert state_hash(core)==before;raise
 return dict(mode=mode,clock=start,rng=rng,before=before,after=state_hash(core),exact=True,selected=rows,complement_sha=comp)
@contextmanager
def intervention(core,mode,log):
 C=type(core);generate=C.pure_neural_generate_response
 @wraps(generate)
 def gw(self,*a,**kw):
  if self is not core:return generate(self,*a,**kw)
  pre=capture(core);mesh=_get(core,MESH).detach().cpu().clone();source={p:clone(_get(core,p)) for p in HIPPO+BIO+THETA+FEEDBACK};start=clocks(core);d0=measured(core);ratio0=coupled(core);lap0=laplace_pin(core);con0=concept_pin(core)
  for _ in range(3):
   t=clocks(core);h=core.compute_stimulus_vec64(core.encode_text(PROMPT));core._prepare_language_query(PROMPT,h,fast=False,hippocampal_learning_override=False);assert clocks(core)==(t[0]+8,t[1]+8)
  end=clocks(core);d1=measured(core);ratio1=coupled(core);lap1=laplace_pin(core);con1=concept_pin(core);assert lap0[0]==lap1[0] and con0[0]==con1[0];rs=[]
  if mode!='stock':rs.append(dict(kind='hippo',**exact_swap(core,source,mode)))
  if mode=='all_narrow_hippo':rs.extend((dict(kind='bio',**bio_swap(core,source,'bio')),dict(kind='theta_feedback',**previous_swap(core,source,'all_narrow')),dict(kind='mesh',**mesh_swap(core,mesh)),dict(kind='instantaneous',**phys_swap(core,pre,'all'))))
  d2=measured(core);changed={'.'.join(map(str,p)) for p in target_paths(mode) if mode!='current_placebo'}
  if mode=='all_narrow_hippo':changed.update({'.'.join(MESH),*('.'.join(map(str,p)) for p in BIO+THETA+FEEDBACK)})
  assert all(d1[k]==d2[k] for k in d1 if k not in changed)
  assert all(d2[k]==d0[k] for k in changed)
  ratio2=coupled(core);assert ratio2==(ratio0 if mode=='all_narrow_hippo' else ratio1);lap2=laplace_pin(core);con2=concept_pin(core);assert lap2==(lap0 if mode in ('laplace','hippo','all_narrow_hippo') else lap1) and con2==(con0 if mode in ('concept','hippo','all_narrow_hippo') else con1)
  log.append(dict(start=start,carrier_end=end,after=clocks(core),physical_ticks=24,pre_phys_sha=pre.digest,coupled_before=ratio0,coupled_after_carrier=ratio1,coupled_after_swap=ratio2,laplace=[lap0,lap1,lap2],concept=[con0,con1,con2],swaps=rs,diagnostic_before=d0,diagnostic_after_carrier=d1,diagnostic_after_swap=d2));return generate(self,*a,**kw)
 with scoped(C,'pure_neural_generate_response',gw):yield

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--math-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=27561
 capfile=a.native_dir/f'capture_{seed}_chart.json';cap=json.loads(capfile.read_text());ev=json.loads((a.native_dir/f'eval_{seed}_chart.json').read_text());w,m,sources,fits,held=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m)
 x=dict(seed=seed,scope='FIT only stock, current Laplace, coupled current concept trace/vector, combined hippo, combined prior narrow+hippo, current placebo; no held if none pass',modes=MODES,fit=fits,baselines=[],results=[],status='running')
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
   old=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='A');new=sum(v['read']['report']['completed_correct'] for v in rr['fit_reads'] if v['case']['phase']=='B');rr.update(old_correct=old,new_correct=new,admitted=bool(mode in ('laplace','concept','hippo','all_narrow_hippo') and old==new==2))
   if selected is None and rr['admitted']:selected=mode
   x['results'].append(rr);save();print('FIT',mode,old,new,rr['admitted'],flush=True)
  x['selected']=selected;x['status']='complete';set_projector(core,B);assert state_hash(core)==cap['B_rest_sha'];save()
 finally:core.close()
if __name__=='__main__':main()

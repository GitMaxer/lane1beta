"""Native CPU record / replay of realized basal Bernoulli and standardized OU draws.
Disposable site-specific instrumentation. CPU/CPU exactness is a harness gate,
not a claim of cross-device identity. No score override or learned output forcing.
"""
import argparse,collections,contextlib,inspect,json,random,textwrap
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.native_full_vocab_retention import panel,capture,free,training_arrays,sphere_competitor_fit,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,default=71);p.add_argument('--device',choices=('cpu','both'),default='cpu');a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
if a.device=='both':assert torch.cuda.is_available();torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def sha(t):return data_sha256(t.detach().cpu().contiguous()) if isinstance(t,torch.Tensor) else data_sha256(t)
core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
loop=core.spiking_language_loop;ids=list(range(50257));loop.ensure_tokens(ids);check_vocab(core,ids)
core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
cases,_=panel(core,size='tiny');train=[r for r in cases if r.family=='A' and r.split=='train'];held=[r for r in cases if r.key in ('A-heldout-0-green','B-heldout-0-orange','B-heldout-0-purple')]
cols=core.moe_cortex.columns;initial_stochastic=[bool(col.pyr.cfg.stochastic) for col in cols]
# Actual stochastic mode is kept explicit for the harness; match published anchor only if hashes agree.
for col in cols:col.pyr.cfg.stochastic=True
anchor=digest(core);oldW=loop.w_projector.detach().clone()
emit({'stage':'start','source_commit':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','runtime_source_sha':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'shape':[4,256],'initial_stochastic':initial_stochastic,'test_stochastic':True,'anchor':anchor,'W_sha':sha(oldW),'public_report_W_sha':'0180e798caf0b725567de1bfbe4be3ef48326e8c115f40414a6b5142b709d011'})
with ExternalEvaluationBackupCache() as cache:cap=[capture(core,r,ids,cache,recovery=1,release=True) for r in train]
assert digest(core)==anchor
x,y=training_arrays(cap);W,support,detail=sphere_competitor_fit(oldW,x,y,ids,ridge=.1,max_iter=40)
loop.w_projector.copy_(W);del W,oldW
learned=digest(core);wsha=sha(loop.w_projector)
emit({'stage':'fitted','source_train_events':sum(len(z[1]) for z in cap),'fit_W_sha':wsha,'matches_independent_kaggle_W':wsha=='0180e798caf0b725567de1bfbe4be3ef48326e8c115f40414a6b5142b709d011','fit_active':len(support),'learned_state':learned,'fit':detail})
# Exact callsite instrumentation, preserving native generator consumption even on replay.
C=type(cols[0]);N=type(cols[0].pyr);cstep=C.step;nstep=N.step;ng=nstep.__globals__;old_randn=ng['randn_like'];g=cstep.__globals__
source=textwrap.dedent(inspect.getsource(cstep));old='bg_events = torch.bernoulli(\n        bg_rate_per_tick, generator=generator_for(self.pyr, bg_rate_per_tick.device))';pv='topk_indices = pyr_s.topk(k, dim=1).indices';assert source.count(old)==source.count(pv)==1
stable_source=source.replace(pv,'topk_indices = torch.argsort(pyr_s, dim=1, descending=True, stable=True)[:, :k]')
name='_dot_tape_step';sname='_dot_tape_stable_only';bname='_dot_tape_bernoulli';assert all(k not in g for k in (name,sname,bname))
exec(compile(stable_source.replace('def step(',f'def {sname}(',1),'<stable-PV only control>','exec'),g);stable=g.pop(sname)
exec(compile(stable_source.replace(old,f'bg_events = {bname}(self, bg_rate_per_tick)').replace('def step(',f'def {name}(',1),'<same site realized draw instrumentation>','exec'),g);instrumented=g.pop(name)
owner={id(col.pyr):f'cortex/column/{i}/{col.name}/pyr' for i,col in enumerate(cols)}
current={};tapes={};nsig=inspect.signature(nstep)
class Tape:
 def __init__(self,mode,records=None):self.mode=mode;self.source=records or [];self.draws=[];self.phys=[];self.count=collections.Counter();self.index=0
 def draw(self,who,site,value,arg=None):
  path=owner[id(who)];tick=current[id(who)];prefix=(path,int(tick),site);ordinal=self.count[prefix];self.count[prefix]+=1;key=(*prefix,ordinal)
  native=value.detach().cpu().contiguous().clone();arg=arg.detach().cpu().contiguous().clone() if arg is not None else None
  if self.mode=='record':used=native
  else:
   assert self.index<len(self.source),('unexpected draw',key)
   row=self.source[self.index];assert row['key']==key and row['value'].shape==native.shape and row['value'].dtype==native.dtype,('tape mismatch',key,row['key']);used=row['value'];self.index+=1
  self.draws.append({'key':key,'value':used,'native':native,'arg':arg});return used.to(value.device)
 def end(self):
  if self.mode=='replay':assert self.index==len(self.source),('unused draw',self.index,len(self.source))
 def receipts(self):return [{'key':list(r['key']),'shape':list(r['value'].shape),'value_sha':sha(r['value']),'native_draw_sha':sha(r['native']),'arg_sha':sha(r['arg']) if r['arg'] is not None else None,'same_native_draw':torch.equal(r['value'],r['native'])} for r in self.draws]
@contextlib.contextmanager
def instrument(tape=None):
 def bg(col,prob):
  z=torch.bernoulli(prob,generator=g['generator_for'](col.pyr,prob.device));return tape.draw(col.pyr,'basal_bernoulli',z,prob)
 def ou(ref,who):
  z=old_randn(ref,who)
  if id(who) not in owner:raise RuntimeError('unmapped OU owner')
  return tape.draw(who,'ou_standard_normal',z)
 def nwrap(self,*args,**kwargs):
  bound=nsig.bind(self,*args,**kwargs);bound.apply_defaults();v=bound.arguments;inputs={k:(sha(val) if isinstance(val,torch.Tensor) else val) for k,val in v.items() if k not in ('self','integration_factors') and (isinstance(val,(int,float,bool,torch.Tensor)) or val is None)}
  out=nstep(self,*args,**kwargs);data={k:getattr(out,k).detach().cpu().contiguous().clone() for k in ('s','v_s_pre_reset','v_d','v_a','theta_eff')}; margin=data['v_s_pre_reset']-data['theta_eff'];tape.phys.append({'owner':owner[id(self)],'tick':current[id(self)],'inputs':inputs,'outputs':{k:sha(val) for k,val in data.items()},'spike_count':int(data['s'].sum()),'nearest_threshold_abs':float(margin.abs().min()),'near_threshold_count':int((margin.abs()<1e-4).sum())});return out
 def cwrap(self,*args,**kwargs):
  who=id(self.pyr);tick=int(self._mod_ctx.get('clock_tick',core.chemistry.tick));assert who not in current;current[who]=tick
  try:return instrumented(self,*args,**kwargs)
  finally:current.pop(who)
 try:
  if tape is None:C.step=stable
  else:g[bname]=bg;ng['randn_like']=ou;N.step=nwrap;C.step=cwrap
  yield
 finally:C.step=cstep;N.step=nstep;ng['randn_like']=old_randn;g.pop(bname,None);assert not current

def run(case,tape=None):
 before=digest(core)
 with instrument(tape),ExternalEvaluationBackupCache() as cache:
  result=free(core,case,ids,cache,recovery=1,release=True,max_tokens=3)
 assert digest(core)==before
 if tape:tape.end()
 metrics={k:result[k] for k in ('case_id','decision_ids','finish_reason','exact_eos','full_rank','observed_receipt_sha256','physical_ticks')}
 return metrics
for case in held:
 base=run(case);rec=Tape('record');one=run(case,rec);rep=Tape('replay',rec.draws);two=run(case,rep)
 assert base==one==two,('native score/receipt changed',case.key);assert rec.phys==rep.phys
 assert len(rec.draws)>0 and all(r['same_native_draw'] for r in rep.receipts());assert {r['key'][2] for r in rec.draws}=={'basal_bernoulli','ou_standard_normal'}
 tapes[case.key]=(rec,one)
 emit({'stage':'cpu_cpu_gate','case':case.key,'native_uninstrumented_exact':base==one,'replay_exact':one==two,'draws':rec.receipts(),'phys':rec.phys,'result':one,'same_native_draws':sum(r['same_native_draw'] for r in rep.receipts()),'exact_state_restore':digest(core)==learned})
if a.device=='both':
 core.to('cuda');torch.cuda.synchronize();assert sha(loop.w_projector)==wsha;gpuanchor=digest(core)
 for case in held:
  rec,one=tapes[case.key];rep=Tape('replay',rec.draws);two=run(case,rep)
  emit({'stage':'cpu_cuda_matched_draws','case':case.key,'exact_state_restore':digest(core)==gpuanchor,'cpu':one,'cuda':two,'draws':rep.receipts(),'cpu_phys':rec.phys,'cuda_phys':rep.phys})
core.close();emit({'stage':'summary','status':'completed','scope':'CPU/CPU gate on independently reconstructed trained public lexical A anchor; cross-device only if explicitly run.'})

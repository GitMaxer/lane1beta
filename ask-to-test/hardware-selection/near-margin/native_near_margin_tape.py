"""Natural near-margin candidate CPU exact replay with stock/stable-PV control and numeric receipts.
Disposable site-specific instrumentation. CPU/CPU exactness is a harness gate,
not a claim of cross-device identity. No score override or learned output forcing.
"""
import argparse,collections,contextlib,inspect,json,random,textwrap,dataclasses,gzip
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.native_full_vocab_retention import panel,capture,free,training_arrays,sphere_competitor_fit,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,default=71);p.add_argument('--device',choices=('cpu','both'),default='cpu');p.add_argument('--panel-receipt',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
if a.device=='both':assert torch.cuda.is_available();torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def sha(t):return data_sha256(t.detach().cpu().contiguous()) if isinstance(t,torch.Tensor) else data_sha256(t)
core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
loop=core.spiking_language_loop;ids=list(range(50257));loop.ensure_tokens(ids);check_vocab(core,ids)
core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
cases,_=panel(core,size='tiny');train=[r for r in cases if r.family=='A' and r.split=='train']
panel_rows=[json.loads(l)for l in gzip.open(a.panel_receipt,'rt')];assert panel_rows[0]['seed']==a.seed and panel_rows[-1]['status']=='completed'
assert panel_rows[0]['source_commit']=='5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f'
for r in panel_rows[0]['prompts']:assert core.encode_text(r['prompt'])==r['ids']
unique={}
for r in panel_rows:
 if r['stage']=='case'and r['eventful']:
  curr=unique.get(r['score_sha'])
  if curr is None or (r['margin'],r['key'])<(curr['margin'],curr['key']):unique[r['score_sha']]=r
selected=sorted(unique.values(),key=lambda r:(r['margin'],r['key']))[:2]
expect={r['key']:r for r in selected}
held=[dataclasses.replace(train[0],key=r['key'],family='natural',split='heldout',contrast='observed-winner-only',
      prompt=r['prompt'],target=r['raw_argmax'],color='observed',pair=r['key'],assignment=-1,role=-1)for r in selected]
panel_fit=next(r for r in panel_rows if r['stage']=='fitted')
cols=core.moe_cortex.columns;initial_stochastic=[bool(col.pyr.cfg.stochastic) for col in cols]
# Actual stochastic mode is kept explicit for the harness; match published anchor only if hashes agree.
for col in cols:col.pyr.cfg.stochastic=True
anchor=digest(core);oldW=loop.w_projector.detach().clone();assert anchor==panel_rows[0]['initial'] and sha(oldW)==panel_rows[0]['initial_W_sha']
emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'shape':[4,256],'initial_stochastic':initial_stochastic,'test_stochastic':True,'anchor':anchor,'W_sha':sha(oldW),'public_report_W_sha':'0180e798caf0b725567de1bfbe4be3ef48326e8c115f40414a6b5142b709d011'})
with ExternalEvaluationBackupCache() as cache:cap=[capture(core,r,ids,cache,recovery=1,release=True) for r in train]
assert digest(core)==anchor
x,y=training_arrays(cap);W,support,detail=sphere_competitor_fit(oldW,x,y,ids,ridge=.1,max_iter=40)
loop.w_projector.copy_(W);del W,oldW
learned=digest(core);wsha=sha(loop.w_projector);assert learned==panel_fit['fit_owner'] and wsha==panel_fit['fit_W_sha']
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
 def __init__(self,mode,records=None,kind='realized'):self.mode=mode;self.kind=kind;self.source=records or [];self.draws=[];self.phys=[];self.count=collections.Counter();self.index=0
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
 def receipts(self):return [{'key':list(r['key']),'shape':list(r['value'].shape),'value_sha':sha(r['value']),'native_draw_sha':sha(r['native']),'arg_sha':sha(r['arg']) if r['arg'] is not None else None,'same_native_draw':torch.equal(r['value'],r['native']),'value':r['value'].tolist(),'native_draw':r['native'].tolist(),'argument':r['arg'].tolist() if r['arg'] is not None else None} for r in self.draws]
@contextlib.contextmanager
def instrument(tape=None):
 def bg(col,prob):
  generator=g['generator_for'](col.pyr,prob.device)
  if tape.kind=='uniform':
   z=torch.rand(prob.shape,device=prob.device,dtype=prob.dtype,generator=generator);u=tape.draw(col.pyr,'basal_uniform',z,prob);return (u<prob).to(prob.dtype)
  z=torch.bernoulli(prob,generator=generator);return tape.draw(col.pyr,'basal_bernoulli',z,prob)
 def ou(ref,who):
  z=old_randn(ref,who)
  if id(who) not in owner:raise RuntimeError('unmapped OU owner')
  return tape.draw(who,'ou_standard_normal',z)
 def nwrap(self,*args,**kwargs):
  bound=nsig.bind(self,*args,**kwargs);bound.apply_defaults();v=bound.arguments;inputs={k:(sha(val) if isinstance(val,torch.Tensor) else val) for k,val in v.items() if k not in ('self','integration_factors') and (isinstance(val,(int,float,bool,torch.Tensor)) or val is None)}
  out=nstep(self,*args,**kwargs);data={k:getattr(out,k).detach().cpu().contiguous().clone() for k in ('s','v_s_pre_reset','v_d','v_a','theta_eff')}; margin=data['v_s_pre_reset']-data['theta_eff'];tape.phys.append({'owner':owner[id(self)],'tick':current[id(self)],'inputs':inputs,'input_values':{k:val.detach().cpu().contiguous().tolist() for k,val in v.items() if isinstance(val,torch.Tensor)},'outputs':{k:sha(val) for k,val in data.items()},'output_values':{k:val.tolist() for k,val in data.items()},'spike_count':int(data['s'].sum()),'nearest_threshold_abs':float(margin.abs().min()),'near_threshold_count':int((margin.abs()<1e-4).sum())});return out
 def cwrap(self,*args,**kwargs):
  who=id(self.pyr);tick=int(self._mod_ctx.get('clock_tick',core.chemistry.tick));assert who not in current;current[who]=tick
  try:return instrumented(self,*args,**kwargs)
  finally:current.pop(who)
 try:
  if tape is None:C.step=stable
  else:g[bname]=bg;ng['randn_like']=ou;N.step=nwrap;C.step=cwrap
  yield
 finally:C.step=cstep;N.step=nstep;ng['randn_like']=old_randn;g.pop(bname,None);assert not current

def run(case,tape=None,stable_pv=True):
 before=digest(core)
 with (instrument(tape) if stable_pv else contextlib.nullcontext()),ExternalEvaluationBackupCache() as cache:
  result=free(core,case,ids,cache,recovery=1,release=True,max_tokens=1)
 assert digest(core)==before
 if tape:tape.end()
 metrics={k:result[k] for k in ('case_id','decision_ids','finish_reason','exact_eos','full_rank','observed_receipt_sha256','physical_ticks')}
 return metrics
# Separate realized-event and common-uniform arms. Uniform is a lawful stochastic
# comparison with same U and each device's own p, not an exact stock Bernoulli replay.
for case in held:
 stock=run(case,stable_pv=False);ref=expect[case.key];x=stock['full_rank'][0]
 assert stock['decision_ids']==ref['native_committed_ids'] and x['feature_sha256']==ref['feature_sha']
 assert abs(x['margin']-ref['margin'])<1e-6
 base=run(case)
 emit({'stage':'stock_vs_stable','case':case.key,'prompt':case.prompt,'screen_raw_margin':ref['margin'],
       'exact_screen_owner':True,'exact_screen_first_feature':True,'stock':stock,'stable':base,
       'same_stock_stable_decision':stock['decision_ids']==base['decision_ids'],'exact_state_restore':digest(core)==learned})
 for kind in ('realized','uniform'):
  rec=Tape('record',kind=kind);one=run(case,rec);rep=Tape('replay',rec.draws,kind=kind);two=run(case,rep)
  assert one==two,('native score/receipt changed',case.key,kind);assert rec.phys==rep.phys
  if kind=='realized':assert base==one
  assert len(rec.draws)>0 and all(r['same_native_draw'] for r in rep.receipts());assert {r['key'][2] for r in rec.draws}=={('basal_bernoulli' if kind=='realized' else 'basal_uniform'),'ou_standard_normal'}
  tapes[case.key,kind]=(rec,one)
  emit({'stage':'cpu_cpu_gate','kind':kind,'case':case.key,'native_uninstrumented_exact':base==one,'replay_exact':one==two,'draws':rec.receipts(),'phys':rec.phys,'result':one,'same_native_draws':sum(r['same_native_draw'] for r in rep.receipts()),'exact_state_restore':digest(core)==learned})
if a.device=='both':
 core.to('cuda');torch.cuda.synchronize();assert sha(loop.w_projector)==wsha;gpuanchor=digest(core)
 for case in held:
  for kind in ('realized','uniform'):
   rec,one=tapes[case.key,kind];rep=Tape('replay',rec.draws,kind=kind)
   try:
    two=run(case,rep)
    emit({'stage':'cpu_cuda_matched_draws','kind':kind,'case':case.key,'exact_state_restore':digest(core)==gpuanchor,'cpu':one,'cuda':two,'draws':rep.receipts(),'cpu_phys':rec.phys,'cuda_phys':rep.phys})
   except (AssertionError,RuntimeError) as exc:
    # Explicit first mismatch/route split: retain measured prefix rather than
    # fabricating unmatched future draws or forcing the native token sequence.
    restored=digest(core)==gpuanchor
    emit({'stage':'cpu_cuda_partial','kind':kind,'case':case.key,'reason':str(exc),'exact_state_restore':restored,'cpu':one,'draws':rep.receipts(),'cpu_phys':rec.phys,'cuda_phys':rep.phys,'consumed':rep.index,'expected':len(rec.draws)})
    if not restored:raise
core.close();emit({'stage':'summary','status':'completed','scope':'Actual screen-matched stock and fixed stable-PV realized/uniform CPU tape; cross-device only when separately authorized and available.'})

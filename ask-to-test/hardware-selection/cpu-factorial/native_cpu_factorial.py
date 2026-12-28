"""CPU-only same acquired native anchor alternate-draw and 2x2 realized factor replay.
Disposable site-specific instrumentation. CPU/CPU exactness is a harness gate,
not a claim of cross-device identity. No score override or learned output forcing.
"""
import argparse,collections,contextlib,inspect,json,random,textwrap,dataclasses,gzip
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.core.local_rng import derive_noise_seed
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
 def __init__(self,mode,records=None,kind='realized',alternate=False):
  self.mode=mode;self.kind=kind;self.source=records or [];self.draws=[];self.phys=[];self.count=collections.Counter();self.index=0;self.alternate=alternate;self.generators={}
 def alt_generator(self,who):
  path=owner[id(who)]
  if path not in self.generators:self.generators[path]=torch.Generator(device='cpu').manual_seed(derive_noise_seed(20270105,path,'factorial-alternate'))
  return self.generators[path]
 def draw(self,who,site,value,arg=None,chosen=None):
  path=owner[id(who)];tick=current[id(who)];prefix=(path,int(tick),site);ordinal=self.count[prefix];self.count[prefix]+=1;key=(*prefix,ordinal)
  native=value.detach().cpu().contiguous().clone();arg=arg.detach().cpu().contiguous().clone() if arg is not None else None
  if self.mode=='record':used=native if chosen is None else chosen.detach().cpu().contiguous().clone()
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
  z=torch.bernoulli(prob,generator=generator);alt=torch.bernoulli(prob,generator=tape.alt_generator(col.pyr)) if tape.alternate else None;return tape.draw(col.pyr,'basal_bernoulli',z,prob,chosen=alt)
 def ou(ref,who):
  z=old_randn(ref,who)
  if id(who) not in owner:raise RuntimeError('unmapped OU owner')
  alt=torch.randn(ref.shape,dtype=ref.dtype,device=ref.device,generator=tape.alt_generator(who)) if tape.alternate else None
  return tape.draw(who,'ou_standard_normal',z,chosen=alt)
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


# First verify native free acquisition on this exact fitted owner; labels used only in evaluation.
A_cases=[r for r in cases if r.family=='A']
with ExternalEvaluationBackupCache() as cache:
 A=[free(core,case,ids,cache,recovery=1,release=True,max_tokens=3)for case in A_cases]
assert digest(core)==learned
acquired={r['case_id']for r in A if r['exact_eos']}
acquired_held=[r for r in A_cases if r.split=='heldout'and r.key in acquired]
emit({'stage':'acquired_A','rows':A,'exact_restore':True,'n_acquired':len(acquired),'heldout_acquired':len(acquired_held)})
if len(acquired)<3 or not acquired_held:
 emit({'stage':'summary','status':'insufficient_acquired_A'});core.close();raise SystemExit(0)
held.append(sorted(acquired_held,key=lambda r:r.key)[0])
assert a.device=='cpu'
def run(case,tape=None,stable_pv=True):
 before=digest(core);original=core._language_token_distribution
 assert '_language_token_distribution' not in vars(core)
 captures=[]
 def observe(q,prefix,pos,*args,**kwargs):
  assert not prefix and int(pos)==0 and not captures
  ret=original(q,prefix,pos,*args,**kwargs);tokens,scores,out,_=ret
  assert list(tokens)==ids and scores.shape==(len(ids),) and torch.isfinite(scores).all()
  captures.append({'score_values':scores.detach().cpu().tolist(),'score_sha':sha(scores),'query_sha':sha(q),
    'eventful':bool(loop.last_spike_nonzero),'frames':[{'tick':int(f.tick_id),'raster_sha':sha(f.spikes_by_zone),'mesh_sha':sha(f.mesh_final_source),'mesh':f.mesh_final_source.detach().cpu().tolist()}for f in out.zone_event_frames]})
  return ret
 try:
  with (instrument(tape) if stable_pv else contextlib.nullcontext()),ExternalEvaluationBackupCache() as cache:
   core._language_token_distribution=observe
   try:result=free(core,case,ids,cache,recovery=1,release=True,max_tokens=1)
   finally:del core._language_token_distribution
 finally:assert digest(core)==before
 if tape:tape.end()
 assert len(captures)==1
 metrics={k:result[k]for k in ('case_id','decision_ids','finish_reason','exact_eos','full_rank','observed_receipt_sha256','physical_ticks')}
 return dict(metrics,**captures[0])
def receipt(case,arm,tape,res):
 emit({'stage':'actual_factor_arm','case':case.key,'prompt':case.prompt,'arm':arm,'alternate_stream':tape.alternate,
  'result':res,'draws':tape.receipts(),'phys':tape.phys,'owner_exact':digest(core)==learned})
for case in held:
 stock=run(case,stable_pv=False)
 if case.key in expect:
  ref=expect[case.key];x=stock['full_rank'][0]
  assert stock['decision_ids']==ref['native_committed_ids'] and x['feature_sha256']==ref['feature_sha'] and abs(x['margin']-ref['margin'])<1e-6
 base=run(case);emit({'stage':'stock_vs_stable','case':case.key,'stock':stock,'stable':base,'same_actual_decision':stock['decision_ids']==base['decision_ids']})
 t0=Tape('record');r0=run(case,t0);assert r0==base
 receipt(case,'record_00',t0,r0)
 t1=Tape('record',alternate=True);r1=run(case,t1);receipt(case,'record_11',t1,r1)
 if [x['key']for x in t0.draws]!=[x['key']for x in t1.draws]:
  emit({'stage':'path_split','case':case.key,'reason':'recorded native semantic draw sequence differs, no forced factor crossing','base_draws':len(t0.draws),'alternate_draws':len(t1.draws)})
  continue
 arm_results={}
 for B,O in ((0,0),(1,0),(0,1),(1,1)):
  code=f'{B}{O}';mixed=[]
  for x,y in zip(t0.draws,t1.draws):
   assert x['key']==y['key']
   mixed.append((y if B else x)if x['key'][2]=='basal_bernoulli'else(y if O else x))
  rep=Tape('replay',mixed)
  try:
   rr=run(case,rep)
   assert all(x['key']==v['key'] and torch.equal(x['value'],v['value'])for x,v in zip(rep.draws,mixed))
   if code=='00':assert rr==r0 and rep.phys==t0.phys
   if code=='11':assert rr==r1 and rep.phys==t1.phys
   receipt(case,code,rep,rr);arm_results[code]=rr
  except (AssertionError,RuntimeError) as e:
   emit({'stage':'factor_partial','case':case.key,'arm':code,'reason':str(e),'consumed':rep.index,'expected':len(mixed),
    'draws':rep.receipts(),'phys':rep.phys,'owner_exact':digest(core)==learned})
   assert digest(core)==learned
 if len(arm_results)==4 and all(x['eventful']for x in arm_results.values()):
  z={k:torch.tensor(x['score_values'],dtype=torch.float64)for k,x in arm_results.items()}
  delta=lambda i,j:float((z[i]-z[j]).abs().max())
  emit({'stage':'factor_summary','case':case.key,'all_actual_eventful':True,'delta_B_given_O0':delta('10','00'),
   'delta_O_given_B0':delta('01','00'),'delta_B_given_O1':delta('11','01'),'delta_O_given_B1':delta('11','10'),
   'joint_delta':delta('11','00'),'interaction_Linf':float((z['11']-z['10']-z['01']+z['00']).abs().max()),
   'winners':{k:x['decision_ids']for k,x in arm_results.items()},'native_top2_margins':{k:x['full_rank'][0]['top2_margin']for k,x in arm_results.items()}})
 emit({'stage':'case_terminal','case':case.key,'completed_arms':len(arm_results)})
core.close();emit({'stage':'summary','status':'completed','scope':'CPU-only alternate native-law draws from independent fixed semantic local generators (no live reseed), fixed realized 2x2 replay, free max1; not device or collaborator tape replication'})

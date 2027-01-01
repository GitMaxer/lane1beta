"""Actual prospective nonnegative source-free tonic + branch carrier.
Independent owner rollbacks; no answer or lexical decoder use.
"""
import argparse,json,random,math,time
from fractions import Fraction
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin,predict
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities,branch_increment
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,compare_strict as branch_compare,check_plan_current,unpack,digest
from experiments.knowledge_core_unification.yellow.y387.local import arr
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from experiments.knowledge_core_unification.yellow.y509.budget import certify
from experiments.knowledge_core_unification.yellow.y526.lazy import lazy_select
from experiments.knowledge_core_unification.yellow.y501.tonic import Limits,plan as tonic_plan,after_local,admit_current,compare_strict as tonic_compare,units,BASE,Q

from experiments.knowledge_core_unification.yellow.y512.policy import Gate,adapt,HISTORY_SHA,PASSIVE_SHA

from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y465.run import candidate
from experiments.knowledge_core_unification.yellow.y450.run import read,arr as read_arr,set_projector
from experiments.knowledge_core_unification.yellow.y483.capture import before
from experiments.knowledge_core_unification.yellow.y537.compute_prior import FIT,CAL,HELD,Model,begin as prior_begin,predict as prior_predict,observe as prior_observe
SEEDS=FIT+CAL+HELD;PROMPT='Observe the neutral laboratory reference.';MODES=('always','periodic','history','frozen','adaptive');LIM=Limits()
class CarrierPolicy:
 identity=sha256(b'Y537 current exact active branch preview; learned compute-only prior, fixed native qualification').hexdigest()
 def predict(self,row):
  safe=row['pre']['safe'];assert type(safe) is bool;return dict(status='fixed_carrier' if safe else 'chemical_refusal',score=1. if safe else 0.,accepted=safe)

def chemistry(core,tick):
 c=core.chemistry;return dict(tick=tick,phase=str(c.phase),atp=[float(v) for v in c.zone_atp[:2]],ado=[float(v) for v in c.zone_ado[:2]],global_ado=float(c.s.ado))
def before_pair(core,tick):
 c=chemistry(core,tick-1);safe=c['phase']=='awake' and min(c['atp'])>=.25 and max(*c['ado'],c['global_ado'])<=.75
 return [dict(chem=c,safe=bool(safe),zone=z) for z in range(2)]
def query(core):return core._prepare_language_query(PROMPT,core.compute_stimulus_vec64(core.encode_text(PROMPT)),fast=False,hippocampal_learning_override=False)
def warm(core):
 frames=[];tick=core.life.tick;start=clocks(core)
 def hook(*a,**kw):
  o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
 with scoped(core.life,'tick',hook):query(core)
 assert len(frames)==8 and clocks(core)==(start[0]+8,start[1]+8);return frames
def tensor_args(a,kw):
 def val(v):
  if isinstance(v,torch.Tensor):return packed(v)
  if v is None or isinstance(v,(bool,int,float,str)):return v
  return dict(type=type(v).__name__,sha=data_sha256(v))
 return dict(args=[val(v) for v in a],kwargs={k:val(v) for k,v in kw.items()})

def trial(core,q,m,codecs,policy,bplan,mode,warmframes,counter,checkpoint,model=None,offset=0):
 guard='dual';capture=mode=='capture_stock';prior_mode='always' if mode in ('capture_stock','capture_route') else mode
 assert guard=='dual' and prior_mode in ('always','periodic','history','frozen','adaptive');wall_all=time.perf_counter();cols=list(core.moe_cortex.columns);trees=[c.dendrite for c in cols];baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);start=clocks(core);records=[];prelude=[];hist=[opportunities([f])[0,:,0].tolist() for f in warmframes];spent=0;fatal=False;decision=None;deliveries={};raw_rows={};local_rows={}
 x=core.compute_stimulus_vec64(core.encode_text(PROMPT));before_h=q.validate(m).payload;check_plan_current(bplan,q.packet.h().reshape(2,128),q.packet.source_pin,[c.map_sha for c in codecs],policy)
 def execute(d,phase):
  nonlocal decision,deliveries,raw_rows,local_rows,spent,fatal
  decision=d;deliveries={};raw_rows={};local_rows={};st=clocks(core)
  with ExitStack() as inner:
   for z,col in enumerate(core.moe_cortex.columns):
    pool=col.pyr;call=pool.step;tr=col.dendrite;orig=tr.step;c=codecs[z]
    def pinst(*a,_p=pool,_z=z,_call=call,**kw):return pyr(_p,_z,_call,*a,**kw)
    def dinst(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):return dstep(_z,_t,_orig,_c,*a,**kw)
    inner.enter_context(scoped(pool,'step',pinst));inner.enter_context(scoped(tr,'step',dinst))
   o=core.life.tick(core,x,hippocampal_learning_override=False)
  end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];counter[phase]+=1
  if True:
   readback=[];measured=[];admissions=[]
   for z in range(2):
    row=raw_rows.get(z);c=codecs[z];d=deliveries.get(z);l=local_rows.get(z);raw=None;qual=None
    if row is not None and d is not None and np.any(unpack(d['realized'])>0):
     try:raw=branch_increment(trees[z],row)[list(c.actual_branches)].tolist()
     except ValueError as ex:row['readback_refusal']=str(ex)
     if l is not None and l.get('plan') is not None and l.get('after') is not None:
      expected=(unpack(d['realized'])[list(c.electrodes)].astype('f8')*np.asarray(c.gains)).tolist();qual=admit_current(l['plan'],l['after'],ff[0],branch_observed=raw,branch_expected=expected,branch_tol=bplan.branch_tol)
    measured.append(raw);admissions.append(qual);readback.append(raw if qual is not None and qual['status']=='current_event_branch_qualified' else None)

   ns,rec=transition(bplan,state,decision,[deliveries.get(z) for z in range(2)],ff[0],readback)
   return ns,dict(receipt=rec,branch_rows=[raw_rows.get(z) for z in range(2)],local_rows=[local_rows.get(z) for z in range(2)],measured_branch=measured,local_admission=admissions,tonic_spent_units=spent,fatal=fatal)
 def pyr(self,z,call,*a,**kw):
  nonlocal spent,fatal
  if z is None or decision is None:return call(*a,**kw)
  d=deliveries.get(z)
  if d is None or not np.any(unpack(d['realized'])>0):return call(*a,**kw)
  if z in local_rows:raise RuntimeError('duplicate current pool call')
  st=clocks(core);assert st[0]==st[1]==decision['tick'];ch=chemistry(core,st[0]);row=dict(tick=st,inputs=tensor_args(a,kw),pool_pre={k:packed(v) for k,v in vars(self).items() if isinstance(v,torch.Tensor)},actual_chem=ch,plan=None,after=None)
  try:
   g,k,e,sp=predict(self,a,kw);tp=tonic_plan(g,k,e,sp,chem=ch,tick=st[0],zone=z,limits=LIM,spent_units=spent,mode='active');row['plan']=tp
  except ValueError as ex:
   row['refusal']=str(ex);o=call(*a,**kw);local_rows[z]=row;return o
  applied=a[3].new_tensor(unpack(tp['tonic']).copy()).reshape(a[3].shape);aa=(*a[:3],applied,*a[4:]);o=call(*aa,**kw);ag=arr(o.v_s_pre_reset)-arr(o.theta_eff);after=after_local(tp,arr(applied).astype('f4'),arr(o.s)>0,ag);row['after']=after;row['actual_tonic_arg']=packed(applied);row['native_s']=packed(o.s);row['native_v_s_pre_reset']=packed(o.v_s_pre_reset);row['native_theta_eff']=packed(o.theta_eff)
  n=after['actual_extra_units']
  if n is None or not after['safe_actual_dose']:fatal=True
  else:spent+=n
  local_rows[z]=row;return o
 def dstep(_z,_t,_orig,_c,*a,**kw):
  if decision is None:return _orig(*a,**kw)
  if _z in deliveries:raise RuntimeError('duplicate current branch call')
  _c.verify(_t);q.validate(m);x=a[0] if a else kw['x_in'];xx=x.detach().cpu().contiguous().numpy();r=deliver(decision['targets'][_z],xx,adjust=allocate);u=x.new_tensor(unpack(r['configured']).copy()).reshape(x.shape);y=x+u;assert torch.equal(y-x,u);row=dict(raw_input=packed(x),prior_v=packed(_t.branch_v),dt=float(kw.get('dt',1.)),tick=clocks(core));o=_orig(y,*a[1:],**kw) if a else _orig(**dict(kw,x_in=y));row['branch_v']=packed(_t.branch_v);deliveries[_z]=r;raw_rows[_z]=row;return o

 try:
  wall_start=time.perf_counter();terminal=None;result=None;prior_state=prior_begin()
  for j in range(offset):
   st=clocks(core);o=core.life.tick(core,x,hippocampal_learning_override=False);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and clocks(core)==(st[0]+1,st[1]+1);counter['committed']+=1;hist.append(opportunities(ff)[0,:,0].tolist());prelude.append(ff[0]);checkpoint(dict(prelude=j,frame=ff[0]))
  route_start=clocks(core);state=begin(bplan,route_start[0])
  for i in range(32 if capture else 64):
   if state.status!='running':break
   proof=certify([[b.mass for b in z] for z in bplan.batches],state.cursor,state.spent,bplan.budget)
   if proof['status']=='terminal_budget_refusal':terminal=proof;break
   st=clocks(core);pre=before_pair(core,st[0]+1);raw_pre=before(core,x,hist[-8:],0,i%8);eligible=tuple(z for z in range(2) if pre[z]['safe'] and state.cursor[z]<len(bplan.batches[z]));subset_order=[ss for ss in ((0,1),(0,),(1,)) if set(ss)<=set(eligible)]
   branch_mode='correct'
   def get_decision(ss):
    pp=[dict(v,safe=v['safe'] and z in ss) for z,v in enumerate(pre)]
    return propose(bplan,state,policy,pp,tick=st[0]+1,mode=branch_mode)
   geom=[]
   for z in range(2):
    j=state.cursor[z];remain=len(bplan.batches[z])-j;b=bplan.batches[z][j] if remain else None
    geom.append(dict(pending=b is not None,mass=float(Fraction(*b.mass)) if b else 0.,count=len(b.positions) if b else 0,remaining=remain,cursor=j,qmax=float(np.max(unpack(b.correct))) if b else 0.))
   specs=[]
   for ss in subset_order:
    d=get_decision(ss)
    if tuple(z for z,b in enumerate(d['batches']) if b is not None)!=ss:continue
    mass=sum((Fraction(*bplan.batches[z][state.cursor[z]].mass) for z in ss),Fraction());specs.append(dict(subset=ss,mass=(mass.numerator,mass.denominator)))
   prior_decision=prior_predict(model,prior_state,raw_pre,geom,bool(specs),prior_mode)
   candidates=[];chosen=None;tic=time.perf_counter();spent0=spent;fatal0=fatal;prepin=state_hash(core);prerng=rng_pin()
   if prior_decision['attempt']:
    life=core.life;assert getattr(core,'external_sleep_phase_fn',None) is None,'no external callback';require_quiescent_prediction_credit(core.spiking_language_loop,'Y533 current preview group');snap=life.export_tick_snapshot(core);assert snap['runtime_version']==2 and set(snap['roots'])=={'life','chemistry','son_column','moe_cortex'};snapshot_sha=data_sha256(snap);group_verified=None
    def evaluate(spec):
     nonlocal spent,fatal
     ss=spec['subset'];d=get_decision(ss)
     try:
      ns,rr=execute(d,'preview');selected=all(rr['receipt']['qualified'][z] for z in ss) and not fatal
      c=dict(subset=ss,status='qualified' if selected else 'refused',raw=rr,sha=digest(rr),cost_branch=sum((Fraction(*v['mass']) for v in rr['receipt']['deliveries'] if v is not None),Fraction()),cost_tonic=spent-spent0)
      c['cost_branch']=[c['cost_branch'].numerator,c['cost_branch'].denominator];candidates.append(c)
     finally:
      life.restore_tick_snapshot(core,snap);spent=spent0;fatal=fatal0
     ts=time.perf_counter();restored_snapshot=data_sha256(life.export_tick_snapshot(core));snapshot_seconds=time.perf_counter()-ts
     restored=dict(snapshot_sha=restored_snapshot,rng=rng_pin(),clock=clocks(core),same_life=core.life is life,sha=None,weight=None)
     full_seconds=None
     if guard=='full_control':
      ts=time.perf_counter();restored.update(sha=state_hash(core),weight=learned(core));full_seconds=time.perf_counter()-ts
     c['restored']=restored;c['preview_scope']=dict(status='dual_preview_only',native_snapshot_contract='integrated.native_tick_snapshot.v2',physical_authority=False);c['guard_seconds']=dict(snapshot=snapshot_seconds,full=full_seconds)
     checkpoint(dict(index=i,candidate=c,pre_sha=prepin,pre_rng=prerng,pre_clock=st,snapshot_sha=snapshot_sha))
     assert restored['snapshot_sha']==snapshot_sha and restored['rng']==prerng and restored['clock']==st and restored['same_life'],'native four-root speculative rollback'
     if guard=='full_control':assert restored['sha']==prepin and restored['weight']==wt,'full speculative control rollback'
     return c
    chosen,lazy_receipt=lazy_select(specs,evaluate)
    d=get_decision(chosen['subset'] if chosen and not capture else ())
    assert getattr(core,'external_sleep_phase_fn',None) is None;require_quiescent_prediction_credit(core.spiking_language_loop,'Y533 before actual commit');ts=time.perf_counter();group_verified=dict(sha=state_hash(core),weight=learned(core),rng=rng_pin(),clock=clocks(core),snapshot_sha=data_sha256(life.export_tick_snapshot(core)),source_unchanged=q.validate(m).payload==before_h,same_life=core.life is life);group_seconds=time.perf_counter()-ts
    checkpoint(dict(index=i,group_verified=group_verified,pre_sha=prepin,pre_rng=prerng,snapshot_sha=snapshot_sha))
    assert group_verified==dict(sha=prepin,weight=wt,rng=prerng,clock=st,snapshot_sha=snapshot_sha,source_unchanged=True,same_life=True),'full group boundary before commit'
    group_scope=dict(native_snapshot_contract='integrated.native_tick_snapshot.v2',no_external_callback=True,quiescent_credit=True,root_per_candidate_count=len(candidates),full_per_candidate_count=len(candidates) if guard=='full_control' else 0,intermediate_full_scope='verified' if guard=='full_control' or not candidates else 'not_fully_observed',full_group_boundary=True,physical_authority=False)
   else:snapshot_sha=None;lazy_receipt=None;group_verified=None;group_seconds=None;group_scope=None;d=get_decision(())
   captured=time.perf_counter()-tic;tic=time.perf_counter();ns,actual=execute(d,'committed')
   label=bool(chosen is not None) if prior_decision['attempt'] else None
   selected=list(chosen['subset']) if chosen and not capture else None
   if selected is not None:assert digest(actual)==chosen['sha'],'selected preview/actual mismatch'
   assert not fatal,'actual tonic safety violation'
   hist.append(opportunities([actual['receipt']['frame']])[0,:,0].tolist());prior_state,prior_update=prior_observe(model,prior_state,prior_decision,label)
   rec=dict(pre=pre,phys_pre=raw_pre,geom=geom,prior_decision=prior_decision,prior_update=prior_update,prior_state=prior_state,preview_label=label,preview_winner=list(chosen['subset']) if chosen else None,pre_sha=prepin,pre_rng=prerng,snapshot_sha=snapshot_sha,guard=guard,group_verified=group_verified,group_seconds=group_seconds,group_scope=group_scope,lazy=lazy_receipt,candidates=candidates,selected=selected,preview_seconds=captured,actual_seconds=time.perf_counter()-tic,**actual)
   records.append(rec);checkpoint(dict(index=i,committed=rec))
   state=ns
  assert (state.status!='running' or terminal is not None or capture and state.index==32) and q.validate(m).payload==before_h and learned(core)==wt
  v=np.zeros((2,128),float);seen=np.zeros((2,128),bool)
  for row in records:
   r=row['receipt']
   for z,b in enumerate(r['decision']['batches']):
    if b is None or not r['qualified'][z]:continue
    ba=bplan.batches[z][b];observed=np.asarray(r['readback'][z])
    for p,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,p];v[z,p]=observed[j]/bplan.scale;seen[z,p]=True
  h=q.packet.h().reshape(2,128);positive=h>0;error=float(np.max(abs(v-h)));qualified=bool(not capture and state.status=='support_complete' and np.array_equal(seen,positive) and error<=1e-4)
  result=dict(mode=mode,guard=guard,baseline=pin,start=start,route_start=route_start,offset=offset,prelude=prelude,prior_final=prior_state,status='capture_complete' if capture else 'terminal_budget_refusal' if terminal is not None else state.status,terminal=terminal,wall_seconds=time.perf_counter()-wall_start,records=records,physical_ticks=state.index+len(prelude),route_ticks=state.index,preview_ticks=sum(len(r['candidates']) for r in records),spent=state.spent,tonic_spent_units=spent,cursor=state.cursor,chain=state.chain,final_clocks=clocks(core),h_unchanged=True,field=dict(status='qualified_support_assisted' if qualified else 'refused',observed_positive=int(seen.sum()),required_positive=int(positive.sum()),max_error=error,values=v.tolist() if qualified else None))
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start and learned(core)==wt
 if result is not None:result['full_arm_wall_seconds']=time.perf_counter()-wall_all
 return result
def compare(a,b):
 ba=branch_compare({'rows':[x['receipt'] for x in a['records']]},{'rows':[x['receipt'] for x in b['records']]});ba['physical_window_match']=a['physical_ticks']==b['physical_ticks'];local={}
 for name,r in [('a',a),('b',b)]:
  d={}
  for row in r['records']:
   t=row['receipt']['decision']['tick']
   for z,l in enumerate(row['local_rows']):
    if l is None or l.get('plan') is None or l.get('after') is None:continue
    v=row['receipt']['deliveries'][z];d[(t,z)]=dict(plan=l['plan'],local=l['after'],branch_base_sha=v['base']['sha'],branch_dose=v['mass'])
  local[name]=d
 common=sorted(set(local['a'])&set(local['b']));t=tonic_compare([local['a'][i] for i in common],[local['b'][i] for i in common]);t['missing_peer_calls']=len(set(local['a'])^set(local['b']));t['all_local_calls_matched']=t['strict'] and not t['missing_peer_calls'];return dict(branch=ba,tonic=t,strict=bool(ba['strict'] and ba['physical_window_match'] and t['all_local_calls_matched']))

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--seal',type=Path);p.add_argument('--seal-sha');a=p.parse_args();seed=a.seed;assert seed in SEEDS
 cohort='fit' if seed in FIT else 'cal' if seed in CAL else 'held';models={};seal_pin=None
 if cohort=='held':
  assert a.seal is not None and a.seal_sha and sha256(a.seal.read_bytes()).hexdigest()==a.seal_sha;seal_pin=a.seal_sha;seal=json.loads(a.seal.read_bytes());assert seal['status']=='sealed' and tuple(seal['held_ids'])==HELD
  for k,v in seal['models'].items():
   if v['selected'] is not None:models[k]=Model(**v['selected']['model'])
 else:assert a.seal is None and a.seal_sha is None
 policy=CarrierPolicy();policies={'fixed':policy};modes=('capture_stock','capture_route') if cohort!='held' else tuple(k for k in MODES if k in ('always','periodic') or k in models)
 w,m,sources,fits,_unused=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);loop=core.spiking_language_loop;out=a.directory/f'{seed}.json';d=dict(seed=seed,trained=True,cohort=cohort,seal_sha=seal_pin,guard='dual',physical_ticks=0,unavailable_models=[k for k in MODES if cohort=='held' and k not in modes],status='running',attempts=[],training=[],teaching_frames=[],fit={},solves=[],preview_ticks=0,carrier_committed=0,policy_pins={k:v.identity for k,v in policies.items()},scope='protected trained owner, native field carrier only',chart_sha=chart.map_sha)
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 def teach(i):
  src=sources[i];start=clocks(core);tick=core.life.tick;frames=[]
  def hook(*a,**kw):
   o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
  with scoped(core.life,'tick',hook):
   pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(s),core.encode_text(src['answer'])) for s in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'))
  end=clocks(core);assert end[0]-start[0]==end[1]-start[1]==len(frames);d['physical_ticks']+=len(frames);d['teaching_frames']+=frames;d['training'].append(dict(phase=src['phase'],ticks=len(frames),start=start,end=end));save();return loop.w_projector.detach().clone()
 def fr(name,cases):
  r=read(core,cases,fit=True);d['fit'][name]=r;d['physical_ticks']+=r['report']['physical_ticks'];save();return r
 try:
  loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);routes=[]
  with route(core,lex,chart,m,'source_chart',routes):
   A=teach(0);B=teach(1);set_projector(core,A);prior=fr('prior',fits);oldids={x['id'] for x in fits[:2]};old=[r for r in prior['report']['rows'] if r['case_id'] in oldids]
   if len(old)!=2 or not all(r['completed_correct'] for r in old):d.update(status='old_fit_refused',routes=len(routes));save();return
   X=np.stack([read_arr(r['x']) for r in prior['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);new=[]
   for c in fits[2:]:
    z=next((r for r in prior['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']),None)
    if z is None:d.update(status='new_event_refused',routes=len(routes));save();return
    new.append(dict(id=c['id'],x=z['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
   D,info=candidate(A,B,X,new);d['solves']=[info];save()
   if D is None:d.update(status='FIT_solver_refused',routes=len(routes));save();return
   set_projector(core,D);fitD=fr('candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):
    earned=[]
    for z in new:
     rr=[r for r in fitD['rows'] if r['id']==z['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
     if r0 is None or r0['selected']!=z['target'] or r0['x']['sha']!=z['x']['sha'] or r1 is None:break
     earned.append(dict(id=z['id'],x=r1['x'],target=core.eos_token_id,earned_eos=True))
    if len(earned)==2:
     v,info=candidate(A,B,X,new+earned);d['solves'].append(info)
     if v is not None:D=v;set_projector(core,D);fitD=fr('joint_candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):d.update(status='FIT_native_refused',routes=len(routes));save();return
  # Exact protected rest before each independent physical carrier.
  d['routes']=len(routes);pin=state_hash(core);rp=rng_pin();wt=learned(core);rest=clocks(core);d.update(D_rest_sha=pin,D_rng_sha=rp,D_clock=rest,frozen_weight_sha=wt,D_projector_sha=data_sha256(D));frames=d['teaching_frames'][-8:];d['warmup']=frames;d['rest_history']=opportunities(frames)[:,:,0].tolist()
  trees=[c.dendrite for c in core.moe_cortex.columns];positions=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];cs=pair(trees,positions);d['codecs']=[asdict(c) for c in cs];d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level),tree_sha=c.tree_sha) for t,c in zip(trees,cs)]
  for i,src in enumerate(sources):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',src['id'],'patient'));packet=q.validate(m);plans={k:make_plan(packet.h().reshape(2,128),cs,packet_pin=packet.source_pin,policy_pin=v.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5) for k,v in policies.items()};rec=dict(source=i,source_name=src['id'],field_sha=packet.h_sha,source_pin=packet.source_pin,plans={k:asdict(v) for k,v in plans.items()},arms={});d['attempts'].append(rec)
   for offset in ((0,) if cohort!='held' else (0,8,16,24)):
    for mode in modes:
     key=f'{offset}:{mode}';counter={'preview':0,'committed':0}
     def checkpoint(raw=None):
      if raw is not None:
       with (a.directory/f'{seed}.{i}.{offset}.{mode}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
      d['active_attempt']=dict(source=i,offset=offset,mode=mode,counts=counter);(a.directory/f'{seed}.progress.json').write_text(json.dumps(d['active_attempt']))
     with core.evaluation_context():r=trial(core,q,m,cs,policy,plans['fixed'],mode,frames,counter,checkpoint,models.get(mode),offset)
     assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==rest and learned(core)==wt and q.validate(m).payload==packet.payload
     d['physical_ticks']+=r['physical_ticks'];d['carrier_committed']+=r['physical_ticks'];d['preview_ticks']+=r['preview_ticks'];assert counter==dict(preview=r['preview_ticks'],committed=r['physical_ticks']);d.pop('active_attempt');rec['arms'][key]=r;save();print(seed,i,offset,mode,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],flush=True)
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()

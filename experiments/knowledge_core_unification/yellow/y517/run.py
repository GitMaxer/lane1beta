"""Actual prospective nonnegative source-free tonic + branch carrier.
Independent owner rollbacks; no answer or lexical decoder use.
"""
import argparse,json,random,math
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
from experiments.knowledge_core_unification.yellow.y509.budget import certify
from experiments.knowledge_core_unification.yellow.y501.tonic import Limits,plan as tonic_plan,after_local,admit_current,compare_strict as tonic_compare,units,BASE,Q

from ..y512.policy import Gate,adapt,HISTORY_SHA,PASSIVE_SHA
from .policy import TrainedGate,seal as trained_admission,TRAINED_SHA
from ..y459.capture import fixture,make_core,route
from ..y465.run import candidate
from ..y450.run import read,arr as read_arr,set_projector
from ..y483.capture import before
SEEDS=(28171,28173,28177);PROMPT='Observe the neutral laboratory reference.';MODES=('passive_stock','history_stock','no_drive','trained_stock','active','tonic_sham');LIM=Limits()
class CarrierPolicy:
 identity=sha256(b'Y503 fixed always-attempt current pre-safe positive branch batches; event after only; no source or passive forecast').hexdigest()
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

def trial(core,q,m,codecs,policy,bplan,mode,warmframes):
 cols=list(core.moe_cortex.columns);trees=[c.dendrite for c in cols];baseline=core.export_runtime_state();pin=state_hash(core);rp=rng_pin();wt=learned(core);start=clocks(core);state=begin(bplan,start[0]);records=[];tail=[];decision=None;deliveries={};raw_rows={};local_rows={};actual=0;spent=0;fatal=False;terminal=None;tick=core.life.tick;hist=[opportunities([f])[0,:,0].tolist() for f in warmframes];slot=0
 before_h=q.validate(m).payload;check_plan_current(bplan,q.packet.h().reshape(2,128),q.packet.source_pin,[c.map_sha for c in codecs],policy)
 def hook(*a,**kw):
  nonlocal state,decision,deliveries,raw_rows,local_rows,actual,fatal,terminal,slot
  st=clocks(core);assert st[0]==st[1]==start[0]+actual;decision=None;deliveries={};raw_rows={};local_rows={}
  pre=None
  if state.status=='running' and not fatal and terminal is None:
   x=a[1] if len(a)>1 else kw['x'];pre=before(core,x,hist[-8:],0,slot);decision=propose(bplan,state,policy,[adapt(pre,z,policy.mode) for z in range(2)],tick=st[0]+1,mode='stock_shadow' if mode=='no_drive' else 'correct')
  with ExitStack() as inner:
   for z,col in enumerate(core.moe_cortex.columns):
    pool=col.pyr;call=pool.step;tr=col.dendrite;orig=tr.step;c=codecs[z]
    def pinst(*a,_p=pool,_z=z,_call=call,**kw):return pyr(_p,_z,_call,*a,**kw)
    def dinst(*a,_z=z,_t=tr,_orig=orig,_c=c,**kw):return dstep(_z,_t,_orig,_c,*a,**kw)
    inner.enter_context(scoped(pool,'step',pinst));inner.enter_context(scoped(tr,'step',dinst))
   o=tick(*a,**kw)
  end=clocks(core);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1 and end==(st[0]+1,st[1]+1) and ff[0]['tick']==end[0];actual+=1;slot+=1;hist.append(opportunities(ff)[0,:,0].tolist())
  if decision is not None:
   readback=[];measured=[];admissions=[]
   for z in range(2):
    row=raw_rows.get(z);c=codecs[z];d=deliveries.get(z);l=local_rows.get(z);raw=None;qual=None
    if row is not None and d is not None and np.any(unpack(d['realized'])>0):
     try:raw=branch_increment(trees[z],row)[list(c.actual_branches)].tolist()
     except ValueError as ex:row['readback_refusal']=str(ex)
     if l is not None and l.get('plan') is not None and l.get('after') is not None:
      expected=(unpack(d['realized'])[list(c.electrodes)].astype('f8')*np.asarray(c.gains)).tolist();qual=admit_current(l['plan'],l['after'],ff[0],branch_observed=raw,branch_expected=expected,branch_tol=bplan.branch_tol)
    measured.append(raw);admissions.append(qual);readback.append(raw if qual is not None and qual['status']=='current_event_branch_qualified' else None)
   state,rec=transition(bplan,state,decision,[deliveries.get(z) for z in range(2)],ff[0],readback);records.append(dict(pre=pre,receipt=rec,branch_rows=[raw_rows.get(z) for z in range(2)],local_rows=[local_rows.get(z) for z in range(2)],measured_branch=measured,local_admission=admissions,tonic_spent_units=spent))
   if mode!='no_drive' and state.status=='running':
    proof=certify([[b.mass for b in z] for z in bplan.batches],state.cursor,state.spent,bplan.budget)
    if proof['status']=='terminal_budget_refusal':terminal=proof
  else:tail.append(ff[0])
  decision=None;return o
 def pyr(self,z,call,*a,**kw):
  nonlocal spent,fatal
  if z is None or decision is None:return call(*a,**kw)
  d=deliveries.get(z)
  if d is None or not np.any(unpack(d['realized'])>0):return call(*a,**kw)
  if z in local_rows:raise RuntimeError('duplicate current pool call')
  st=clocks(core);assert st[0]==st[1]==decision['tick'];ch=chemistry(core,st[0]);row=dict(tick=st,inputs=tensor_args(a,kw),pool_pre={k:packed(v) for k,v in vars(self).items() if isinstance(v,torch.Tensor)},actual_chem=ch,plan=None,after=None)
  try:
   g,k,e,sp=predict(self,a,kw);tp=tonic_plan(g,k,e,sp,chem=ch,tick=st[0],zone=z,limits=LIM,spent_units=spent,mode='active' if mode=='active' else 'sham' if mode=='tonic_sham' else 'stock');row['plan']=tp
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
  with ExitStack() as st:
   st.enter_context(scoped(core.life,'tick',hook))
   for _ in range(8):
    slot=0;query(core);assert slot==8
    if state.status!='running' or fatal or terminal is not None:break
  assert (state.status!='running' or fatal or terminal is not None) and actual<=64 and actual==len(records)+len(tail) and len(tail)<=7 and q.validate(m).payload==before_h and learned(core)==wt
  result=dict(mode=mode,baseline=pin,start=start,status='tonic_safety_refusal' if fatal else ('terminal_budget_refusal' if terminal is not None else state.status),route_status=state.status,terminal=terminal,records=records,tail=tail,physical_ticks=actual,route_ticks=state.index,tail_ticks=len(tail),spent=state.spent,tonic_spent_units=spent,cursor=state.cursor,chain=state.chain,final_clocks=clocks(core),h_unchanged=True)
  if mode!='no_drive':
   v=np.zeros((2,128),float);seen=np.zeros((2,128),bool)
   for row in records:
    r=row['receipt']
    for z,b in enumerate(r['decision']['batches']):
     if b is None or not r['qualified'][z]:continue
     ba=bplan.batches[z][b];observed=np.asarray(r['readback'][z])
     for p,j in zip(ba.positions,ba.branches,strict=True):assert not seen[z,p];v[z,p]=observed[j]/bplan.scale;seen[z,p]=True
   h=q.packet.h().reshape(2,128);positive=h>0;error=float(np.max(abs(v-h)));qualified=bool(not fatal and state.status=='support_complete' and np.array_equal(seen,positive) and error<=1e-4);result['field']=dict(status='qualified_support_assisted' if qualified else 'refused',observed_positive=int(seen.sum()),required_positive=int(positive.sum()),declared_structural_zeros=int((~positive).sum()),max_error=error,values=v.tolist() if qualified else None)
  return result
 finally:
  core.load_runtime_state(baseline,remove_missing_attributes=True,_transactional=False);assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==start and learned(core)==wt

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
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--passive',type=Path,required=True);p.add_argument('--trained',type=Path,required=True);p.add_argument('--held',type=Path,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 eligibility=trained_admission(a.trained,a.held);policies={k:Gate(k,a.history,a.passive) for k in ('history','passive')}
 if eligibility['selected'] is not None:policies['trained']=TrainedGate(a.trained,a.held)
 modes=MODES if 'trained' in policies else ('passive_stock','history_stock')
 w,m,sources,fits,_unused=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);loop=core.spiking_language_loop;out=a.directory/f'{seed}.json';d=dict(seed=seed,trained=True,physical_ticks=0,status='running',attempts=[],training=[],teaching_frames=[],fit={},solves=[],admission=eligibility,policy_pins={k:v.identity for k,v in policies.items()},scope='protected trained owner, native field carrier only',chart_sha=chart.map_sha)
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
   for mode in modes:
    k='passive' if mode=='passive_stock' else 'history' if mode=='history_stock' else 'trained'
    with core.evaluation_context():r=trial(core,q,m,cs,policies[k],plans[k],mode,frames)
    assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==rest and learned(core)==wt and q.validate(m).payload==packet.payload
    d['physical_ticks']+=r['physical_ticks'];rec['arms'][mode]=r;save();print(seed,i,mode,r['status'],r.get('field',{}).get('status'),r['route_ticks'],r['tonic_spent_units'],flush=True)
   if 'trained' in policies:rec['strict_active_sham']=compare(rec['arms']['active'],rec['arms']['tonic_sham']);rec['branch_active_stock']=branch_compare({'rows':[x['receipt'] for x in rec['arms']['active']['records']]},{'rows':[x['receipt'] for x in rec['arms']['trained_stock']['records']]});save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()

"""Actual real-dyadic common-dose carrier supervisor.
Same current base only; current branch inverse and own native event mandatory.
No source/answer selection or other-arm physical state.
"""
import numpy as np
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import verify_plan,State,pack,unpack,digest,pair,unpair,propose as old_propose,event_pair,require
from experiments.knowledge_core_unification.yellow.y505.lattice import exact
from experiments.knowledge_core_unification.yellow.y506.common import common
TOL=F(1,10_000_000)

def propose(plan,state,policy,pre_pair,*,tick,mode):
 require(mode in ("correct","sham"),"real-dyadic physical mode only")
 d=old_propose(plan,state,policy,pre_pair,tick=tick,mode=mode)
 # Reserve a priori nominal+total-error envelope on both columns, not
 # observed later zone or other-arm data. State spent is real dyadic.
 reserved=unpair(state.spent)
 for z,j in enumerate(d['batches']):
  if j is None:continue
  mass=unpair(plan.batches[z][j].mass);bound=mass+TOL
  if reserved+bound>unpair(plan.budget):
   d['batches'][z]=None;d['targets'][z]=pack(np.zeros(plan.width[z],dtype='f4'));d['sham_contrast'][z]=False;d['pred'][z]['route_reason']='real_dyadic_budget_refusal'
  else:reserved+=bound
 d['real_scope']='current_owner_common_dyadic';d['sha']=digest({k:v for k,v in d.items() if k!='sha'})
 return d

def deliver(plan,decision,z,raw_base):
 x=np.asarray(raw_base);j=decision['batches'][z];require(x.dtype==np.float32 and x.size==plan.width[z] and np.isfinite(x).all(),'actual current FP32 base')
 shape=x.shape;x=x.reshape(plan.width[z]);status='no_target';r=None;y=x.copy()
 if j is not None:
  b=plan.batches[z][j];a=unpack(b.correct);s=unpack(b.sham);require(np.array_equal(unpack(decision['targets'][z]),a if decision['mode']=='correct' else s),'current target')
  ya,yb,r=common(x,a,s);status='exact_common' if r['status']=='exact_common' else 'common_refusal';y=ya if decision['mode']=='correct' else yb
  if status!='exact_common':require(np.array_equal(y,x),'refusal unchanged')
 d=[exact(v)-exact(p) for p,v in zip(x,y)];v=np.array([float(i) for i in d],dtype='f8')
 require(all(exact(i)==j for i,j in zip(v,d,strict=True)) and np.all(v>=0),'exact representable real increments')
 mass=sum(d,F(0))
 if status=='exact_common':require(mass==unpair(r['actual']) and abs(mass-unpair(plan.batches[z][j].mass))<=TOL and np.array_equal(v>0,unpack(decision['targets'][z])>0),'true current common mass and support')
 else:require(mass==0,'zero on refusal')
 return dict(status=status,base=pack(x.reshape(shape)),actual_input=pack(y.reshape(shape)),realized=pack(v),mass=pair(mass),common=r)

def transition(plan,state,decision,deliveries,frame,readback):
 require(decision['real_scope']=='current_owner_common_dyadic' and decision['prior_chain']==state.chain and decision['index']==state.index and decision['tick']==state.next_tick and decision['plan']==plan.identity and digest({k:v for k,v in decision.items() if k!='sha'})==decision['sha'],'decision provenance')
 require(len(deliveries)==len(readback)==2,'two current zones')
 ev=event_pair(frame,decision['tick']);cur=list(state.cursor);spent=unpair(state.spent);qual=[];reason=[];missing=False
 for z,d in enumerate(deliveries):
  j=decision['batches'][z]
  if d is None:missing|=j is not None;qual.append(False);reason.append('missing_active_dendrite' if j is not None else 'missing_inactive_dendrite');continue
  check=deliver(plan,decision,z,unpack(d['base']));require(digest(check)==digest(d),'real common local receipt replay')
  v=unpack(d['realized']);spent+=unpair(d['mass']);ok=False;why='no_batch'
  if j is not None:
   require(j==cur[z],'cursor order')
   if d['status']!='exact_common':why='common_refusal'
   elif not ev[z]:why='missing_current_event'
   elif readback[z] is None:why='missing_branch_readback'
   else:
    observed=np.asarray(readback[z],dtype='f8');expected=v[list(plan.electrodes[z])]*np.asarray(plan.gains[z]);require(observed.shape==expected.shape and np.isfinite(observed).all(),'finite actual branch inverse');ok=bool(np.max(abs(observed-expected))<=plan.branch_tol);why='qualified' if ok else 'branch_readback_mismatch'
   if ok:cur[z]+=1
  else:require(not np.any(v),'nonzero dose without batch')
  qual.append(ok);reason.append(why)
 require(spent<=unpair(plan.budget),'actual real cumulative bound')
 idx=state.index+1;done=all(c==len(plan.batches[z]) for z,c in enumerate(cur));status='missing_dendrite_refusal' if missing else ('support_complete' if done else ('horizon_refusal' if idx==plan.max_ticks else 'running'))
 r=dict(decision=decision,deliveries=deliveries,frame=frame,readback=readback,events=list(ev),qualified=qual,reason=reason,cursor=cur,spent=list(pair(spent)),status=status);chain=digest([state.chain,r]);return State(idx,state.next_tick+1,tuple(cur),pair(spent),status,chain),dict(r,chain=chain)

def compare_strict(a,b):
 # Exact physical real dyadic difference, matched local base + batch + schedule.
 rows=[];n=max(len(a),len(b))
 for i in range(n):
  if i>=len(a) or i>=len(b):rows.append(dict(matched=False,contrast=False));continue
  x,y=a[i],b[i];p,q=x['decision'],y['decision'];same=p['tick']==q['tick'] and p['batches']==q['batches'] and p['pre_sha']==q['pre_sha'];contrast=False
  for d,e in zip(x['deliveries'],y['deliveries'],strict=True):
   if d is None or e is None:same&=d is None and e is None;continue
   same&=d['base']['sha']==e['base']['sha'] and d['mass']==e['mass'] and d['status']==e['status'] and np.array_equal(unpack(d['realized'])>0,unpack(e['realized'])>0)
   if d['common'] is not None and e['common'] is not None:same&=d['common']['sha']==e['common']['sha']
   contrast|=d['actual_input']['sha']!=e['actual_input']['sha']
  rows.append(dict(tick=p['tick'],matched=bool(same),contrast=bool(contrast)))
 return dict(strict=bool(rows and all(r['matched'] for r in rows)),n=n,matched=sum(r['matched'] for r in rows),matched_contrasting_ticks=sum(r['matched'] and r['contrast'] for r in rows),checks=rows)

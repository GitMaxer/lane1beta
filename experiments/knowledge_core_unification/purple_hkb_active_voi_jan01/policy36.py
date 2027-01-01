"""Measurement value ranks facet IDs only; no unmeasured outcome prediction enters source."""
import time,random,itertools,math
import numpy as np
from cover35 import Masks,from_pair,requirements,structural,clean_actions,exact
from model32 import predict,N
from experiments.knowledge_core_unification.hkb.contract import require
METHODS=('none','structure','static','random','mean','worst','available')
FLOOR=.012

def choose_step(pair,types,models,available,budget,method,current,seed):
 require(method in METHODS and type(budget)is int and 0<=budget<=2*N,'typed measurement policy/budget');m=from_pair(pair);a=clean_actions(m,available);req=requirements(models,types);start=time.perf_counter_ns();before=structural(m,req);base=dict(method=method,status='unresolved',actions=(),budget=budget,available=a,observed=(m.before,m.after),support=before,unresolved_pairs=(),output_separation=(),input_unlock=(),source_authority=False,execution_permitted=False);actions=();status='no_measurement_available';minimum=None;subsets=0
 if method=='none':status='no_acquisition_control'
 elif not a:status='no_measurement_available'
 elif method=='available':actions=a;status='all_available_diagnostic'
 elif current['preferred'] is not None:status='already_direct_preference'
 elif budget==0:status='budget_exhausted'
 elif not before['supported']:
  minimum,subsets=exact(m,req,a)
  if minimum is None or len(minimum)>budget:status='structural_cover_unavailable_or_overbudget'
  else:actions=minimum[:1];status='exact_structural_step'
 elif method=='structure':status='structural_only_stop'
 elif method in ('static','random'):
  actions=(a[0],) if method=='static' else (random.Random(seed).choice(a),);status='blind_same_budget_step'
 else:
  require(current['preferred'] is None,'unresolved current direct evidence required');unresolved={tuple(sorted(x['types'])) for x in current['pairs'] if x['status']!='direct_winner'}
  if not unresolved:unresolved={tuple(sorted((t,u))) for t,u,_ in req}
  require(unresolved and unresolved<={tuple(sorted((t,u))) for t,u,_ in req},'foreign current rival evidence');pred={t:predict(models[t],pair.before) for t in types};outputs=[];inputs=[]
  for side,j in a:
   if side==1:
    ds=[]
    for t,u in sorted(unresolved):
     x,y=pred[t][j],pred[u][j];v=round(float(np.mean((x-y)**2)),12) if np.isfinite(x).all() and np.isfinite(y).all() else None;ds.append((t,u,v))
    known=tuple(v if v is not None else 0. for _,_,v in ds);minimum_sep=min(known);mean_sep=math.fsum(known)/len(known);outputs.append(dict(index=j,minimum=minimum_sep,mean=mean_sep,max=max(known),pair_separation=tuple(ds),informative=max(known)>=FLOOR))
   else:
    x=m.before|(1<<j);count=0
    for t,u,deps in req:
     if tuple(sorted((t,u))) not in unresolved:continue
     for k,d in enumerate(deps):
      if not (m.before&d==d) and x&d==d and (m.after&(1<<k) or (1,k) in a):count+=1
    inputs.append(dict(index=j,unlocked_pair_output_count=count))
  base|=dict(unresolved_pairs=tuple(sorted(unresolved)),output_separation=tuple(outputs),input_unlock=tuple(inputs));use=[x for x in outputs if x['informative']]
  if use:
   if method=='worst':best=max(use,key=lambda x:(x['minimum'],x['mean'],-x['index']))
   else:best=max(use,key=lambda x:(x['mean'],x['minimum'],-x['index']))
   actions=((1,best['index']),);status='predicted_separation_request'
  elif inputs and max(x['unlocked_pair_output_count'] for x in inputs)>0:
   best=max(inputs,key=lambda x:(x['unlocked_pair_output_count'],-x['index']));actions=((0,best['index']),);status='dependency_unlock_request'
  else:status='no_informative_available_prediction'
 if actions:require(all(x in a for x in actions) and (method=='available' or len(actions)<=budget),'forbidden source measurement action')
 return base|dict(status=status,actions=actions,minimum_structural=None if minimum is None else len(minimum),subsets_tested=subsets,selection_ns=time.perf_counter_ns()-start,source_authority=False,execution_permitted=False)

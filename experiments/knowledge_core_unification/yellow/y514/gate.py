"""Independent adaptive action-reliability g over fixed history gate.
Only realized, admitted own branch receipt can label a paid action.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import verify_plan,require,pack,unpack,digest,unpair,pair
from experiments.knowledge_core_unification.yellow.y512.policy import adapt
from experiments.knowledge_core_unification.yellow.y513.reliability import decide,update

def propose(plan,state,policy,pre,gstate,*,tick):
 verify_plan(plan);require(state.status=='running' and state.next_tick==tick==gstate.tick+1 and policy.identity==plan.policy_pin,'current physical/g state')
 features=[adapt(pre,z,policy.mode) for z in range(2)];pred=[policy.predict({'pre':f}) for f in features]
 cand=[bool(state.cursor[z]<len(plan.batches[z]) and pred[z]['accepted']) for z in range(2)]
 costs=[plan.batches[z][state.cursor[z]].mass if cand[z] else (0,1) for z in range(2)]
 g=decide(gstate,pre['history'],cand,costs,pair(unpair(plan.budget)-unpair(state.spent)),tick=tick)
 batches=[];targets=[];contrasts=[]
 for z in range(2):
  j=state.cursor[z] if g['allow'][z] else None
  if j is None:targets.append(pack(np.zeros(plan.width[z],dtype='f4')));contrasts.append(False)
  else:targets.append(plan.batches[z][j].correct);contrasts.append(plan.batches[z][j].sham_contrast)
  why='proposed' if j is not None else ('zone_complete' if state.cursor[z]>=len(plan.batches[z]) else ('adaptive_reliability_or_budget_refusal' if cand[z] else pred[z]['status']))
  pred[z]=dict(pred[z],route_reason=why);batches.append(j)
 data=dict(plan=plan.identity,prior_chain=state.chain,index=state.index,tick=tick,mode='correct',pre_sha=digest(features),pred=pred,batches=batches,targets=targets,sham_contrast=contrasts,g=g)
 return dict(data,sha=digest(data))

def observe(gstate,decision,receipt):
 require(receipt['decision']['sha']==decision['sha'] and receipt['frame']['tick']==decision['tick'],'actual current decision/physical frame')
 obs=[]
 for z,d in enumerate(receipt['deliveries']):
  paid=d is not None and unpair(d['mass'])>0
  if paid:
   require(d['status']=='exact' and decision['batches'][z] is not None and decision['g']['allow'][z],'actual paid assigned branch')
   obs.append(dict(tick=decision['tick'],zone=z,qualified=receipt['qualified'][z],dose=d['mass'],receipt_sha=receipt['chain']))
  else:obs.append(None)
 return update(gstate,decision['g'],obs)

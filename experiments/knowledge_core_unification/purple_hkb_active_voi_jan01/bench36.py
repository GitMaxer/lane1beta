"""Sequential source measurement, independent exact receiver after every actual action."""
import json,time,statistics as st
from pathlib import Path
from bench29 import prof
from bench35 import Run
from source36 import build36,WORLDS36
from policy36 import choose_step,METHODS
from pair34 import fresh_fit,fresh_pair_cal
from benchpair34 import evaluate
from experiments.knowledge_core_unification.hkb.contract import require
BUDGET=4

def run36(seed,method,cap,cal):
 (w,obs),body_ns=prof(lambda:build36(seed));rr,boot_ns=prof(lambda:Run(w,obs,cap,cal));rows=[]
 for row in w['panel']:
  cue=rr.cue(row);p,g,r,pre,oldwire=rr.check(cue);initial=evaluate(r,w,row);initial_result=r;steps=[];remaining=BUDGET;final=r;proof=pre;terminal=None
  while True:
   if p['status']!='current' or not g['compatible']:
    require(r['preferred'] is None,'unqualified actual source acquisition got preference');terminal='unqualified_current_source_or_guard';break
   if r['preferred'] is not None and method!='available':terminal='direct_preference';break
   if remaining<=0 and method!='available':terminal='budget_exhausted';break
   offer=obs.offer(row['event']);require(offer.fingerprint==p['measurement'].ref.fingerprint,'foreign live measurement offer');plan=choose_step(p['measurement'],p['types'],rr.models,offer.available,remaining,method,r,seed+100*row['i']+len(steps));
   if not plan['actions']:terminal=plan['status'];steps.append(dict(plan=plan,commit=None,proof=None,result=r));break
   rec=rr.commit(offer,plan,cue,oldwire);remaining=max(0,remaining-len(plan['actions']));q,g2,after,now,oldwire=rr.check(cue);require(q['status']==p['status'] and q['keys']==p['keys'] and q['path_result']==p['path_result'] and g2['compatible'],'source measurement changed actual candidate graph or guard');steps.append(dict(plan=plan,commit=rec,proof=now,result=after));p,g,r=q,g2,after;final,proof=r,now
   if method=='available':terminal='all_available_measured';break
  ev=evaluate(final,w,row);res=dict(i=row['i'],variant=row['variant'],roster=row['roster'],expected_type=row['expected'],adversarial=row['adversarial'],initial=initial,final=ev,initial_result=initial_result,initial_proof=pre,final_proof=proof,result=final,steps=steps,terminal=terminal,observed_actions=sum(len(x['plan']['actions']) for x in steps),source_commits=sum(x['commit'] is not None for x in steps));rows.append(res)
  if method=='worst' and row['i'] in (0,3,5) and res['observed_actions']>0:Path(f'example-{seed}-{row["i"]}.json').write_bytes(oldwire+b'\n')
  print('row',seed,method,row['i'],row['variant'],terminal,res['observed_actions'],ev['correct'],ev['false'],flush=True)
 out=dict(seed=seed,mode=w['mode'],availability=w['availability_mode'],method=method,body_ns=body_ns,boot_ns=boot_ns,rows=rows,commits=len(rr.commits),actual_source_writes=sum(x['source_write_count'] for x in rr.commits),factor_roster_unchanged=rr.a.source_roster_sha==rr.original_roster);print('held',seed,method,'strict correct/false',sum(r['final']['correct'] for r in rows if not r['adversarial']),sum(r['final']['false'] for r in rows if not r['adversarial']),'observed',sum(r['observed_actions'] for r in rows),'commits',out['commits'],flush=True)
 Path(f'world-{seed}-{method}.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out

def main():
 (cap,_),fit_ns=prof(fresh_fit);(cal,_),cal_ns=prof(lambda:fresh_pair_cal(cap));require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen W34 actual policy changed');Path('frozen-replay.json').write_text(json.dumps(dict(fit=cap.policy_sha,cal=cal.policy_sha,fit_ns=fit_ns,cal_ns=cal_ns),indent=1));print('frozen',cap.policy_sha,cal.policy_sha,flush=True)
 for seed in WORLDS36:
  for method in METHODS:run36(seed,method,cap,cal)
if __name__=='__main__':main()

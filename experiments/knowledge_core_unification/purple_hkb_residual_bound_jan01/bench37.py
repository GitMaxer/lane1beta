"""Actual source append-only residual certificate + exhaustive measured-subset audit."""
import json,time,statistics as st
from pathlib import Path
from types import SimpleNamespace
from bench29 import prof
from bench35 import Run
from source36 import build36,WORLDS36
from policy36 import choose_step
from cover35 import from_pair
from source35 import maskfield
from pair34 import fresh_fit,fresh_pair_cal,pair_query
from benchpair34 import evaluate
from bound37 import certify,retained
from experiments.knowledge_core_unification.hkb.contract import require
WORLDS37={81011:(256,4,'persistent','all'),81013:(512,5,'flat','restricted'),81017:(512,6,'raw','all')};WORLDS36.update(WORLDS37)
ARMS37=('worst','bound_worst','static','bound_static','available');BUDGET=4

def audit(cal,p0,pfull,a):
 """All numeric subset completions using actual revealed source values; no source authority."""
 types=p0['types'];keys=p0['keys'];m0=from_pair(p0['measurement']);mf=from_pair(pfull['measurement']);require(m0.add(a)==mf,'full actually measured available subset mismatch');retained(p0['measurement'],pfull['measurement'],cal.cap.policy['models']['sparse'],types);n=len(a);require(n<=2*8,'bounded finite available action roster');rows=[];results={};certs={};start=time.perf_counter_ns()
 for mask in range(1<<n):
  chosen=tuple(x for j,x in enumerate(a) if mask&(1<<j));remaining=tuple(x for j,x in enumerate(a) if not mask&(1<<j));m=m0.add(chosen);pair=SimpleNamespace(before=maskfield(pfull['measurement'].before,m.before),after=maskfield(pfull['measurement'].after,m.after));prep=p0|dict(measurement=pair);r=pair_query(cal,prep,'sparse');b=certify(cal,pair,types,keys,remaining);require(not b['all_impossible'] or r['preferred'] is None,'impossibility certificate contradicts actual measured-subset direct preference');results[mask]=r['preferred'];certs[mask]=b['all_impossible'];rows.append(dict(mask=mask,chosen=chosen,remaining=remaining,preferred=r['preferred'],status=r['status'],all_impossible=b['all_impossible'],blocked=b['impossible']))
 checked=0;bad=0;forbidden=[]
 for mask,cert in certs.items():
  if not cert:continue
  for descendant,r in results.items():
   if descendant&mask==mask:
    checked+=1
    if r is not None:bad+=1;forbidden.append((mask,descendant))
 require(not bad,'optimistic bound pruned an actual measured future completion');return dict(available=a,subset_count=len(rows),certificate_states=sum(certs.values()),descendant_checks=checked,preferences=sum(r is not None for r in results.values()),false_prune=bad,rows=rows,audit_ns=time.perf_counter_ns()-start,source_authority=False,execution_permitted=False)

def run37(seed,method,cap,cal):
 (w,obs),body_ns=prof(lambda:build36(seed));rr,boot_ns=prof(lambda:Run(w,obs,cap,cal));rows=[];under=method.removeprefix('bound_');bounded=method.startswith('bound_')
 for row in w['panel']:
  cue=rr.cue(row);p,g,r,pre,oldwire=rr.check(cue);p0=p;initial=evaluate(r,w,row);initial_result=r;steps=[];remaining=BUDGET;final=r;proof=pre;terminal=None;fullavail=None;aud=None
  while True:
   if p['status']!='current' or not g['compatible']:
    require(r['preferred'] is None,'unqualified actual source acquisition got preference');terminal='unqualified_current_source_or_guard';break
   offer=obs.offer(row['event']);require(offer.fingerprint==p['measurement'].ref.fingerprint,'foreign live measurement offer');b=certify(cal,p['measurement'],p['types'],p['keys'],offer.available);b=b|dict(owner=offer.owner,state=offer.state,source_fingerprint=offer.fingerprint,fit_policy_sha=cap.policy_sha,pair_cal_policy_sha=cal.policy_sha,request_sha=__import__('hashlib').sha256(cue.wire()).hexdigest());require(not b['all_impossible'] or r['preferred'] is None,'optimistic bound contradicted actual current preference')
   if method=='available':fullavail=offer.available
   if r['preferred'] is not None and method!='available':terminal='direct_preference';steps.append(dict(bound=b,plan=None,commit=None,proof=None,result=r));break
   if bounded and b['all_impossible']:terminal='certified_no_possible_direct_completion';steps.append(dict(bound=b,plan=None,commit=None,proof=None,result=r));break
   if remaining<=0 and method!='available':terminal='budget_exhausted';steps.append(dict(bound=b,plan=None,commit=None,proof=None,result=r));break
   plan=choose_step(p['measurement'],p['types'],rr.models,offer.available,remaining,under,r,seed+100*row['i']+len(steps));
   if not plan['actions']:terminal=plan['status'];steps.append(dict(bound=b,plan=plan,commit=None,proof=None,result=r));break
   rec=rr.commit(offer,plan,cue,oldwire);remaining=max(0,remaining-len(plan['actions']));q,g2,after,now,oldwire=rr.check(cue);require(q['status']==p['status'] and q['keys']==p['keys'] and q['path_result']==p['path_result'] and g2['compatible'] and retained(p['measurement'],q['measurement'],rr.models,p['types']),'actual source append changed past measured fields, frozen predictions or roster');steps.append(dict(bound=b,plan=plan,commit=rec,proof=now,result=after,decoded_old_and_predictions_retained=True));p,g,r=q,g2,after;final,proof=r,now
   if method=='available':terminal='all_available_measured';break
  if method=='available' and fullavail is not None:aud=audit(cal,p0,p,fullavail)
  ev=evaluate(final,w,row);actions=sum(len(x['plan']['actions']) for x in steps if x['plan'] is not None);res=dict(i=row['i'],variant=row['variant'],roster=row['roster'],expected_type=row['expected'],adversarial=row['adversarial'],initial=initial,final=ev,initial_result=initial_result,initial_proof=pre,final_proof=proof,result=final,steps=steps,terminal=terminal,observed_actions=actions,source_commits=sum(x['commit'] is not None for x in steps),full_subset_audit=aud);rows.append(res)
  if method=='bound_worst' and terminal=='certified_no_possible_direct_completion' and row['i'] in (8,9,10):Path(f'example-{seed}-{row["i"]}.json').write_bytes(oldwire+b'\n')
  print('row',seed,method,row['i'],row['variant'],terminal,actions,ev['correct'],ev['false'],'audit',None if aud is None else (aud['subset_count'],aud['certificate_states'],aud['descendant_checks']),flush=True)
 out=dict(seed=seed,mode=w['mode'],availability=w['availability_mode'],method=method,body_ns=body_ns,boot_ns=boot_ns,rows=rows,commits=len(rr.commits),actual_source_writes=sum(x['source_write_count'] for x in rr.commits),factor_roster_unchanged=rr.a.source_roster_sha==rr.original_roster);print('held',seed,method,'strict',sum(r['final']['correct'] for r in rows if not r['adversarial']),sum(r['final']['false'] for r in rows if not r['adversarial']),'observed',sum(r['observed_actions'] for r in rows),'commits',out['commits'],'certified',sum(r['terminal']=='certified_no_possible_direct_completion' for r in rows),flush=True)
 Path(f'world-{seed}-{method}.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out

def main():
 (cap,_),fit_ns=prof(fresh_fit);(cal,_),cal_ns=prof(lambda:fresh_pair_cal(cap));require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen actual W34 fit/cal replay changed');Path('frozen-replay.json').write_text(json.dumps(dict(fit=cap.policy_sha,cal=cal.policy_sha,fit_ns=fit_ns,cal_ns=cal_ns),indent=1));print('frozen',cap.policy_sha,cal.policy_sha,flush=True)
 for seed in WORLDS37:
  for method in ARMS37:run37(seed,method,cap,cal)
if __name__=='__main__':main()

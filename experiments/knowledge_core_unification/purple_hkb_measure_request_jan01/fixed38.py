"""Equal-set external diagnostic intervention; actual new current receipts, never broker authorization."""
import json
from pathlib import Path
from bench29 import prof
from bench35 import Run
from source35 import build
from controller38 import ExternalController
from bench38 import WORLDS38,BUDGET
from pair34 import fresh_fit,fresh_pair_cal
from benchpair34 import evaluate
from bound37 import retained
from experiments.knowledge_core_unification.hkb.contract import require

def run_fixed(seed,cap,cal):
 (w,obs),body_ns=prof(lambda:build(seed));rr,boot_ns=prof(lambda:Run(w,obs,cap,cal));anchor=w['panel'][2];cue=rr.cue(anchor);p,g,r,pre,oldwire=rr.check(cue);require(p['status']=='current' and len(p['types'])==3,'actual guard triple roster');guard=[];remaining=6
 for t in p['types']:
  offer,plan=rr.plan(f'bridge-exemplar-{t}',p['types'],remaining,'exact',seed+100+t)
  if plan['actions']:
   receipt=rr.commit(offer,plan,cue,oldwire);remaining-=len(plan['actions']);p,g,r,post,oldwire=rr.check(cue);require(p['path_result']==pre['path_result'],'actual current path altered by measured exemplar');guard.append(dict(plan=plan,receipt=receipt,proof=post))
 ctrl=ExternalController(rr);rows=[]
 for row in w['panel']:
  cue=rr.cue(row);p,g,r,pre,oldwire=rr.check(cue);initial=evaluate(r,w,row);initial_fields=None if p['measurement'] is None else (p['measurement'].before.rows,p['measurement'].after.rows);initial_result=r;remaining=BUDGET;steps=[];selected_all=();proof=pre;offer=obs.offer(row['event']) if p['status']=='current' and g['compatible'] and r['preferred'] is None else None;item,d,res=ctrl.issue(cue,offer,remaining,True);initial_set=tuple(tuple(a) for a in d['minimum_set']) if d['status']=='external_measurement_candidate_only' and d.get('minimum_set') else None
  if initial_set is None:terminal=d['status'] if d['status']!='external_measurement_candidate_only' else 'structural_complete_no_value_acquisition_test';steps.append(dict(request=d,resource=res,commit=None,proof=None))
  else:
   for i,action in enumerate(initial_set):
    offer=obs.offer(row['event']);item,d,res=ctrl.issue(cue,offer,remaining,False);require(action in offer.available,'fixed diagnostic actual current availability changed; no stale measurement');status=d['status'];plan=dict(method='fixed_intervention_diagnostic',actions=(action,),budget=remaining,source_authority=False,execution_permitted=False);before=p['measurement'];start=__import__('time').perf_counter_ns();receipt=rr.commit(offer,plan,cue,oldwire);elapsed=__import__('time').perf_counter_ns()-start;remaining-=1;selected_all+=(action,);q,g2,after,now,oldwire=rr.check(cue);require(q['status']==p['status'] and q['keys']==p['keys'] and q['path_result']==p['path_result'] and g2['compatible'] and retained(before,q['measurement'],rr.models,p['types']),'actual fixed diagnostic changed old source fields/predictions/roster');steps.append(dict(request=d,resource=res,commit=receipt,proof=now,external_diagnostic_only=True,not_authorized_by_request=True,broker_refused=status!='external_measurement_candidate_only',total_apply_ns=elapsed));p,g,r=q,g2,after;proof=now
   terminal='fixed_external_exact_set_measured';require(selected_all==initial_set,'actual fixed-set source measurement mismatch')
  final=evaluate(r,w,row);fields=None if p['measurement'] is None else (p['measurement'].before.rows,p['measurement'].after.rows);out=dict(i=row['i'],variant=row['variant'],roster=row['roster'],expected_type=row['expected'],adversarial=row['adversarial'],initial=initial,final=final,initial_result=initial_result,result=r,initial_fields=initial_fields,final_fields=fields,initial_proof=pre,final_proof=proof,initial_set=initial_set,measured_set=selected_all,terminal=terminal,steps=steps);rows.append(out);print('fixed row',seed,row['i'],len(selected_all),sum(s.get('broker_refused',False) for s in steps),final['correct'],final['false'],flush=True)
 out=dict(seed=seed,mode=w['mode'],strategy='fixed_diagnostic',body_ns=body_ns,boot_ns=boot_ns,guard=guard,rows=rows,commits=sum(s['commit'] is not None for r in rows for s in r['steps']),actual_source_writes=2*sum(s['commit'] is not None for r in rows for s in r['steps']),factor_roster_unchanged=rr.a.source_roster_sha==rr.original_roster);print('fixed held',seed,'strict',sum(r['final']['correct'] for r in rows if not r['adversarial']),sum(r['final']['false'] for r in rows if not r['adversarial']),'observed',sum(len(r['measured_set']) for r in rows),'commits',out['commits'],'broker_refused_but_diagnostic_measured',sum(s.get('broker_refused',False) for r in rows for s in r['steps']),flush=True);Path(f'world-{seed}-fixed_diagnostic.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out
if __name__=='__main__':
 cap,_=fresh_fit();cal,_=fresh_pair_cal(cap);require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen actual policy changed')
 for seed in WORLDS38:run_fixed(seed,cap,cal)

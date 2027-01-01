"""Matched actual structural measurement batch versus sequential source handoffs."""
import json,time,statistics as st
from pathlib import Path
from bench29 import prof
from bench35 import Run
from source35 import build,WORLDS
from controller38 import ExternalController
from cover35 import from_pair
from pair34 import fresh_fit,fresh_pair_cal
from benchpair34 import evaluate
from experiments.knowledge_core_unification.hkb.contract import require
WORLDS38={81111:(256,4,'persistent',0,'all'),81113:(512,5,'flat',1,'all'),81117:(512,6,'raw',2,'all')};WORLDS.update(WORLDS38);BUDGET=5

def run38(seed,batch,cap,cal):
 (w,obs),body_ns=prof(lambda:build(seed));rr,boot_ns=prof(lambda:Run(w,obs,cap,cal));anchor=w['panel'][2];cue=rr.cue(anchor);p,g,r,pre,oldwire=rr.check(cue);require(p['status']=='current' and len(p['types'])==3,'actual guard triple roster');guard=[];remaining=6
 for t in p['types']:
  offer,plan=rr.plan(f'bridge-exemplar-{t}',p['types'],remaining,'exact',seed+100+t)
  if plan['actions']:
   receipt=rr.commit(offer,plan,cue,oldwire);remaining-=len(plan['actions']);p,g,r,post,oldwire=rr.check(cue);require(p['path_result']==pre['path_result'],'actual current path altered by measured exemplar');guard.append(dict(plan=plan,receipt=receipt,proof=post))
 ctrl=ExternalController(rr);rows=[];mode='batch' if batch else 'sequential'
 for row in w['panel']:
  cue=rr.cue(row);p,g,r,pre,oldwire=rr.check(cue);initial=evaluate(r,w,row);initial_fields=None if p['measurement'] is None else (p['measurement'].before.rows,p['measurement'].after.rows);initial_result=r;remaining=BUDGET;steps=[];selected_all=();initial_set=None;proof=pre;terminal=None
  while True:
   offer=obs.offer(row['event']) if p['status']=='current' and g['compatible'] and r['preferred'] is None else None;item,d,resources=ctrl.issue(cue,offer,remaining,batch);minset=d.get('minimum_set');
   if d['status']!='external_measurement_candidate_only' or not minset:
    terminal=d['status'] if d['status']!='external_measurement_candidate_only' else 'structural_complete_no_value_acquisition_test';steps.append(dict(request=json.loads(item.wire),resource=resources,commit=None,proof=None));break
   minset=tuple(tuple(a) for a in minset);selected=tuple(tuple(a) for a in d['selected'])
   if initial_set is None:initial_set=minset
   require(minset==initial_set[len(selected_all):] and selected==(minset if batch else minset[:1]),'exact structural minimum set changed unexpectedly within fixed availability')
   receipt=ctrl.apply(item,d,resources,cue);require(receipt['status']=='current','normal generous source receipt pending');remaining-=len(selected);selected_all+=selected;q,g2,after,now,oldwire=rr.check(cue);require(q['status']==p['status'] and q['keys']==p['keys'] and q['path_result']==p['path_result'] and g2['compatible'],'actual source request changed candidate path/guard');steps.append(dict(request=json.loads(item.wire),resource=resources,commit=receipt,proof=now));p,g,r=q,g2,after;proof=now
   if selected_all==initial_set:terminal='exact_structural_set_measured';break
   require(r['preferred'] is None,'direct preference before minimal structural completion')
  final=evaluate(r,w,row);fields=None if p['measurement'] is None else (p['measurement'].before.rows,p['measurement'].after.rows);out=dict(i=row['i'],variant=row['variant'],roster=row['roster'],expected_type=row['expected'],adversarial=row['adversarial'],initial=initial,final=final,initial_result=initial_result,result=r,initial_fields=initial_fields,final_fields=fields,initial_proof=pre,final_proof=proof,initial_set=initial_set,measured_set=selected_all,terminal=terminal,steps=steps);rows.append(out);print('row',seed,mode,row['i'],terminal,len(selected_all),final['correct'],final['false'],flush=True)
  if mode=='batch' and selected_all and row['i'] in (0,1,2,3):Path(f'example-{seed}-{row["i"]}-request.json').write_text(json.dumps(steps[0]['request'],indent=1,sort_keys=True));Path(f'example-{seed}-{row["i"]}-final-proof.json').write_bytes(oldwire+b'\n')
 out=dict(seed=seed,mode=w['mode'],strategy=mode,body_ns=body_ns,boot_ns=boot_ns,guard=guard,rows=rows,commits=len(ctrl.receipts),actual_source_writes=sum(c['source_write_count'] for c in ctrl.receipts),factor_roster_unchanged=rr.a.source_roster_sha==rr.original_roster);print('held',seed,mode,'strict',sum(r['final']['correct'] for r in rows if not r['adversarial']),sum(r['final']['false'] for r in rows if not r['adversarial']),'observed',sum(len(r['measured_set']) for r in rows),'commits',out['commits'],flush=True);Path(f'world-{seed}-{mode}.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out

def main():
 (cap,_),fit_ns=prof(fresh_fit);(cal,_),cal_ns=prof(lambda:fresh_pair_cal(cap));require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen actual W34 policy changed');Path('frozen-replay.json').write_text(json.dumps(dict(fit=cap.policy_sha,cal=cal.policy_sha,fit_ns=fit_ns,cal_ns=cal_ns),indent=1));print('frozen',cap.policy_sha,cal.policy_sha,flush=True)
 for seed in WORLDS38:
  for batch in (False,True):run38(seed,batch,cap,cal)
if __name__=='__main__':main()

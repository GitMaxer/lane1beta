"""Progress-first global dose-ledger resource arbitration, detached."""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair
from experiments.knowledge_core_unification.yellow.y584.arbitration import arbitrate as original_arbitrate,dominance,resource_key
from experiments.knowledge_core_unification.yellow.y584.resources import body,need,stamp
def progress(v):return (v['facets'],v['coordinates'],v['qualified_count'])
def baseline_key(v):return tuple(-x for x in progress(v))+(F(*v['cost_branch']),v['cost_tonic'],tuple(v['subset']))
def strict_next(v,b):
 a=v['post'];o=b['post']
 return any(x<y for x,y in zip(a['previous_load'],o['previous_load'],strict=True)) or any(x<y for x,y in zip(a['previous_ca_by_zone'],o['previous_ca_by_zone'],strict=True))
def choose(specs,proofs,ledger_proofs,pre_resource,current_ledger,*,owner_sha,root_sha,plan_sha,source_pin,h_sha,safe,active):
 # Original Y584 verifier checks complete unique actual candidate
 # current root/source/h/map/top2/safety and cost scope. Its old batch-
 # first lex is retained purely as diagnostic, not native control.
 original=original_arbitrate(specs,proofs,pre_resource,owner_sha=owner_sha,root_sha=root_sha,plan_sha=plan_sha,source_pin=source_pin,h_sha=h_sha,safe=safe,active=active)
 cand={tuple(v['subset']):v for v in proofs};lp={tuple(v['subset']):v for v in ledger_proofs}
 need(len(lp)==len(ledger_proofs) and set(lp)==set(cand),'every actual observed candidate has independent global ledger proof')
 body(current_ledger);need(current_ledger['plan_sha']==plan_sha and current_ledger['source_pin']==source_pin and current_ledger['h_sha']==h_sha and current_ledger['tick']==pre_resource['tick']+1 and current_ledger['branch_completion_feasible'] and current_ledger['physical_authority'] is False,'explicit independently verified actual current ledger');before=current_ledger;qa=[]
 for ss,v in cand.items():
  l=lp[ss];body(l);bef=l['before'];body(bef)
  need(l['proof_sha']==v['sha'] and bef['plan_sha']==plan_sha and bef['source_pin']==source_pin and bef['h_sha']==h_sha and bef['tick']==pre_resource['tick']+1 and bef['branch_completion_feasible'] and l['physical_authority'] is False,'same actual owner current immutable plan ledger')
  need(digest(before)==digest(bef),'one current consumed/pending ledger for all candidates')
  if v['status']=='qualified':
   after=l['actual_after'];p=l['projected'];body(after);body(p)
   need(l['status']=='qualified_actual_global_ledger' and p['before_sha']==bef['sha'] and p['plan_sha']==after['plan_sha']==plan_sha and tuple(p['subset'])==ss and F(*p['mass'])==F(*v['cost_branch']) and after['branch_completion_feasible'],'actual qualified current global ledger receipt')
   need(F(*after['actual_spent'])==F(*bef['actual_spent'])+F(*v['cost_branch'])==F(*p['spent']) and F(*after['pending_nominal'])==F(*bef['pending_nominal'])-F(*v['cost_branch'])==F(*p['pending']) and F(*after['actual_spent'])+F(*after['pending_nominal'])==F(*bef['nominal']) and F(*after['pending_nominal'])<=F(*after['remaining_budget']),'exact global remaining completion branch mass feasibility')
   need(tuple(after['cursor'])==tuple(p['cursor']) and after['index']==p['next_index']==bef['index']+1 and after['tick']==p['next_tick']==bef['tick']+1,'actual next route state ledger')
   qa.append(v)
  else:need(l['status']=='refused_no_committed_progress' and l['projected'] is None and l['actual_after'] is None,'unqualified speculative observation cannot spend committed ledger')
 base=min(qa,key=baseline_key) if qa else None;alts=[];reasons=[];equal_progress=0;tonic_eligible=0;next_dominators=0
 if base:
  for v in sorted(qa,key=baseline_key):
   if v is base:continue
   if progress(v)!=progress(base):why='less_maximal_factual_progress'
   else:
    equal_progress+=1
    if v['cost_tonic']>base['cost_tonic']:why='higher_current_tonic'
    else:
     tonic_eligible+=1;no_worse,_=dominance(v['post'],base['post']);strict=strict_next(v,base)
     if not no_worse:why='resource_tradeoff_or_phase'
     elif not strict:why='no_strict_next_model_input_improvement'
     else:why='dominates_next_inputs';alts.append(v);next_dominators+=1
   reasons.append(dict(subset=v['subset'],reason=why,current_branch_mass_delta=pair(F(*v['cost_branch'])-F(*base['cost_branch']))))
 win=min(alts,key=lambda v:resource_key(v)[:-1]+(v['cost_tonic'],F(*v['cost_branch']),tuple(v['subset']))) if alts else base
 return stamp(dict(plan_sha=plan_sha,source_pin=source_pin,h_sha=h_sha,owner_sha=owner_sha,root_sha=root_sha,pre_resource_sha=pre_resource['sha'],original_batch_first_diagnostic=original['baseline'],progress_baseline=base['subset'] if base else None,resource=win['subset'] if win else None,progress=progress(base) if base else (0,0,0),qualified=len(qa),equal_progress_alternatives=equal_progress,tonic_eligible_alternatives=tonic_eligible,next_dominators=next_dominators,changed=bool(base and base is not win),branch_mass_delta=pair(F(*win['cost_branch'])-F(*base['cost_branch'])) if base else (0,1),tonic_delta=win['cost_tonic']-base['cost_tonic'] if base else 0,ledger_before_sha=before['sha'],actual_preview_ledger_sha=[lp[k]['sha'] for k in sorted(lp)],candidate_sha=[cand[k]['sha'] for k in sorted(cand)],alternatives=reasons,strict_zero_tolerance=True,physical_authority=False,energy_authority=False))

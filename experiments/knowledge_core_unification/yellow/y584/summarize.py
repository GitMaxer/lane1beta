"""Portable compact Y584 actual aggregate, no raw model data."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest
SEEDS=(28501,28503,28507)
def run(root):
 owners=[];diag=Counter();complete_nominal=0;ledger_ticks=0
 for s in SEEDS:
  p=root/f'{s}.json';b=p.read_bytes();d=json.loads(b);a=json.loads((root/f'{s}.audit.json').read_text());assert a['raw_sha']==hashlib.sha256(b).hexdigest() and a['seed']==s
  assert d['physical_ticks']==a['committed'] and d['preview_ticks']==a['speculative'];owners.append(a)
  if d['status']!='complete':continue
  # The two policy arms are exact matched reproductions in this cohort,
  # count first trajectory only for distinct current candidate observations.
  x=d['source'];plan=x['plan'];nominal=F(*plan['nominal'])
  for v in x['arms'].values():
   if v['field']['status']=='qualified_support_assisted':
    assert F(*v['spent'])==nominal;complete_nominal+=1
   for r in v['records']:
    rc=r['receipt']
    assert all(v is None or F(*v['mass'])==0 or rc['qualified'][z] for z,v in enumerate(rc['deliveries']))
    ix=rc['cursor'];assert F(*rc['spent'])==sum((F(*z['mass']) for i,b in enumerate(plan['batches']) for z in b[:ix[i]]),F(0));ledger_ticks+=1
  for t in x['arms']['baseline_lex']['records']:
   sh=t['shadow']['raw']['resource']['post'];diag['groups']+=1;diag['subsets']+=len(t['candidates']);diag['qualified']+=sum(c['status']=='qualified' for c in t['candidates'])
   for c in t['candidates']:
    for k in ('stock_probe','active_preview'):
     if c[k] is None:continue
     p=c[k]['raw']['resource']['post'];diag['stock_active_observations']+=1
     diag['same_immediate_atp_ado_applied_load']+=int(all(p[v]==sh[v] for v in ('atp','ado','global_ado','zone_load','effective_load')))
     diag['next_tick_load_changed']+=int(p['previous_load']!=sh['previous_load']);diag['next_tick_calcium_changed']+=int(p['previous_ca_by_zone']!=sh['previous_ca_by_zone'])
 totals=dict(committed=sum(o['committed'] for o in owners),speculative=sum(o['speculative'] for o in owners),prep=sum(o['training_ticks']+o['warmup_ticks']+o['extra_prep_ticks'] for o in owners),arms={},complete_nominal_mass_routes=complete_nominal,exact_committed_branch_ledger_ticks=ledger_ticks,distinct_current_candidate_diagnostic=dict(diag),common_ticks=sum(o.get('matched_prefix',{}).get('common_actual_ticks',0) for o in owners))
 for policy in ('baseline_lex','resource_pareto'):
  arr=[o['arms'][policy] for o in owners if policy in o.get('arms',{})]
  totals['arms'][policy]={k:sum(v[k] for v in arr) for k in ('committed','speculative','observed','required','tonic_units','resource_opportunities','exact_dose_ties','dominators','actual_resource_selection_changes','hypothetical_legacy_preview_count','wall')}
  mass=sum((F(*v['mass']) for v in arr),F(0))
  totals['arms'][policy].update(field_qualified=sum(v['field']=='qualified_support_assisted' for v in arr),max_error=max((v['max_error'] for v in arr),default=None),counts={k:sum(v['counts'][k] for v in arr) for k in ('shadow','stock_probe','active_preview','selected_exact','actual_local_checks','stock_locals','branch_inverse','positive_tonic_commits','conditional_refusals','active_refusals','stock_refusals')},branch_mass=[mass.numerator,mass.denominator])
 out=dict(status='strict_no_resource_opportunity' if all(o['status']=='complete' for o in owners) and totals['arms']['resource_pareto']['actual_resource_selection_changes']==0 else 'see_individual_outcomes',fixed_seeds=SEEDS,owners=owners,totals=totals,physical_authority=False,energy_authority=False,additional_audit_ticks=0,production_activation=False)
 return dict(out,sha=digest(out))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
